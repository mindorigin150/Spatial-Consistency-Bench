import os, sys
PUFFIN_ROOT = "/home/lixinyuan/projects/spatial/Puffin"  # 改成你的 Puffin 仓库绝对路径
if PUFFIN_ROOT not in sys.path:
    sys.path.insert(0, PUFFIN_ROOT)

import re
import json
import math
import argparse
from glob import glob
from copy import deepcopy

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from einops import rearrange

from mmengine.config import Config
from xtuner.registry import BUILDER
from xtuner.model.utils import guess_load_checkpoint

# --------- prompts (与 vllm 版风格对齐) ---------
THINKING_INSTRUCTION = """You are an AI assistant specializing in spatial analysis from images.

[Task]
Your primary task is to analyze the spatial arrangement of objects in a scene by examining provided images from different viewpoints.

[Output Instruction]
Provide step-by-step reasoning in <reasoning> </reasoning>, then the final answer in <answer> </answer>.
Do not output anything after </answer>.
"""

RAW_QA_INSTRUCTION = """You are an AI assistant specializing in spatial analysis from images.

[Task]
Analyze the spatial arrangement of objects in the scene from the provided images.

[Output Instruction]
Return only ONE answer in the format '<answer>...'</answer>'.
Do not output anything else.
"""

IMG_KEY_RE = re.compile(r"^image_(\d+)$")
ANS_TAG_RE = re.compile(r"<answer>\s*([A-Za-z]+|\S.*?)\s*</answer>", re.S)
AB_RE = re.compile(r"\b([AB])\b")

# --------- I/O utils ---------
def ensure_dir(d):
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def resolve_paths(paths, image_root=None):
    out = []
    for p in paths:
        out.append(p if os.path.isabs(p) or not image_root else os.path.join(image_root, p))
    return out

def collect_images_from_item(item):
    # 支持 images 列表或 image_1..image_k
    if "images" in item and isinstance(item["images"], list):
        return list(item["images"])
    pairs = []
    for k, v in item.items():
        m = IMG_KEY_RE.match(k)
        if m and isinstance(v, str) and v:
            pairs.append((int(m.group(1)), v))
    pairs.sort(key=lambda x: x[0])
    return [v for _, v in pairs]

# --------- image preprocess (对齐官方 demo) ---------
def center_crop(image):
    w, h = image.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return image.crop((left, top, left + m, top + m))

def process_image(img_pil, image_size=512):
    img = center_crop(img_pil).resize((image_size, image_size))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = 2.0 * arr - 1.0  # [-1,1]
    tensor = torch.from_numpy(arr)
    tensor = rearrange(tensor, "h w c -> c h w").contiguous()
    return tensor

def load_image_safe(p):
    try:
        return Image.open(p).convert("RGB")
    except Exception as e:
        print(f"[warn] Image load error: {p} ({e})")
        return None

# --------- answer parsing ---------
def extract_answer(text):
    # 优先取 <answer>...</answer>
    m = ANS_TAG_RE.search(text)
    if m:
        content = m.group(1).strip()
        m2 = AB_RE.search(content)
        return (m2.group(1) if m2 else content), text
    # 其次抓首次出现的 A/B
    m = AB_RE.search(text)
    if m:
        return m.group(1), text
    return text.strip(), text

# --------- core inference per file（逐条样本，无 batch） ---------
def infer_file(model, question_file, output_jsonl, mode, image_root=None,
               image_size=512, max_new_tokens=128,
               question_field="question", include_system=True):
    ensure_dir(os.path.dirname(output_jsonl))
    writer = open(output_jsonl, "w", encoding="utf-8")

    # 统计行数用于进度
    def count_lines_fast(path):
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    total = count_lines_fast(question_file)

    samples_bar = tqdm(total=total, desc=f"Samples {os.path.basename(question_file)}", position=0, leave=True)

    instr = THINKING_INSTRUCTION if mode in ("text_cot", "interleaved_cot") else RAW_QA_INSTRUCTION

    try:
        for item in load_jsonl(question_file):
            samples_bar.update(1)

            rel_paths = collect_images_from_item(item)
            if not rel_paths:
                continue
            img_paths = resolve_paths(rel_paths, image_root=image_root)

            imgs = [load_image_safe(p) for p in img_paths]
            imgs = [im for im in imgs if im is not None]
            if not imgs:
                continue

            # 预处理为 Tensor（[-1,1], C,H,W）
            pv_list = [process_image(im, image_size=image_size) for im in imgs]
            pv_list = [t.to(model.device, dtype=model.dtype) for t in pv_list]

            q_text = item.get(question_field, "").strip()
            prompt_text = (
                f"{instr}\n[Question]\n{q_text}\n"
                f"Return ONLY the final answer inside <answer> </answer>."
            )

            # 单条样本推理：prompt 可是 str；pixel_values_multi 需要 [[...]]
            with torch.no_grad():
                outs = model.understand_multi(
                    prompt=prompt_text,
                    pixel_values_multi=[pv_list],
                    max_new_tokens=max_new_tokens,
                    progress_bar=False,
                    wrap_with_instruction=True,
                    include_system=include_system,
                )
            out_text = outs[0] if isinstance(outs, (list, tuple)) else str(outs)
            ans, raw = extract_answer(out_text)

            rec = dict(item)
            rec["answer"] = ans
            rec["raw_text"] = raw
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        writer.close()
        samples_bar.close()

# --------- main (按 tasks.yaml 遍历) ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="config file, e.g., configs/pipelines/stage_4_instruction_tuning.py")
    ap.add_argument("--checkpoint", type=str, required=True, help="Puffin checkpoint .pth")
    ap.add_argument("--tasks", type=str, required=True, help="tasks.yaml")
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--mode", type=str, choices=["qa", "text_cot", "interleaved_cot"], default="qa")
    ap.add_argument("--image-size", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    # 载入 config 并构建模型
    cfg = Config.fromfile(args.config)
    model = BUILDER.build(cfg.model)

    # 加载 Puffin 融合权重
    if args.checkpoint:
        state = guess_load_checkpoint(args.checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[info] Missing keys: {len(missing)} (ok if expected)")
        if unexpected:
            print(f"[info] Unexpected keys: {len(unexpected)} (ok if expected)")

    # 设备与精度
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model = model.to(model.dtype)
    model.eval()

    # 读 tasks.yaml（结构与你的 vllm 示例一致：defaults + tasks）
    import yaml
    with open(args.tasks, "r", encoding="utf-8") as f:
        tc = yaml.safe_load(f)

    defaults = tc.get("defaults", {})
    tasks = tc.get("tasks", [])
    image_root_default = defaults.get("image_root")

    # 结果目录
    model_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    raw_dir = os.path.join(args.results_dir, model_name, "raw")
    ensure_dir(raw_dir)

    for t in tasks:
        name = t["name"]
        input_files = t["test_files"]
        image_root = t.get("image_root", image_root_default)
        question_field = t.get("question_field", defaults.get("question_field", "question"))

        print(f"[Run] {name}: files={len(input_files)}")

        for idx, qfile in enumerate(input_files):
            base = os.path.splitext(os.path.basename(qfile))[0]
            raw_out = os.path.join(raw_dir, f"{name}_{args.mode}_{idx:02d}_{base}.jsonl")
            print(f"  - {qfile} -> {raw_out}")
            infer_file(
                model=model,
                question_file=qfile,
                output_jsonl=raw_out,
                mode=args.mode,
                image_root=image_root,
                image_size=args.image_size,
                max_new_tokens=args.max_new_tokens,
                question_field=question_field,
                include_system=True,
            )

    print("Done.")

if __name__ == "__main__":
    main()
