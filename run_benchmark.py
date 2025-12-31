# benchmark/run_benchmark.py
import os
import re
import json
import argparse
from tqdm import tqdm
from PIL import Image
from vllm import LLM, SamplingParams

from utils import ensure_dir, load_jsonl, discover_input_files
from evaluate import evaluate_choice_multi

THINKING_SYSTEM_PROMPT = """You are an AI assistant specializing in spatial analysis from images.

[Task]
Your primary task is to analyze the spatial arrangement of objects in a scene by examining provided images from different viewpoints.

[Output Instruction]
Provide step-by-step reasoning in  tags, then the final answer in <answer> </answer>.
"""

RAW_QA_SYSTEM_PROMPT = """You are an AI assistant specializing in spatial analysis from images.

[Task]
Analyze the spatial arrangement of objects in the scene from the provided images.

[Output Instruction]
Return only ONE answer in the format '<answer>...'</answer>'.
"""

IMG_KEY_RE = re.compile(r"^image_(\d+)$")

def load_image_safe(p):
    try:
        return Image.open(p).convert("RGB")
    except Exception as e:
        print(f"Image load error: {p} ({e})")
        return None

def resolve_paths(paths, image_root=None):
    out = []
    for p in paths:
        if os.path.isabs(p):
            out.append(p)
        else:
            out.append(os.path.join(image_root, p) if image_root else p)
    return out

def collect_images_from_item(item):
    if "images" in item and isinstance(item["images"], list):
        return list(item["images"])
    pairs = []
    for k, v in item.items():
        m = IMG_KEY_RE.match(k)
        if m and isinstance(v, str) and v:
            idx = int(m.group(1))
            pairs.append((idx, v))
    pairs.sort(key=lambda x: x[0])
    return [v for _, v in pairs]

def build_prompt(tokenizer, system_prompt, question_text, num_images):
    content = [{"type": "image"}] * num_images
    content.append({"type": "text", "text": f"\n[Question]\n{question_text}"})
    return tokenizer.apply_chat_template(
        conversation=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

def infer_file(llm, question_file, output_jsonl, mode, image_root=None,
               batch_size=64, temperature=0.0, max_tokens=2048, stop_tokens=None,
               question_field="question"):
    import math
    from tqdm import tqdm
    stop_tokens = stop_tokens or ["<|im_end|>", "<|endoftext|>"]
    system_prompt = THINKING_SYSTEM_PROMPT if mode == "ffr" else RAW_QA_SYSTEM_PROMPT
    tokenizer = llm.get_tokenizer()

    ensure_dir(os.path.dirname(output_jsonl))
    writer = open(output_jsonl, "w")

    # 预计算总样本数，用于显示整体进度/总 batch
    def count_lines_fast(path):
        # 按行计数，开销小且通用
        with open(path, "rb") as f:
            return sum(1 for _ in f)

    total_samples = count_lines_fast(question_file)
    total_batches = math.ceil(total_samples / batch_size) if batch_size > 0 else 1

    # 两个进度条：样本级 + batch 级
    samples_bar = tqdm(total=total_samples, desc=f"Samples {os.path.basename(question_file)}", position=0, leave=True)
    batches_bar = tqdm(total=total_batches, desc="Batches", position=1, leave=True)

    buffer = []
    originals = []
    batch_idx = 0  # 已完成的 batch 计数

    def flush():
        nonlocal batch_idx
        if not buffer:
            return []
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=stop_tokens)
        current_batch_size = len(buffer)
        outputs = llm.generate(buffer, sp)
        # 更新 batch 进度（完成一个 batch）
        batch_idx += 1
        batches_bar.update(1)
        batches_bar.set_postfix({"size": current_batch_size, "idx": f"{batch_idx}/{total_batches}"})
        return outputs

    try:
        # 注意：这里不再用 tqdm 包裹迭代，因为我们要自己精确更新 samples_bar
        for item in load_jsonl(question_file):
            # 每读到一条样本就更新“总体样本进度”
            samples_bar.update(1)

            img_rel = collect_images_from_item(item)
            img_paths = resolve_paths(img_rel, image_root)
            imgs = [load_image_safe(p) for p in img_paths]
            imgs = [im for im in imgs if im is not None]
            if not imgs:
                # 跳过无效样本，但总体进度依然反映“读到的第几条”
                continue

            q_text = item.get(question_field, "")
            prompt = build_prompt(tokenizer, system_prompt, q_text, len(imgs))

            buffer.append({"prompt": prompt, "multi_modal_data": {"image": imgs}})
            originals.append(item)

            if len(buffer) >= batch_size:
                outs = flush()
                for out, orig in zip(outs, originals):
                    ans = out.outputs[0].text.strip()
                    rec = dict(orig)
                    rec["answer"] = ans  # 预测写到 answer
                    writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                buffer.clear()
                originals.clear()

        # 尾批
        if buffer:
            outs = flush()
            for out, orig in zip(outs, originals):
                ans = out.outputs[0].text.strip()
                rec = dict(orig)
                rec["answer"] = ans
                writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        writer.close()
        samples_bar.close()
        batches_bar.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tasks", type=str, default="tasks.yaml")
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--mode", type=str, choices=["ffr", "raw_qa"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import yaml
    with open(args.tasks, "r") as f:
        cfg = yaml.safe_load(f)

    defaults = cfg.get("defaults", {})
    tasks = cfg.get("tasks", [])
    mode = args.mode or defaults.get("mode", "raw_qa")

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=65536,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        mm_processor_cache_gb=0,
        enforce_eager=True,
        # compilation_config={"level": 0, "use_inductor": False, "use_cudagraph": False},
    )
    model_name = args.model.strip("/").split("/")[-1]

    summary = {}

    for t in tasks:
        name = t["name"]
        input_files = discover_input_files(t)
        image_root = t.get("image_root", defaults.get("image_root"))
        eval_type = t.get("eval_type", "choice")
        question_field = t.get("question_field", "question")
        gt_field = t.get("gt_field", "gt_answer")

        raw_dir = os.path.join(args.results_dir, model_name, "raw")
        metrics_dir = os.path.join(args.results_dir, model_name, "metrics")
        ensure_dir(raw_dir); ensure_dir(metrics_dir)

        # 逐文件推理，生成多个 raw 部分文件
        raw_parts = []
        for idx, qfile in enumerate(input_files):
            base = os.path.splitext(os.path.basename(qfile))[0]
            raw_out = os.path.join(raw_dir, f"{name}_{mode}_{idx:02d}_{base}.jsonl")
            raw_parts.append(raw_out)
            if not os.path.exists(raw_out) or args.force:
                print(f"[Run] {name} part {idx}: {qfile}")
                infer_file(
                    llm=llm,
                    question_file=qfile,
                    output_jsonl=raw_out,
                    mode=mode,
                    image_root=image_root,
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    question_field=question_field,
                )
            else:
                print(f"[Skip] exists: {raw_out}")

        # 聚合评测
        print(f"[Eval] {name} (parts={len(raw_parts)})")
        if eval_type == "choice":
            metrics = evaluate_choice_multi(raw_parts, gt_field=gt_field, question_field=question_field)
        else:
            metrics = evaluate_choice_multi(raw_parts, gt_field=gt_field, question_field=question_field)

        metrics_out = os.path.join(metrics_dir, f"{name}_{mode}.json")
        with open(metrics_out, "w") as mf:
            json.dump(metrics, mf, indent=2, ensure_ascii=False)

        summary[name] = metrics

    summary_out = os.path.join(args.results_dir, model_name, f"summary_{mode}.json")
    with open(summary_out, "w") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print(f"Summary -> {summary_out}")

if __name__ == "__main__":
    main()
