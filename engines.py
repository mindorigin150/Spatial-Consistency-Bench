import json
import math
import os
from typing import Any, Dict, Optional

from tqdm import tqdm
from vllm import SamplingParams

from utils import (
    collect_images_from_item,
    ensure_dir,
    load_image_safe,
    load_jsonl,
    resolve_paths,
)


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


ENGINES: Dict[str, Any] = {}


def register_engine(name: str, fn) -> None:
    """注册推理引擎实现。"""
    ENGINES[name] = fn


def run_inference(
    engine: str,
    *,
    model_config: Dict[str, Any],
    input_jsonl: str,
    output_jsonl: str,
    image_root: Optional[str] = None,
    mode: str = "raw_qa",
    extra_args: Optional[Dict[str, Any]] = None,
) -> None:
    """统一的推理调度入口。

    - engine: 引擎名称，例如 "vllm"、"bagel"。
    - model_config: 与模型相关的配置，内容由各引擎自行约定。
    - input_jsonl: 统一 JSONL 输入路径。
    - output_jsonl: 带模型输出的 JSONL 输出路径。
    - image_root: 图片根目录，可为 None。
    - mode: 模式标记（例如 "raw_qa" / "ffr"），具体含义由引擎解释。
    - extra_args: 额外参数字典，用于补充各引擎的可选配置。
    """
    if extra_args is None:
        extra_args = {}
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine: {engine!r}")
    return ENGINES[engine](
        model_config=model_config,
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        image_root=image_root,
        mode=mode,
        extra_args=extra_args,
    )


def _build_prompt(tokenizer, system_prompt: str, question_text: str, num_images: int) -> str:
    """构建多图输入的对话模板 prompt。"""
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


def vllm_engine(
    *,
    model_config: Dict[str, Any],
    input_jsonl: str,
    output_jsonl: str,
    image_root: Optional[str],
    mode: str,
    extra_args: Optional[Dict[str, Any]] = None,
) -> None:
    """基于 vLLM 的推理引擎实现。

    要求 model_config 至少包含：
    - "llm": 已初始化好的 vllm.LLM 实例
    可选：
    - "batch_size"、"temperature"、"max_tokens" 等推理超参。
    """
    if extra_args is None:
        extra_args = {}

    llm = model_config["llm"]
    resume_from = int(extra_args.get("resume_from", 0) or 0)
    batch_size = int(model_config.get("batch_size", 64))
    temperature = float(model_config.get("temperature", 0.0))
    max_tokens = int(model_config.get("max_tokens", 2048))
    stop_tokens = extra_args.get("stop_tokens") or ["<|im_end|>", "<|endoftext|>"]
    question_field = extra_args.get("question_field", "question")

    system_prompt = THINKING_SYSTEM_PROMPT if mode == "ffr" else RAW_QA_SYSTEM_PROMPT
    tokenizer = llm.get_tokenizer()

    ensure_dir(os.path.dirname(output_jsonl))
    write_mode = "a" if resume_from > 0 and os.path.exists(output_jsonl) else "w"
    writer = open(output_jsonl, write_mode, encoding="utf-8")

    def count_lines_fast(path: str) -> int:
        with open(path, "rb") as f:
            return sum(1 for _ in f)

    total_all = count_lines_fast(input_jsonl)
    if resume_from > 0 and resume_from < total_all:
        total_samples = total_all - resume_from
    else:
        total_samples = total_all
    total_batches = math.ceil(total_samples / batch_size) if batch_size > 0 else 1

    samples_bar = tqdm(
        total=total_samples,
        desc=f"Samples {os.path.basename(input_jsonl)}",
        position=0,
        leave=True,
    )
    batches_bar = tqdm(total=total_batches, desc="Batches", position=1, leave=True)

    buffer = []
    originals = []
    batch_idx = 0

    def flush():
        nonlocal batch_idx
        if not buffer:
            return []
        sp = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop_tokens,
        )
        current_batch_size = len(buffer)
        outputs = llm.generate(buffer, sp)
        batch_idx += 1
        batches_bar.update(1)
        batches_bar.set_postfix(
            {"size": current_batch_size, "idx": f"{batch_idx}/{total_batches}"}
        )
        return outputs

    try:
        idx = 0
        for item in load_jsonl(input_jsonl):
            if idx < resume_from:
                idx += 1
                continue

            samples_bar.update(1)

            img_rel = collect_images_from_item(item)
            img_paths = resolve_paths(img_rel, image_root)
            imgs = [load_image_safe(p) for p in img_paths]
            imgs = [im for im in imgs if im is not None]
            if not imgs:
                continue

            q_text = item.get(question_field, "")
            prompt = _build_prompt(tokenizer, system_prompt, q_text, len(imgs))

            buffer.append({"prompt": prompt, "multi_modal_data": {"image": imgs}})
            originals.append(item)

            if len(buffer) >= batch_size:
                outs = flush()
                for out, orig in zip(outs, originals):
                    ans = out.outputs[0].text.strip()
                    rec = dict(orig)
                    rec["answer"] = ans
                    writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                buffer.clear()
                originals.clear()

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


register_engine("vllm", vllm_engine)


def bagel_engine(
    *,
    model_config: Dict[str, Any],
    input_jsonl: str,
    output_jsonl: str,
    image_root: Optional[str],
    mode: str,
    extra_args: Optional[Dict[str, Any]] = None,
) -> None:
    """基于 Bagel (`infer.py`) 的推理引擎实现。

    当前实现侧重于提供统一入口，具体超参映射通过 model_config/extra_args 传入。
    """
    from infer import run_bagel_inference

    if extra_args is None:
        extra_args = {}

    image_base_dir = image_root or "."

    kwargs: Dict[str, Any] = {
        "model_path": model_config["model_path"],
        "input_file": input_jsonl,
        "output_file": output_jsonl,
        "image_base_dir": image_base_dir,
    }

    # 允许通过 model_config 或 extra_args 覆盖 Bagel 推理相关超参
    bagel_keys = [
        "num_gpus",
        "checkpoint_file",
        "max_mem_per_gpu",
        "seed",
        "enable_cot",
        "max_cot_iterations",
        "do_sample",
        "text_temperature",
        "cfg_text_scale",
        "cfg_img_scale",
        "num_timesteps",
        "timestep_shift",
        "cfg_renorm_min",
        "cfg_renorm_type",
        "output_dir",
    ]

    for key in bagel_keys:
        if key in model_config:
            kwargs[key] = model_config[key]
        elif key in extra_args:
            kwargs[key] = extra_args[key]

    # 透传基准信息与断点续跑配置给 Bagel 推理入口
    benchmark = extra_args.get("benchmark")
    coord_format = extra_args.get("coord_format")
    resume_from = extra_args.get("resume_from")
    if benchmark is not None:
        kwargs["benchmark"] = benchmark
    if coord_format is not None:
        kwargs["coord_format"] = coord_format
    if resume_from is not None:
        kwargs["resume_from"] = int(resume_from)

    run_bagel_inference(**kwargs)


register_engine("bagel", bagel_engine)
