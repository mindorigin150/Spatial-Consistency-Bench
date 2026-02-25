import json
import math
import os
from multiprocessing import get_context
from typing import Any, Dict, List, Optional

from tqdm import tqdm

try:  # 可选依赖：仅在使用 vLLM 引擎时才需要
    from vllm import SamplingParams  # type: ignore[import]
except Exception:  # noqa: BLE001
    SamplingParams = None  # type: ignore[assignment]

from .utils import (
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


def _list_visible_gpus() -> List[str]:
    """获取当前进程可见的 GPU ID 列表（字符串形式）。"""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [x.strip() for x in env.split(",") if x.strip() != ""]
    try:
        import torch

        n = torch.cuda.device_count()
    except Exception:
        n = 0
    return [str(i) for i in range(n)]


def _shard_jsonl(input_path: str, num_shards: int, tmp_dir: str) -> List[str]:
    """将一个 JSONL 文件按行数平均切分为若干分片，返回分片路径列表。"""
    if num_shards <= 1:
        return [input_path]

    ensure_dir(tmp_dir)
    # 预先统计总行数
    with open(input_path, "rb") as f:
        total = sum(1 for _ in f)
    if total == 0:
        return [input_path]

    # 计算每个分片的目标行数（最后一个分片容纳剩余）
    base = total // num_shards
    rest = total % num_shards
    shard_sizes = [base + (1 if i < rest else 0) for i in range(num_shards)]

    shard_paths: List[str] = []
    writers = []
    for i in range(num_shards):
        shard_path = os.path.join(tmp_dir, f"shard_{i:02d}.jsonl")
        shard_paths.append(shard_path)
        writers.append(open(shard_path, "w", encoding="utf-8"))

    try:
        shard_idx = 0
        written_in_shard = 0
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                while shard_idx < num_shards and shard_sizes[shard_idx] == 0:
                    shard_idx += 1
                    written_in_shard = 0
                if shard_idx >= num_shards:
                    break
                writers[shard_idx].write(line)
                written_in_shard += 1
                shard_sizes[shard_idx] -= 1
    finally:
        for w in writers:
            w.close()

    return shard_paths


def _bagel_worker(args: Dict[str, Any], cuda_devices: Optional[str]) -> None:
    """子进程入口：在独立进程中运行一次 Bagel 推理。"""
    if cuda_devices is not None:
        # 在用户视角下显示物理 GPU 分配情况（在设置 CUDA_VISIBLE_DEVICES 之前打印）
        print(f"[Bagel worker] Assigned physical GPU(s): {cuda_devices}")
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    # 延迟导入，避免在主进程中过早初始化 GPU 相关状态
    from infer import run_bagel_inference

    run_bagel_inference(**args)


def run_inference(
    engine: str,
    *,
    model_config: Dict[str, Any],
    input_jsonl: str,
    output_jsonl: str,
    image_root: Optional[str] = None,
    mode: str = "qa",
    extra_args: Optional[Dict[str, Any]] = None,
) -> None:
    """统一的推理调度入口。

    - engine: 引擎名称，例如 "vllm"、"bagel"。
    - model_config: 与模型相关的配置，内容由各引擎自行约定。
    - input_jsonl: 统一 JSONL 输入路径。
    - output_jsonl: 带模型输出的 JSONL 输出路径。
    - image_root: 图片根目录，可为 None。
    - mode: 模式标记（例如 "qa" / "text_cot" / "interleaved_cot"），具体含义由引擎解释。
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
    if SamplingParams is None:
        raise ImportError(
            "未安装 vllm，无法使用 vLLM 推理引擎。"
            " 请先安装 vllm（例如 `pip install vllm`），"
            "或者在 CLI 中选择 `--engine bagel`。"
        )
    if extra_args is None:
        extra_args = {}

    llm = model_config["llm"]
    batch_size = int(model_config.get("batch_size", 64))
    temperature = float(model_config.get("temperature", 0.0))
    max_tokens = int(model_config.get("max_tokens", 2048))
    stop_tokens = extra_args.get("stop_tokens") or ["<|im_end|>", "<|endoftext|>"]
    question_field = extra_args.get("question_field", "question")

    if mode == "interleaved_cot":
        raise ValueError(
            "vLLM 引擎不支持 interleaved_cot 模式。"
            "该模式仅 Bagel 引擎支持，请改用 --engine bagel。"
        )
    system_prompt = THINKING_SYSTEM_PROMPT if mode == "text_cot" else RAW_QA_SYSTEM_PROMPT
    tokenizer = llm.get_tokenizer()

    ensure_dir(os.path.dirname(output_jsonl))
    writer = open(output_jsonl, "w", encoding="utf-8")

    def count_lines_fast(path: str) -> int:
        with open(path, "rb") as f:
            return sum(1 for _ in f)

    total_samples = count_lines_fast(input_jsonl)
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
        for item in load_jsonl(input_jsonl):
            samples_bar.update(1)

            img_rel = collect_images_from_item(item)
            img_paths = resolve_paths(img_rel, image_root)
            imgs = [load_image_safe(p) for p in img_paths]
            imgs = [im for im in imgs if im is not None]
            if not imgs:
                continue

            q_text = item.get(question_field, "")

            # CrossPoint：在原问题后拼接官方的坐标指令，并补充坐标格式说明。
            # 与 CrossPoint/eval/eval_opensource.py 中的逻辑保持一致：
            #   question = question + ' Output the point coordinates in JSON format.'
            benchmark_name = extra_args.get("benchmark")
            if benchmark_name == "crosspoint":
                item_type = item.get("type", "")
                if item_type in ["Fine-grained Grounding", "Correspondence-Pointing"]:
                    suffix = " Output the point coordinates in JSON format."
                    coord_format = (
                        extra_args.get("coord_format")
                        or extra_args.get("coordinate_format")
                        or "absolute"
                    )
                    if coord_format == "relative_1000":
                        suffix += " Use coordinates normalized to the range [0, 1000] (x, y)."
                    elif coord_format == "relative_1":
                        suffix += " Use coordinates normalized to the range [0, 1] (x, y)."
                    else:
                        suffix += " Use absolute pixel coordinates (x, y) on the image."
                    q_text = q_text + suffix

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
                writer.flush()
                buffer.clear()
                originals.clear()

        if buffer:
            outs = flush()
            for out, orig in zip(outs, originals):
                ans = out.outputs[0].text.strip()
                rec = dict(orig)
                rec["answer"] = ans
                writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            writer.flush()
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
    if extra_args is None:
        extra_args = {}

    image_base_dir = image_root or "."

    kwargs: Dict[str, Any] = {
        "model_path": model_config["model_path"],
        "input_file": input_jsonl,
        "output_file": output_jsonl,
        "image_base_dir": image_base_dir,
    }

    # 断点续跑：resume_from 由 CLI 根据已有输出行数计算后传入
    resume_from = int(
        extra_args.get(
            "resume_from",
            model_config.get("resume_from", 0),
        )
        or 0
    )

    # 允许通过 model_config 或 extra_args 覆盖 Bagel 推理相关超参
    bagel_keys = [
        "num_gpus",
        "checkpoint_file",
        "max_mem_per_gpu",
        "seed",
        "mode",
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
        "verbose",
        "save_cot_artifacts",
    ]

    for key in bagel_keys:
        if key in model_config:
            kwargs[key] = model_config[key]
        elif key in extra_args:
            kwargs[key] = extra_args[key]

    # 将 benchmark / 坐标格式信息透传给 Bagel 推理脚本，便于在其中拼接
    # CrossPoint 专用的坐标输出指令。
    benchmark = extra_args.get("benchmark")
    if benchmark:
        kwargs["benchmark"] = benchmark
    coord_format = extra_args.get("coord_format") or extra_args.get("coordinate_format")
    if coord_format:
        kwargs["coord_format"] = coord_format
            
    # 直接透传 mode 给 infer.py（infer.py 本身使用 qa/text_cot/interleaved_cot）
    if mode in ("qa", "text_cot", "interleaved_cot"):
        kwargs["mode"] = mode
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # 数据并行：num_workers>1 时按 JSONL 分片，多进程并发推理
    num_workers = int(extra_args.get("num_workers", model_config.get("num_workers", 1)))

    # 当前仅在单 worker 模式下支持基于 JSONL 行数的断点续跑。
    # 若用户同时指定了 resume_from>0 且 num_workers>1，则回退到单 worker，
    # 避免在分片模式下错误地在每个 shard 内重复跳过样本。
    if resume_from > 0 and num_workers > 1:
        print(
            "[Bagel] 检测到 num_workers>1 且启用了断点续跑，"
            "当前版本仅在单 worker 模式下支持 resume，"
            "将自动回退到 num_workers=1。"
        )
        num_workers = 1

    if num_workers <= 1:
        # 单进程路径，直接调用
        # 默认在评测工具中关闭逐样本详细日志，可通过 verbose=True 打开
        kwargs.setdefault("verbose", False)
        if resume_from > 0:
            kwargs["resume_from"] = resume_from
        from infer import run_bagel_inference

        run_bagel_inference(**kwargs)
        return

    visible_gpus = _list_visible_gpus()
    if not visible_gpus:
        raise RuntimeError("No CUDA device available but num_workers > 1 was requested.")

    # worker 数量不能超过可见 GPU 数量
    max_workers = len(visible_gpus)
    if num_workers > max_workers:
        num_workers = max_workers

    # 每个 worker 只使用单卡；具体分片由 CUDA_VISIBLE_DEVICES 控制
    kwargs["num_gpus"] = 1
    kwargs.setdefault("verbose", False)

    tmp_dir = os.path.join(os.path.dirname(output_jsonl) or ".", ".bagel_shards")
    ensure_dir(tmp_dir)
    shard_inputs = _shard_jsonl(input_jsonl, num_workers, tmp_dir)

    ctx = get_context("spawn")
    procs = []
    shard_outputs: List[str] = []

    # 为每个 shard 分配一个 GPU，如果 shard 数量少于 GPU，则只使用前 num_workers 张
    for idx, shard_in in enumerate(shard_inputs):
        shard_out = os.path.join(tmp_dir, f"shard_{idx:02d}_out.jsonl")
        shard_outputs.append(shard_out)

        worker_args = dict(kwargs)
        worker_args["input_file"] = shard_in
        worker_args["output_file"] = shard_out

        # 如果启用了 CoT 推理，为每个 worker 使用独立的 output_dir，防止文件夹命名冲突
        if worker_args.get("mode", "qa") == "interleaved_cot":
            base_output_dir = worker_args.get("output_dir", "inference_outputs")
            worker_args["output_dir"] = os.path.join(base_output_dir, f"shard_{idx:02d}")

        gpu_id = visible_gpus[idx % len(visible_gpus)]
        p = ctx.Process(target=_bagel_worker, args=(worker_args, gpu_id))
        p.start()
        procs.append(p)

    # 等待所有子进程结束
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Bagel worker process exited with code {p.exitcode}")

    # 合并各分片输出为最终 JSONL
    ensure_dir(os.path.dirname(output_jsonl))
    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for shard_out in shard_outputs:
            if not os.path.exists(shard_out):
                continue
            with open(shard_out, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)

    # 分片文件保留在 .bagel_shards 中，方便排查问题，如需可后续清理


register_engine("bagel", bagel_engine)
