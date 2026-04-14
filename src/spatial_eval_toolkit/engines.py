import json
import math
import os
import shutil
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
    """单 worker / 静态分片模式的子进程入口（保留以兼容旧调用路径）。"""
    if cuda_devices is not None:
        print(f"[Bagel worker] Assigned physical GPU(s): {cuda_devices}")
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    from infer import run_bagel_inference

    run_bagel_inference(**args)


def _bagel_queue_worker(
    worker_kwargs: Dict[str, Any],
    cuda_devices: Optional[str],
    task_q,
    result_q,
) -> None:
    """动态负载均衡模式的子进程入口：一次 setup，循环从 task_q 拉任务。"""
    if cuda_devices is not None:
        print(f"[Bagel worker] Assigned physical GPU(s): {cuda_devices}")
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    import argparse
    from infer import run_bagel_worker_loop

    ns = argparse.Namespace(**worker_kwargs)
    run_bagel_worker_loop(ns, task_q, result_q)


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
    - "_model_cfg": 完整 YAML 配置，用于读取 stop_tokens/system_prompts 等。
    """
    if SamplingParams is None:
        raise ImportError(
            "未安装 vllm，无法使用 vLLM 推理引擎。"
            " 请先安装 vllm（例如 `pip install vllm`），"
            "或者在 CLI 中选择 `--engine bagel`。"
        )
    if extra_args is None:
        extra_args = {}

    cfg = model_config.get("_model_cfg", {})
    inf_cfg = cfg.get("inference", {})
    prompts_cfg = cfg.get("system_prompts", {})

    llm = model_config["llm"]
    # 超参直接从 model_config（已由 cli 从 YAML 填充）读取
    batch_size = int(model_config.get("batch_size", 64))
    temperature = float(model_config.get("temperature", 0.0))
    max_tokens = int(model_config.get("max_tokens", 2048))
    stop_tokens = inf_cfg.get("stop_tokens", ["<|im_end|>", "<|endoftext|>"])
    question_field = extra_args.get("question_field", "question")

    if mode == "interleaved_cot":
        raise ValueError(
            "vLLM 引擎不支持 interleaved_cot 模式。"
            "该模式仅 Bagel 引擎支持，请改用 --engine bagel。"
        )

    # system prompt 从 YAML 读，保留硬编码 fallback
    if mode == "text_cot":
        system_prompt = prompts_cfg.get("text_cot", THINKING_SYSTEM_PROMPT)
    else:
        system_prompt = prompts_cfg.get("qa", RAW_QA_SYSTEM_PROMPT)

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

    所有推理超参从 model_config["_model_cfg"]（YAML 配置）中读取，
    不再通过 bagel_keys 列表遍历式透传。
    """
    if extra_args is None:
        extra_args = {}

    cfg = model_config.get("_model_cfg", {})
    model_sect = cfg.get("model", {})
    inf_cfg = cfg.get("inference", {})
    modes_cfg = cfg.get("modes", {})
    dp_cfg = cfg.get("data_parallel", {})

    image_base_dir = image_root or "."

    kwargs: Dict[str, Any] = {
        "model_path": model_config["model_path"],
        "input_file": input_jsonl,
        "output_file": output_jsonl,
        "image_base_dir": image_base_dir,
        "mode": mode,
        # 从 YAML 配置读取所有超参
        "checkpoint_file": model_sect.get("checkpoint_file", "model_bf16.safetensors"),
        "max_mem_per_gpu": model_sect.get("max_mem_per_gpu", "80GiB"),
        "seed": inf_cfg.get("seed", 42),
        "do_sample": inf_cfg.get("do_sample", True),
        "text_temperature": inf_cfg.get("text_temperature", 0.3),
        "cfg_text_scale": inf_cfg.get("cfg_text_scale", 4.0),
        "cfg_img_scale": inf_cfg.get("cfg_img_scale", 2.0),
        "num_timesteps": inf_cfg.get("num_timesteps", 50),
        "timestep_shift": inf_cfg.get("timestep_shift", 3.0),
        "cfg_renorm_min": inf_cfg.get("cfg_renorm_min", 0.0),
        "cfg_renorm_type": inf_cfg.get("cfg_renorm_type", "text_channel"),
        "max_think_token_n": inf_cfg.get("max_think_token_n", 1000),
        # 完整 YAML 配置透传给 infer.py
        "model_yaml_config": cfg,
    }

    # 模式专属参数
    mode_cfg = modes_cfg.get(mode, {})
    if "max_cot_iterations" in mode_cfg:
        kwargs["max_cot_iterations"] = mode_cfg["max_cot_iterations"]
    if mode_cfg.get("save_cot_artifacts", False):
        kwargs["save_cot_artifacts"] = True

    # extra_args 中的 save_cot_artifacts / output_dir 优先
    if extra_args.get("save_cot_artifacts"):
        kwargs["save_cot_artifacts"] = True
    if "output_dir" in extra_args:
        kwargs["output_dir"] = extra_args["output_dir"]

    # 断点续跑：resume_from 由 CLI 根据已有输出行数计算后传入
    resume_from = int(
        extra_args.get(
            "resume_from",
            model_config.get("resume_from", 0),
        )
        or 0
    )

    # 将 benchmark / 坐标格式信息透传给 Bagel 推理脚本，便于在其中拼接
    # CrossPoint 专用的坐标输出指令。
    benchmark = extra_args.get("benchmark")
    if benchmark:
        kwargs["benchmark"] = benchmark
    coord_format = extra_args.get("coord_format") or extra_args.get("coordinate_format")
    if coord_format:
        kwargs["coord_format"] = coord_format
    question_field = extra_args.get("question_field")
    if question_field:
        kwargs["question_field"] = question_field

    # mode 校验
    if mode not in ("qa", "text_cot", "interleaved_cot"):
        raise ValueError(f"Unsupported mode: {mode}")

    # 数据并行：
    # - num_workers：占用的可见 GPU 数量上限
    # - workers_per_gpu：每张 GPU 上跑几个独立推理进程（≥2 时建议启用 CUDA MPS，
    #   否则驱动会对多进程 kernel 做 time-slice，吞吐收益有限）
    num_workers = int(dp_cfg.get("num_workers", model_config.get("num_workers", 1)))
    workers_per_gpu = int(dp_cfg.get("workers_per_gpu", model_config.get("workers_per_gpu", 1)))
    if workers_per_gpu < 1:
        workers_per_gpu = 1

    # 当前仅在单 worker 模式下支持基于 JSONL 行数的断点续跑。
    # 若用户同时指定了 resume_from>0 且 num_workers>1，则回退到单 worker，
    # 避免在分片模式下错误地在每个 shard 内重复跳过样本。
    if resume_from > 0 and (num_workers > 1 or workers_per_gpu > 1):
        print(
            "[Bagel] 检测到多进程并行（num_workers>1 或 workers_per_gpu>1）且启用了断点续跑，"
            "当前版本仅在单 worker 模式下支持 resume，"
            "将自动回退到 num_workers=1, workers_per_gpu=1。"
        )
        num_workers = 1
        workers_per_gpu = 1

    if num_workers <= 1 and workers_per_gpu <= 1:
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

    # 每个 worker 只使用单卡；具体分配由 CUDA_VISIBLE_DEVICES 控制
    kwargs["num_gpus"] = 1
    kwargs.setdefault("verbose", False)

    # 为 worker 侧的 Namespace 补齐 run_bagel_worker_loop 需要的默认字段，
    # 这些字段原本由 run_bagel_inference 的签名默认值提供，动态调度下
    # 直接构造 Namespace 所以需要显式设默认。
    worker_kwargs_base: Dict[str, Any] = dict(kwargs)
    worker_kwargs_base.setdefault("base_model_path", None)
    worker_kwargs_base.setdefault("benchmark", None)
    worker_kwargs_base.setdefault("coord_format", None)
    worker_kwargs_base.setdefault("question_field", None)
    worker_kwargs_base.setdefault("output_dir", "inference_outputs")
    worker_kwargs_base.setdefault("max_cot_iterations", 10)
    worker_kwargs_base.setdefault("save_cot_artifacts", False)
    # 动态调度模式下 worker 不从 input_file 读、也不写 output_file（由主进程统一写）
    worker_kwargs_base["resume_from"] = 0
    worker_kwargs_base["quiet"] = not worker_kwargs_base.get("verbose", False)

    # 实际起的 worker 进程总数 = 每张卡可见 GPU × 每卡并发 worker 数
    total_procs = num_workers * workers_per_gpu
    if workers_per_gpu > 1:
        print(
            f"[Bagel] 多卡多 worker：{num_workers} GPU × {workers_per_gpu} workers/GPU "
            f"= {total_procs} 进程。若未启用 CUDA MPS，多进程 kernel 会被驱动 time-slice，"
            f"建议在启动脚本中先运行 `nvidia-cuda-mps-control -d`。"
        )

    ctx = get_context("spawn")
    task_q = ctx.Queue(maxsize=total_procs * 8)
    result_q = ctx.Queue()

    procs = []
    global_idx = 0
    for gpu_slot in range(num_workers):
        gpu_id = visible_gpus[gpu_slot % len(visible_gpus)]
        for sub in range(workers_per_gpu):
            per_worker = dict(worker_kwargs_base)
            if per_worker.get("mode", "qa") == "interleaved_cot":
                base_output_dir = per_worker.get("output_dir", "inference_outputs")
                # 用全局 worker idx 做子目录命名，保证每卡多 worker 时不撞目录
                per_worker["output_dir"] = os.path.join(
                    base_output_dir, f"worker_{global_idx:02d}"
                )
            p = ctx.Process(
                target=_bagel_queue_worker,
                args=(per_worker, gpu_id, task_q, result_q),
            )
            p.start()
            procs.append(p)
            global_idx += 1

    # 加载所有样本到主进程内存，由生产线程按序入队
    samples = list(load_jsonl(input_jsonl))
    total = len(samples)

    def _producer():
        for i, s in enumerate(samples):
            task_q.put((i, s))
        for _ in range(total_procs):
            task_q.put(None)

    import threading
    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    # 消费端：滑动窗口有序写入（保持与输入行序一致）
    ensure_dir(os.path.dirname(output_jsonl))
    pending: Dict[int, Dict[str, Any]] = {}
    next_idx = 0
    done = 0
    success_count = 0
    try:
        with open(output_jsonl, "w", encoding="utf-8") as fout, \
             tqdm(total=total, desc="Bagel (queue)") as bar:
            while done < total:
                idx, record, err = result_q.get()
                done += 1
                bar.update(1)
                if err is not None:
                    # 任一 worker 报错 → 立刻终止 worker 池并向上抛
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    raise RuntimeError(f"Bagel worker error on sample {idx}: {err}")
                if record.get("success"):
                    success_count += 1
                pending[idx] = record
                while next_idx in pending:
                    fout.write(json.dumps(pending.pop(next_idx), ensure_ascii=False) + "\n")
                    fout.flush()
                    next_idx += 1
    finally:
        prod_thread.join(timeout=5)
        for p in procs:
            p.join(timeout=10)

    for p in procs:
        if p.exitcode not in (0, None):
            raise RuntimeError(f"Bagel worker process exited with code {p.exitcode}")

    print(f"\n[Bagel] Queue-based inference done: {success_count}/{total} success")


register_engine("bagel", bagel_engine)


def joyai_engine(
    *,
    model_config: Dict[str, Any],
    input_jsonl: str,
    output_jsonl: str,
    image_root: Optional[str],
    mode: str,
    extra_args: Optional[Dict[str, Any]] = None,
) -> None:
    """基于 JoyAI-Image Understanding (Qwen3VL) 的推理引擎实现。

    要求 model_config 至少包含：
    - "model_obj": 已加载的 Qwen3VLForConditionalGeneration 实例
    - "processor": 对应的 AutoProcessor 实例
    - "device": torch.device
    可选：
    - "max_new_tokens"、"temperature"、"top_p"、"top_k" 等推理超参
    - "_model_cfg": 完整 YAML 配置，用于读取 system_prompts 等

    仅支持 qa / text_cot 模式，interleaved_cot 会报错（与 vllm_engine 一致）。
    """
    # 延迟导入 torch，避免主进程在未使用 joyai 时加载
    import torch  # noqa: WPS433

    if extra_args is None:
        extra_args = {}

    cfg = model_config.get("_model_cfg", {})
    inf_cfg = cfg.get("inference", {})
    prompts_cfg = cfg.get("system_prompts", {})

    model = model_config["model_obj"]
    processor = model_config["processor"]
    device = model_config["device"]

    max_new_tokens = int(model_config.get("max_new_tokens", inf_cfg.get("max_new_tokens", 2048)))
    temperature = float(model_config.get("temperature", inf_cfg.get("temperature", 0.0)))
    top_p = float(model_config.get("top_p", inf_cfg.get("top_p", 0.8)))
    top_k = int(model_config.get("top_k", inf_cfg.get("top_k", 50)))

    question_field = extra_args.get("question_field", "question")

    if mode == "interleaved_cot":
        raise ValueError(
            "JoyAI 引擎不支持 interleaved_cot 模式。"
            "该模式仅 Bagel 引擎支持，请改用 --engine bagel。"
        )

    if mode == "text_cot":
        system_prompt = prompts_cfg.get("text_cot", THINKING_SYSTEM_PROMPT)
    else:
        system_prompt = prompts_cfg.get("qa", RAW_QA_SYSTEM_PROMPT)

    ensure_dir(os.path.dirname(output_jsonl))
    writer = open(output_jsonl, "w", encoding="utf-8")

    def count_lines_fast(path: str) -> int:
        with open(path, "rb") as f:
            return sum(1 for _ in f)

    total_samples = count_lines_fast(input_jsonl)
    samples_bar = tqdm(
        total=total_samples,
        desc=f"Samples {os.path.basename(input_jsonl)}",
        position=0,
        leave=True,
    )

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

            # CrossPoint：追加坐标格式说明，与 vllm_engine 保持行为一致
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

            # Qwen3VL processor 要求 user.content 内嵌真实 PIL 图像
            image_content = [{"type": "image", "image": img} for img in imgs]
            user_text = f"\n[Question]\n{q_text}"
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": image_content + [{"type": "text", "text": user_text}],
                },
            ]

            text_input = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(
                text=[text_input],
                images=imgs,
                padding=True,
                return_tensors="pt",
            ).to(device)

            gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
            if temperature == 0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                gen_kwargs["top_k"] = top_k

            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            ans = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            rec = dict(item)
            rec["answer"] = ans
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            writer.flush()
    finally:
        writer.close()
        samples_bar.close()


register_engine("joyai", joyai_engine)
