"""统一的命令行入口（与根目录 run_benchmark.py 对应）。

可以通过以下方式使用：

- repo 内直接运行：
  ``python -m spatial_eval_toolkit.cli --model ...``
- 安装为包后：
  ``python -m spatial_eval_toolkit.cli --model ...``

根目录的 ``run_benchmark.py`` 只是一个薄封装，会直接调用这里的 ``main``。
"""

import argparse
import json
import os
import shutil
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np

try:  # 可选依赖：仅在使用 vLLM 引擎时才需要
    from vllm import LLM  # type: ignore[import]
except Exception:  # noqa: BLE001
    LLM = None  # type: ignore[assignment]

from .benchmarks import get_adapter
from .config import load_model_config
from .engines import run_inference
from .utils import (
    build_benchmark_results_path,
    build_task_output_path,
    ensure_dir,
)


def _parse_csv_arg(value: str | None) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def _load_tasks(tasks_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import yaml

    with open(tasks_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    defaults: Dict[str, Any] = cfg.get("defaults", {}) or {}
    raw_tasks = cfg.get("tasks", []) or []

    tasks: List[Dict[str, Any]] = []
    for t in raw_tasks:
        merged = dict(defaults)
        merged.update(t or {})
        if "name" not in merged:
            raise ValueError(f"Task missing 'name': {t!r}")
        if "benchmark" not in merged:
            raise ValueError(f"Task {merged['name']!r} missing 'benchmark'")
        tasks.append(merged)
    return defaults, tasks


def _apply_data_root(tasks: List[Dict[str, Any]], data_root: str) -> None:
    if not data_root:
        return
    for task in tasks:
        for key in ("input_path", "image_root", "file_root"):
            if key in task and isinstance(task[key], str):
                path = task[key]
                if path and not os.path.isabs(path):
                    task[key] = os.path.join(data_root, path)
        for key in ("input_paths", "test_files"):
            if key in task and isinstance(task[key], list):
                new_list = []
                for path in task[key]:
                    if isinstance(path, str) and path and not os.path.isabs(path):
                        new_list.append(os.path.join(data_root, path))
                    else:
                        new_list.append(path)
                task[key] = new_list


def _filter_tasks(
    tasks: List[Dict[str, Any]],
    benchmark_filter: List[str],
    task_filter: List[str],
) -> List[Dict[str, Any]]:
    if benchmark_filter:
        tasks = [t for t in tasks if t.get("benchmark") in benchmark_filter]
    if task_filter:
        selected: List[Dict[str, Any]] = []
        for t in tasks:
            name = str(t.get("name", ""))
            if any(f in name for f in task_filter):
                selected.append(t)
        tasks = selected
    return tasks


def _build_model_config(args: argparse.Namespace, model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """根据已加载的 YAML 配置构建 model_config dict。"""
    model_name = args.model

    if args.engine == "vllm":
        if LLM is None:
            raise ImportError(
                "未安装 vllm，无法使用 --engine vllm。"
                " 请先安装 vllm（例如 `pip install vllm`），"
                "或者改用 `--engine bagel`。"
            )
        init_cfg = model_cfg.get("model_init", {})
        llm = LLM(
            model=model_name,
            trust_remote_code=init_cfg.get("trust_remote_code", True),
            tensor_parallel_size=init_cfg.get("tensor_parallel_size", 1),
            max_model_len=init_cfg.get("max_model_len", 65536),
            dtype=init_cfg.get("dtype", "bfloat16"),
            gpu_memory_utilization=init_cfg.get("gpu_memory_utilization", 0.9),
            mm_processor_cache_gb=init_cfg.get("mm_processor_cache_gb", 0),
            enforce_eager=init_cfg.get("enforce_eager", True),
        )
        inf_cfg = model_cfg.get("inference", {})
        return {
            "llm": llm,
            "model": model_name,
            "batch_size": inf_cfg.get("batch_size", 64),
            "temperature": inf_cfg.get("temperature", 0.0),
            "max_tokens": inf_cfg.get("max_tokens", 2048),
            "_model_cfg": model_cfg,   # 完整配置透传
        }

    if args.engine == "bagel":
        dp_cfg = model_cfg.get("data_parallel", {})
        return {
            "model_path": model_name,
            "num_workers": dp_cfg.get("num_workers", 1),
            "_model_cfg": model_cfg,   # 完整配置透传
        }

    if args.engine == "joyai":
        # 延迟导入：只有真正选择 joyai 时才加载 torch / transformers
        import sys
        import torch

        # 将 JoyAI-Image/src 注入 sys.path，与 inference_und.py 的约定保持一致
        project_root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        joyai_src = os.path.join(project_root, "JoyAI-Image", "src")
        if os.path.isdir(joyai_src) and joyai_src not in sys.path:
            sys.path.insert(0, joyai_src)

        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        init_cfg = model_cfg.get("model_init", {})
        inf_cfg = model_cfg.get("inference", {})

        ckpt_root = os.path.expanduser(model_name)
        text_encoder_path = os.path.join(ckpt_root, "JoyAI-Image-Und")
        if not os.path.isdir(text_encoder_path):
            raise FileNotFoundError(
                f"JoyAI checkpoint 目录缺少 JoyAI-Image-Und/ 子目录: {ckpt_root}"
            )

        dtype_name = str(init_cfg.get("dtype", "bfloat16")).lower()
        dtype_alias = {
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32",
        }
        dtype = getattr(torch, dtype_alias.get(dtype_name, dtype_name))

        device_str = init_cfg.get("device", "cuda:0")
        device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            dtype = torch.float32

        print(f"[JoyAI] Loading MLLM from: {text_encoder_path}")
        print(f"[JoyAI] Device: {device}, dtype: {dtype}")

        model_obj = Qwen3VLForConditionalGeneration.from_pretrained(
            text_encoder_path,
            torch_dtype=dtype,
            local_files_only=init_cfg.get("local_files_only", True),
            trust_remote_code=init_cfg.get("trust_remote_code", True),
        ).to(device).eval()

        processor = AutoProcessor.from_pretrained(
            text_encoder_path,
            local_files_only=init_cfg.get("local_files_only", True),
            trust_remote_code=init_cfg.get("trust_remote_code", True),
        )

        return {
            "model_obj": model_obj,
            "processor": processor,
            "device": device,
            "ckpt_root": ckpt_root,
            "max_new_tokens": inf_cfg.get("max_new_tokens", 2048),
            "temperature": inf_cfg.get("temperature", 0.0),
            "top_p": inf_cfg.get("top_p", 0.8),
            "top_k": inf_cfg.get("top_k", 50),
            "batch_size": inf_cfg.get("batch_size", 1),
            "_model_cfg": model_cfg,
        }

    raise ValueError(f"Unknown engine: {args.engine!r}")


def _save_experiment_meta(
    exp_outputs_root: str,
    experiment_id: str,
    args: argparse.Namespace,
    model_name: str,
    global_mode: str,
    num_runs: int,
    model_cfg: Dict[str, Any],
) -> None:
    """保存配置快照与实验元信息到实验根目录。"""
    ensure_dir(exp_outputs_root)

    # 保存 config 快照
    if args.model_config:
        src_config = args.model_config
    else:
        default_config = os.path.join("config", "model", f"{args.engine}.yaml")
        src_config = default_config if os.path.exists(default_config) else None

    if src_config and os.path.exists(src_config):
        shutil.copy2(src_config, os.path.join(exp_outputs_root, "_config.yaml"))

    # 保存元信息
    meta = {
        "experiment_id": experiment_id,
        "model": args.model,
        "model_name": model_name,
        "engine": args.engine,
        "mode": global_mode,
        "num_runs": num_runs,
        "timestamp": datetime.now().isoformat(),
        "args": {k: v for k, v in vars(args).items() if _is_json_serializable(v)},
    }
    meta_path = os.path.join(exp_outputs_root, "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def _is_json_serializable(v: Any) -> bool:
    """检查一个值是否可以 JSON 序列化。"""
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def _warn_temperature(args: argparse.Namespace, model_cfg: Dict[str, Any], num_runs: int) -> None:
    """当 num_runs > 1 但采样温度为 0 时打印警告。"""
    if num_runs <= 1:
        return
    if args.engine == "vllm":
        inf_cfg = model_cfg.get("inference", {})
        if float(inf_cfg.get("temperature", 0.0)) == 0.0:
            print(
                "[Warning] num_runs>1 but temperature=0.0 — "
                "all runs may produce identical results."
            )
    elif args.engine == "bagel":
        inf_cfg = model_cfg.get("inference", {})
        if not inf_cfg.get("do_sample", True) or float(inf_cfg.get("text_temperature", 0.3)) == 0.0:
            print(
                "[Warning] num_runs>1 but do_sample=False/temperature=0 — "
                "all runs may produce identical results."
            )
    elif args.engine == "joyai":
        inf_cfg = model_cfg.get("inference", {})
        if float(inf_cfg.get("temperature", 0.0)) == 0.0:
            print(
                "[Warning] num_runs>1 but temperature=0.0 — "
                "all runs may produce identical results."
            )


def _aggregate_summaries(
    all_run_summaries: List[Dict[str, Dict[str, Any]]],
    results_dir: str,
    model_name: str,
    global_mode: str,
) -> None:
    """多 run 聚合：对每个 benchmark 的每个 task 计算 mean/std/min/max。

    写到 results_dir/{benchmark}_{mode}.json（实验根目录，不在 run_* 子目录下）。
    """
    # 收集所有 benchmark 名称
    all_benchmarks: Dict[str, None] = {}
    for summaries in all_run_summaries:
        for bname in summaries:
            all_benchmarks[bname] = None

    num_runs = len(all_run_summaries)

    for benchmark in all_benchmarks:
        agg: Dict[str, Any] = {
            "benchmark": benchmark,
            "model": model_name,
            "num_runs": num_runs,
            "tasks": {},
        }

        # 收集所有 task 名称
        all_tasks: Dict[str, None] = {}
        for summaries in all_run_summaries:
            if benchmark in summaries:
                for tname in summaries[benchmark].get("tasks", {}):
                    all_tasks[tname] = None

        all_avg_scores: List[float] = []

        for task_name in all_tasks:
            scores: List[float] = []
            first_metrics = None
            primary_metric = None

            for summaries in all_run_summaries:
                bdata = summaries.get(benchmark, {})
                tdata = bdata.get("tasks", {}).get(task_name, {})
                score = tdata.get("score")
                if isinstance(score, (int, float)):
                    scores.append(float(score))
                if first_metrics is None and "metrics" in tdata:
                    first_metrics = tdata["metrics"]
                if primary_metric is None and "primary_metric" in tdata:
                    primary_metric = tdata["primary_metric"]

            if scores:
                arr = np.array(scores)
                task_agg = {
                    "score_mean": float(np.mean(arr)),
                    "score_std": float(np.std(arr)),
                    "score_min": float(np.min(arr)),
                    "score_max": float(np.max(arr)),
                    "scores": scores,
                }
                all_avg_scores.append(float(np.mean(arr)))
            else:
                task_agg = {
                    "score_mean": 0.0,
                    "score_std": 0.0,
                    "score_min": 0.0,
                    "score_max": 0.0,
                    "scores": [],
                }

            if first_metrics is not None:
                task_agg["metrics"] = first_metrics
            if primary_metric is not None:
                task_agg["primary_metric"] = primary_metric

            agg["tasks"][task_name] = task_agg

        # 计算 overall 聚合
        if all_avg_scores:
            # 每轮的 avg_score
            per_run_avgs: List[float] = []
            for summaries in all_run_summaries:
                bdata = summaries.get(benchmark, {})
                tasks_info = bdata.get("tasks", {})
                run_scores = []
                for info in tasks_info.values():
                    s = info.get("score")
                    if isinstance(s, (int, float)):
                        run_scores.append(float(s))
                if run_scores:
                    per_run_avgs.append(sum(run_scores) / len(run_scores))

            arr = np.array(per_run_avgs) if per_run_avgs else np.array([0.0])
            agg["overall"] = {
                "avg_score_mean": float(np.mean(arr)),
                "avg_score_std": float(np.std(arr)),
                "avg_scores": per_run_avgs,
            }

        # 写聚合 JSON
        out_path = os.path.join(results_dir, f"{benchmark}.json")
        if global_mode:
            base, ext = os.path.splitext(out_path)
            out_path = f"{base}_{global_mode}{ext}"

        ensure_dir(os.path.dirname(out_path))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2, ensure_ascii=False)
        print(f"[Aggregated] {benchmark} ({num_runs} runs) -> {out_path}")


def _run_single_pass(
    tasks: List[Dict[str, Any]],
    defaults: Dict[str, Any],
    args: argparse.Namespace,
    model_name: str,
    model_config: Dict[str, Any],
    global_mode: str,
    run_outputs: str,
    run_results: str,
) -> Dict[str, Dict[str, Any]]:
    """执行单轮 prepare → infer → eval，返回 {benchmark: summary_dict}。"""

    def _count_lines(path: str) -> int:
        if not os.path.exists(path):
            return 0
        count = 0
        with open(path, "rb") as f:
            for _ in f:
                count += 1
        return count

    summaries: Dict[str, Dict[str, Any]] = {}

    for task_cfg in tasks:
        task_name = task_cfg["name"]
        benchmark = task_cfg.get("benchmark")
        mode = task_cfg.get("mode", global_mode)
        image_root = task_cfg.get("image_root", defaults.get("image_root"))

        adapter = get_adapter(benchmark)

        # 1) 准备统一输入 JSONL
        input_jsonl = os.path.join(run_outputs, benchmark, f"{task_name}_inputs.jsonl")
        print(f"[Prepare] {benchmark}/{task_name} -> {input_jsonl}")
        adapter.prepare_inputs(task_cfg, output_jsonl=input_jsonl)

        # 2) 推理：写预测 JSONL（按 mode 区分，避免不同模式覆盖）
        suffix = f"_{mode}"
        if task_name.endswith(suffix):
            pred_task_name = task_name
        else:
            pred_task_name = f"{task_name}{suffix}"
        pred_jsonl = os.path.join(run_outputs, benchmark, f"{pred_task_name}.jsonl")

        # 处理断点续跑 / 跳过逻辑
        resume_from = 0
        if not args.force and os.path.exists(pred_jsonl):
            input_lines = _count_lines(input_jsonl)
            output_lines = _count_lines(pred_jsonl)
            if input_lines > 0 and output_lines >= input_lines:
                print(
                    f"[Skip] predictions already complete: "
                    f"{pred_jsonl} ({output_lines}/{input_lines})"
                )
            else:
                resume_from = max(0, min(output_lines, input_lines))
                print(
                    f"[Run] resume {benchmark}/{task_name} from "
                    f"{resume_from}/{input_lines} -> {pred_jsonl}"
                )
        else:
            if args.force and os.path.exists(pred_jsonl):
                print(f"[Run] overwrite existing predictions (force): {pred_jsonl}")
            else:
                print(f"[Run] {benchmark}/{task_name} -> {pred_jsonl}")

        need_run = args.force or not os.path.exists(pred_jsonl) or resume_from > 0
        if need_run:
            extra: Dict[str, Any] = {
                "question_field": task_cfg.get("question_field", "question"),
                "benchmark": benchmark,
            }
            coord_format = (
                task_cfg.get("coord_format")
                or task_cfg.get("coordinate_format")
            )
            if coord_format:
                extra["coord_format"] = coord_format
            if resume_from > 0:
                extra["resume_from"] = resume_from
            if args.engine == "bagel":
                extra["output_dir"] = os.path.join(
                    run_outputs,
                    benchmark,
                    f"{pred_task_name}_images",
                )
            run_inference(
                engine=args.engine,
                model_config=model_config,
                input_jsonl=input_jsonl,
                output_jsonl=pred_jsonl,
                image_root=image_root,
                mode=mode,
                extra_args=extra,
            )

        # 3) 评估并写入汇总结构
        summary = summaries.setdefault(
            benchmark,
            {
                "benchmark": benchmark,
                "model": model_name,
                "tasks": {},
            },
        )
        print(f"[Eval] {benchmark}/{task_name}")
        adapter.evaluate_outputs(task_cfg, predictions_jsonl=pred_jsonl, summary_dict=summary)

    return summaries


def _write_run_summaries(
    summaries: Dict[str, Dict[str, Any]],
    run_results: str,
    global_mode: str,
) -> None:
    """将单轮 summaries 写入 run_results 目录下的 JSON 文件。"""
    for benchmark, summary in summaries.items():
        tasks_info = summary.get("tasks", {})
        scores = []
        for info in tasks_info.values():
            score = info.get("score")
            if isinstance(score, (int, float)):
                scores.append(float(score))
        if scores:
            summary.setdefault("overall", {})
            summary["overall"]["avg_score"] = sum(scores) / len(scores)

        out_path = os.path.join(run_results, f"{benchmark}.json")
        if global_mode:
            base, ext = os.path.splitext(out_path)
            out_path = f"{base}_{global_mode}{ext}"

        ensure_dir(os.path.dirname(out_path))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[Summary] {benchmark} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="统一多 benchmark / 多引擎的评测入口脚本")
    # 模型与引擎
    ap.add_argument("--model", type=str, required=True, help="模型路径或标识")
    ap.add_argument(
        "--engine",
        type=str,
        default="bagel",
        choices=["vllm", "bagel", "joyai"],
        help="推理引擎类型（默认 bagel）",
    )
    ap.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="模型配置 YAML 路径（默认 config/model/{engine}.yaml）",
    )
    # 任务与配置
    ap.add_argument("--tasks", type=str, default="tasks.yaml", help="任务配置文件路径")
    ap.add_argument(
        "--benchmark-filter",
        type=str,
        default=None,
        help="仅运行指定 benchmark，逗号分隔，如 'spatial_consistency,mindcube'",
    )
    ap.add_argument(
        "--task-filter",
        type=str,
        default=None,
        help="仅运行名称包含给定子串的任务，逗号分隔",
    )
    ap.add_argument(
        "--data-root",
        type=str,
        default="",
        help="数据根目录，用于为 tasks.yaml 中的相对路径补前缀",
    )
    # 输出目录
    ap.add_argument(
        "--outputs-dir",
        type=str,
        default="data/outputs",
        help="统一细粒度输出目录根（默认 data/outputs）",
    )
    ap.add_argument(
        "--results-dir",
        type=str,
        default="data/results",
        help="统一汇总结果目录根（默认 data/results）",
    )
    # 推理模式
    ap.add_argument(
        "--mode",
        type=str,
        choices=["qa", "text_cot", "interleaved_cot"],
        help="推理模式，默认从 tasks.yaml 的 defaults.mode 读取",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="若指定，则无视已有输出文件，强制重新推理",
    )
    # ── 实验批次管理 ──
    ap.add_argument(
        "--experiment-tag",
        type=str,
        default=None,
        help="实验标识（默认自动生成时间戳 YYYYMMDD_HHMMSS）",
    )
    ap.add_argument(
        "--num-runs",
        type=int,
        default=1,
        help="重复运行次数（>1 时每轮独立输出，最终聚合 mean/std）",
    )
    args = ap.parse_args()

    # 加载模型配置 YAML
    model_cfg = load_model_config(args.engine, args.model_config)

    defaults, tasks = _load_tasks(args.tasks)
    _apply_data_root(tasks, args.data_root)

    benchmark_filter = _parse_csv_arg(args.benchmark_filter)
    task_filter = _parse_csv_arg(args.task_filter)
    tasks = _filter_tasks(tasks, benchmark_filter, task_filter)
    if not tasks:
        raise SystemExit("No tasks to run after applying filters.")

    global_mode = args.mode or defaults.get("mode", "qa")
    model_name = args.model.strip("/").split("/")[-1]
    model_config = _build_model_config(args, model_cfg)

    # ── 实验批次 ──
    experiment_id = args.experiment_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    num_runs = args.num_runs

    exp_outputs_root = os.path.join(args.outputs_dir, model_name, experiment_id)
    exp_results_root = os.path.join(args.results_dir, model_name, experiment_id)

    # 保存配置快照与元信息
    _save_experiment_meta(
        exp_outputs_root, experiment_id, args, model_name, global_mode, num_runs, model_cfg,
    )

    # 温度警告
    _warn_temperature(args, model_cfg, num_runs)

    print(f"\n{'='*60}")
    print(f"  Experiment: {experiment_id}")
    print(f"  Model:      {model_name}")
    print(f"  Engine:     {args.engine}")
    print(f"  Mode:       {global_mode}")
    print(f"  Num runs:   {num_runs}")
    print(f"  Outputs:    {exp_outputs_root}")
    print(f"  Results:    {exp_results_root}")
    print(f"{'='*60}")

    # ── 多轮运行循环 ──
    all_run_summaries: List[Dict[str, Dict[str, Any]]] = []

    for run_idx in range(num_runs):
        if num_runs > 1:
            print(f"\n{'='*60}")
            print(f"  Run {run_idx + 1} / {num_runs}")
            print(f"{'='*60}")
            run_outputs = os.path.join(exp_outputs_root, f"run_{run_idx}")
            run_results = os.path.join(exp_results_root, f"run_{run_idx}")
        else:
            run_outputs = exp_outputs_root
            run_results = exp_results_root

        summaries = _run_single_pass(
            tasks=tasks,
            defaults=defaults,
            args=args,
            model_name=model_name,
            model_config=model_config,
            global_mode=global_mode,
            run_outputs=run_outputs,
            run_results=run_results,
        )

        _write_run_summaries(summaries, run_results, global_mode)
        all_run_summaries.append(summaries)

    # ── 多 run 聚合 ──
    if num_runs > 1:
        _aggregate_summaries(all_run_summaries, exp_results_root, model_name, global_mode)

    print(f"\n{'='*60}")
    print(f"  Experiment {experiment_id} complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
