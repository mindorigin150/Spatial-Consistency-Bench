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
from typing import Any, Dict, List, Tuple

try:  # 可选依赖：仅在使用 vLLM 引擎时才需要
    from vllm import LLM  # type: ignore[import]
except Exception:  # noqa: BLE001
    LLM = None  # type: ignore[assignment]

from .benchmarks import get_adapter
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


def _build_model_config(args: argparse.Namespace) -> Dict[str, Any]:
    model_name = args.model
    if args.engine == "vllm":
        if LLM is None:
            raise ImportError(
                "未安装 vllm，无法使用 --engine vllm。"
                " 请先安装 vllm（例如 `pip install vllm`），"
                "或者改用 `--engine bagel`。"
            )
        llm = LLM(
            model=model_name,
            trust_remote_code=True,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=65536,
            dtype="bfloat16",
            gpu_memory_utilization=0.9,
            mm_processor_cache_gb=0,
            enforce_eager=True,
        )
        return {
            "llm": llm,
            "model": model_name,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
    if args.engine == "bagel":
        cfg: Dict[str, Any] = {
            "model_path": model_name,
        }
        # Bagel 专用参数（如数据并行 worker 数）
        if getattr(args, "bagel_num_workers", None) is not None:
            cfg["num_workers"] = args.bagel_num_workers
        return cfg
    raise ValueError(f"Unknown engine: {args.engine!r}")


def main() -> None:
    def _count_lines(path: str) -> int:
        if not os.path.exists(path):
            return 0
        count = 0
        with open(path, "rb") as f:
            for _ in f:
                count += 1
        return count

    ap = argparse.ArgumentParser(description="统一多 benchmark / 多引擎的评测入口脚本")
    # 模型与引擎
    ap.add_argument("--model", type=str, required=True, help="模型路径或标识")
    ap.add_argument(
        "--engine",
        type=str,
        default="bagel",
        choices=["vllm", "bagel"],
        help="推理引擎类型（默认 bagel）",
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
    # 推理与模式（兼容旧参数）
    ap.add_argument(
        "--mode",
        type=str,
        choices=["qa", "text_cot", "interleaved_cot"],
        help="推理模式，默认从 tasks.yaml 的 defaults.mode 读取",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    # Bagel 相关参数
    ap.add_argument(
        "--bagel-num-workers",
        type=int,
        default=1,
        help="Bagel 数据并行 worker 数（默认为 1，表示不分片）",
    )
    ap.add_argument(
        "--bagel-save-cot-artifacts",
        action="store_true",
        help="对于启用 CoT 的 Bagel 推理，是否保存中间推理图像和元数据（默认不保存）。",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="若指定，则无视已有输出文件，强制重新推理",
    )
    args = ap.parse_args()

    defaults, tasks = _load_tasks(args.tasks)
    _apply_data_root(tasks, args.data_root)

    benchmark_filter = _parse_csv_arg(args.benchmark_filter)
    task_filter = _parse_csv_arg(args.task_filter)
    tasks = _filter_tasks(tasks, benchmark_filter, task_filter)
    if not tasks:
        raise SystemExit("No tasks to run after applying filters.")

    global_mode = args.mode or defaults.get("mode", "qa")
    model_name = args.model.strip("/").split("/")[-1]
    model_config = _build_model_config(args)

    summaries: Dict[str, Dict[str, Any]] = {}

    for task_cfg in tasks:
        task_name = task_cfg["name"]
        benchmark = task_cfg.get("benchmark")
        mode = task_cfg.get("mode", global_mode)
        image_root = task_cfg.get("image_root", defaults.get("image_root"))

        adapter = get_adapter(benchmark)

        # 1) 准备统一输入 JSONL
        input_jsonl = build_task_output_path(
            outputs_root=args.outputs_dir,
            model_name=model_name,
            benchmark=benchmark,
            task_name=f"{task_name}_inputs",
        )
        print(f"[Prepare] {benchmark}/{task_name} -> {input_jsonl}")
        adapter.prepare_inputs(task_cfg, output_jsonl=input_jsonl)

        # 2) 推理：写预测 JSONL（按 mode 区分，避免不同模式覆盖）
        # 若 task_name 已经带上了模式后缀（如 *_text_cot），则不再重复追加
        suffix = f"_{mode}"
        if task_name.endswith(suffix):
            pred_task_name = task_name
        else:
            pred_task_name = f"{task_name}{suffix}"
        pred_jsonl = build_task_output_path(
            outputs_root=args.outputs_dir,
            model_name=model_name,
            benchmark=benchmark,
            task_name=pred_task_name,
        )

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
                # 基本字段：问题所在的键
                "question_field": task_cfg.get("question_field", "question"),
                # 传递 benchmark 名称，便于在引擎内做特定处理（如 CrossPoint 拼接 prompt）
                "benchmark": benchmark,
            }
            # CrossPoint 等坐标任务：传递坐标格式给引擎，用于拼接更精确的输出指令
            coord_format = (
                task_cfg.get("coord_format")
                or task_cfg.get("coordinate_format")
            )
            if coord_format:
                extra["coord_format"] = coord_format
            # 若存在部分已完成的预测，则在引擎中从指定行继续
            if resume_from > 0:
                extra["resume_from"] = resume_from
            if args.engine == "bagel":
                # 将 Bagel 数据并行配置从 CLI 传入引擎
                extra["num_workers"] = args.bagel_num_workers
                # 统一 Bagel 生成图片/元数据的输出目录到 outputs-dir 体系下
                # 路径示例：data/outputs/<model_name>/<benchmark>/<task_name>_<mode>_images/
                extra["output_dir"] = os.path.join(
                    args.outputs_dir,
                    model_name,
                    benchmark,
                    f"{pred_task_name}_images",
                )
                if args.bagel_save_cot_artifacts:
                    extra["save_cot_artifacts"] = True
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

    # 4) 每个 benchmark 单独写 summary JSON（按 mode 区分文件，避免覆盖）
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

        out_path = build_benchmark_results_path(
            results_root=args.results_dir,
            model_name=model_name,
            benchmark=benchmark,
        )
        # 在文件名中加入 mode 后缀，例如 spatial_consistency_qa.json
        if global_mode:
            base, ext = os.path.splitext(out_path)
            out_path = f"{base}_{global_mode}{ext}"

        ensure_dir(os.path.dirname(out_path))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[Summary] {benchmark} -> {out_path}")


if __name__ == "__main__":
    main()
