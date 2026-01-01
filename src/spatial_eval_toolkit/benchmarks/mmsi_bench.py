"""MMSI-Bench benchmark 适配器。

第一版与 MindCube 类似，采用统一 JSONL + 简化 accuracy 评估，
具体字段与路径均由 tasks.yaml 中的配置决定。
"""

from typing import Any, Dict, Iterable, List

from ..utils import (
    collect_images_from_item,
    ensure_dir,
    load_jsonl,
    save_jsonl,
)

from . import BenchmarkAdapter, register_adapter


def _iter_input_paths(task_cfg: Dict[str, Any]) -> List[str]:
    if "input_paths" in task_cfg:
        return list(task_cfg["input_paths"])
    if "input_path" in task_cfg:
        return [task_cfg["input_path"]]
    raise ValueError("MMSI-Bench task_cfg 缺少 'input_path' 或 'input_paths' 字段")


def _build_unified_records(task_cfg: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    input_files = _iter_input_paths(task_cfg)
    task_name = task_cfg.get("name", "mmsi_task")
    question_field = task_cfg.get("question_field", "question")
    gt_field = task_cfg.get("gt_field", "gt_answer")

    counter = 0
    for path in input_files:
        for item in load_jsonl(path):
            counter += 1
            record = dict(item)
            if not record.get("id"):
                record["id"] = (
                    record.get("question_id")
                    or record.get("sample_id")
                    or record.get("uid")
                    or f"{task_name}_{counter}"
                )
            if "question" not in record:
                record["question"] = record.get(question_field, "")
            if gt_field and "gt_answer" not in record and gt_field in record:
                record["gt_answer"] = record.get(gt_field)
            if "images" not in record:
                imgs = collect_images_from_item(record)
                if imgs:
                    record["images"] = imgs
            yield record


def prepare_inputs(task_cfg: Dict[str, Any], output_jsonl: str) -> None:
    from os import path as _path

    out_dir = _path.dirname(output_jsonl)
    if out_dir:
        ensure_dir(out_dir)
    save_jsonl(output_jsonl, _build_unified_records(task_cfg))


def evaluate_outputs(
    task_cfg: Dict[str, Any],
    predictions_jsonl: str,
    summary_dict: Dict[str, Any],
) -> None:
    """MMSI-Bench 简化版本评估，同样使用字符串 equality accuracy。"""
    from .utils_simple_accuracy import evaluate_simple_accuracy

    metrics = evaluate_simple_accuracy(task_cfg, predictions_jsonl)
    task_name = task_cfg.get("name", "mmsi_task")

    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "accuracy",
        "score": float(metrics.get("accuracy", 0.0)),
    }


register_adapter(
    "mmsi_bench",
    BenchmarkAdapter(
        name="mmsi_bench",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
