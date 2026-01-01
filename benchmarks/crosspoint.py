"""CrossPoint benchmark 适配器。

第一版提供统一 JSONL 转换与基于字符串的简化 accuracy，
后续可根据 CrossPoint 原仓库提供的 metric 进一步细化。
"""

import os
from typing import Any, Dict, Iterable, List

from utils import (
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
    raise ValueError("CrossPoint task_cfg 缺少 'input_path' 或 'input_paths' 字段")


def _build_unified_records(task_cfg: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    input_files = _iter_input_paths(task_cfg)
    task_name = task_cfg.get("name", "crosspoint_task")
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
    """
    CrossPoint 评估：对接原仓库的官方 metric。

    实现细节与 src/spatial_eval_toolkit/benchmarks/crosspoint.py 保持一致，
    便于在未安装包而直接从根目录运行时复用。
    """
    # 延迟导入官方脚本
    from CrossPoint.eval.extract_answers import AnswerExtractor
    from CrossPoint.eval.calc_score import (
        calculate_hierarchical_stats,
        evaluate_coordinate_task,
        evaluate_letter_task,
    )

    image_root = task_cfg.get("image_root")
    if not image_root:
        raise ValueError("CrossPoint task_cfg 必须提供 'image_root'（原始图片根目录）")

    coord_format = (
        task_cfg.get("coord_format")
        or task_cfg.get("coordinate_format")
        or "absolute"
    )

    pred_dir = os.path.dirname(predictions_jsonl)
    pred_base = os.path.splitext(os.path.basename(predictions_jsonl))[0]
    eval_path = os.path.join(pred_dir, f"eval_{pred_base}.jsonl")

    def _iter_eval_records() -> Iterable[Dict[str, Any]]:
        idx_counter = 0
        for item in load_jsonl(predictions_jsonl):
            if "gt_answer" not in item:
                continue
            rec = dict(item)
            ans = item.get("answer", "")
            rec["assistant"] = "" if ans is None else str(ans)
            gt = item["gt_answer"]
            rec["answer"] = "" if gt is None else str(gt)
            if "idx" not in rec:
                rec["idx"] = idx_counter
            idx_counter += 1
            yield rec

    ensure_dir(pred_dir)
    save_jsonl(eval_path, _iter_eval_records())

    extractor = AnswerExtractor(
        single_file_path=eval_path,
        coord_format=coord_format,
        image_base=image_root,
    )
    extractor.run()

    if not extractor.results:
        metrics: Dict[str, Any] = {
            "overall_accuracy": 0.0,
            "total": 0,
            "correct": 0,
            "stats": {},
        }
    else:
        _model_name, model_results = next(iter(extractor.results.items()))
        processed_results = []
        for item in model_results:
            task_type = item.get("type", "")
            if task_type in ["Fine-grained Grounding", "Correspondence-Pointing", "Level 1", "Level 4"]:
                res = evaluate_coordinate_task(item)
            else:
                res = evaluate_letter_task(item)
            processed_results.append(res)

        stats = calculate_hierarchical_stats(processed_results)
        overall = stats.get("Overall", {})
        total = overall.get("total", 0)
        correct = overall.get("correct", 0)
        overall_acc = float(correct) / float(total) if total else 0.0

        metrics = {
            "overall_accuracy": overall_acc,
            "total": total,
            "correct": correct,
            "stats": stats,
        }

    task_name = task_cfg.get("name", "crosspoint_task")
    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "overall_accuracy",
        "score": float(metrics.get("overall_accuracy", 0.0)),
    }


register_adapter(
    "crosspoint",
    BenchmarkAdapter(
        name="crosspoint",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
