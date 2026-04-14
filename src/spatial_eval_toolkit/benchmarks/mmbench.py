"""MMBench v1.0 En 适配器（对齐 VLMEvalKit CircularEval）。

输入：由 scripts/download_mmbench.py 产出的一行一推理任务 JSONL。VLMEvalKit
格式的 TSV 本身已经预先展开了 CircularEval（每题 N 个 rotation），我们直接
消费这些记录，不再自行做选项循环移位。

流程：
    prepare_inputs:
        把每条记录的 options 拼进 question 文本，补齐 id/images/gt_answer，
        直接写入统一 JSONL。1 条 输入 → 1 条 推理任务。
    evaluate_outputs:
        对每条预测 rule-based 抽取字母；按 `circular_group` 分组，组内所有
        rotation 都对才算 CircularEval 命中。主指标 circular_accuracy，
        同时报告 vanilla_accuracy 和按 l2_category 的分层统计。
"""

import os
from typing import Any, Dict, Iterable, List

from ..utils import (
    discover_input_files,
    ensure_dir,
    extract_answer,
    guess_letter_from_pred,
    load_jsonl,
    parse_options_from_question,
    save_jsonl,
)

from . import BenchmarkAdapter, register_adapter


def _iter_input_paths(task_cfg: Dict[str, Any]) -> List[str]:
    if "input_paths" in task_cfg:
        return list(task_cfg["input_paths"])
    if "input_path" in task_cfg:
        return [task_cfg["input_path"]]
    return discover_input_files(task_cfg)


def _to_unified(raw: Dict[str, Any]) -> Dict[str, Any]:
    options: Dict[str, str] = raw.get("options") or {}
    letters = [L for L in ("A", "B", "C", "D") if L in options]
    options_text = "\n".join(f"{L}. {options[L]}" for L in letters)
    question = raw.get("question_raw", "").rstrip()
    if options_text:
        question = f"{question}\n{options_text}" if question else options_text

    return {
        "id": f"mmbench_{raw['mmbench_index']}",
        "mmbench_index": int(raw["mmbench_index"]),
        "circular_group": int(raw.get("circular_group", raw["mmbench_index"])),
        "n_options": len(letters),
        "question": question,
        "images": [raw["image"]],
        "gt_answer": str(raw.get("answer", "")).strip().upper(),
        "category": raw.get("category", ""),
        "l2_category": raw.get("l2_category", ""),
        "source": raw.get("source", ""),
    }


def _iter_unified_records(paths: List[str]) -> Iterable[Dict[str, Any]]:
    for path in paths:
        for raw in load_jsonl(path):
            yield _to_unified(raw)


def prepare_inputs(task_cfg: Dict[str, Any], output_jsonl: str) -> None:
    out_dir = os.path.dirname(output_jsonl)
    if out_dir:
        ensure_dir(out_dir)
    save_jsonl(output_jsonl, _iter_unified_records(_iter_input_paths(task_cfg)))


def _extract_pred_letter(record: Dict[str, Any]) -> str:
    pred_raw = record.get("predicted_answer") or record.get("answer") or ""
    pred_text = extract_answer(pred_raw)
    options_map = parse_options_from_question(record.get("question", ""))
    return guess_letter_from_pred(pred_text, options_map)


def evaluate_outputs(
    task_cfg: Dict[str, Any],
    predictions_jsonl: str,
    summary_dict: Dict[str, Any],
) -> None:
    predictions = list(load_jsonl(predictions_jsonl))
    if not predictions:
        raise ValueError(f"预测文件为空: {predictions_jsonl}")

    groups: Dict[int, Dict[str, Any]] = {}
    vanilla_total = 0
    vanilla_correct = 0

    for rec in predictions:
        group_id = rec.get("circular_group")
        if group_id is None:
            # 兼容：若缺失字段，回退为 mmbench_index % 1_000_000
            if rec.get("mmbench_index") is None:
                continue
            group_id = int(rec["mmbench_index"]) % 1_000_000

        gt = str(rec.get("gt_answer", "")).strip().upper()
        pred_letter = _extract_pred_letter(rec)
        is_correct = bool(pred_letter) and pred_letter == gt

        vanilla_total += 1
        if is_correct:
            vanilla_correct += 1

        g = groups.setdefault(
            int(group_id),
            {
                "rots_total": 0,
                "rots_correct": 0,
                "l2_category": rec.get("l2_category", "") or "unknown",
                "category": rec.get("category", "") or "unknown",
            },
        )
        g["rots_total"] += 1
        if is_correct:
            g["rots_correct"] += 1

    total_questions = len(groups)
    circular_correct = sum(
        1 for g in groups.values() if g["rots_total"] > 0 and g["rots_correct"] == g["rots_total"]
    )
    circular_accuracy = circular_correct / total_questions if total_questions else 0.0
    vanilla_accuracy = vanilla_correct / vanilla_total if vanilla_total else 0.0

    cat_stats: Dict[str, Dict[str, int]] = {}
    for g in groups.values():
        key = g["l2_category"] or "unknown"
        s = cat_stats.setdefault(
            key,
            {"total": 0, "circular_correct": 0, "rots_total": 0, "rots_correct": 0},
        )
        s["total"] += 1
        if g["rots_total"] > 0 and g["rots_correct"] == g["rots_total"]:
            s["circular_correct"] += 1
        s["rots_total"] += g["rots_total"]
        s["rots_correct"] += g["rots_correct"]

    categories = {
        key: {
            "circular_accuracy": (s["circular_correct"] / s["total"]) if s["total"] else 0.0,
            "vanilla_accuracy": (s["rots_correct"] / s["rots_total"]) if s["rots_total"] else 0.0,
            "total": s["total"],
        }
        for key, s in cat_stats.items()
    }

    metrics: Dict[str, Any] = {
        "circular_accuracy": circular_accuracy,
        "vanilla_accuracy": vanilla_accuracy,
        "total_questions": total_questions,
        "total_rotations": vanilla_total,
        "circular_correct": circular_correct,
        "vanilla_correct": vanilla_correct,
        "categories": categories,
    }

    task_name = task_cfg.get("name", "mmbench_task")
    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "circular_accuracy",
        "score": float(circular_accuracy),
    }


register_adapter(
    "mmbench",
    BenchmarkAdapter(
        name="mmbench",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
