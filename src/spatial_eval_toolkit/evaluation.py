"""统一的答案解析与选择题评估工具。"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional

from .utils import (
    extract_answer,
    guess_letter_from_pred,
    load_jsonl,
    parse_options_from_question,
)


def _iter_items(paths: Iterable[str]) -> Iterable[Dict]:
    for p in paths:
        for item in load_jsonl(p):
            yield item


def evaluate_choice(
    results_jsonl_path: str,
    gt_field: str = "gt_answer",
    question_field: str = "question",
) -> Dict[str, object]:
    """单文件多选题评估。

    - 自动使用 predicted_answer 或 answer 作为模型输出；
    - 通过 extract_answer / guess_letter_from_pred 进行鲁棒解析；
    - 返回总数、正确数、accuracy 以及最多 50 条错误预览。
    """
    total = 0
    correct = 0
    errors: List[Dict[str, object]] = []

    with open(results_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            total += 1

            # 优先使用 predicted_answer，兼容部分引擎的输出约定
            pred_raw: Optional[str] = item.get("predicted_answer")
            if pred_raw is None:
                pred_raw = item.get("answer", "")
            pred_extracted = extract_answer(pred_raw)

            gt_letter = str(item.get(gt_field, "")).strip().upper()
            q = item.get(question_field, "")
            options_map = parse_options_from_question(q)
            pred_letter = guess_letter_from_pred(pred_extracted, options_map)

            if not options_map and not pred_letter:
                # 非标准选择题（如整数、yes/no），直接比较
                ok = pred_extracted.strip().upper() == gt_letter
                pred_mapped_display = pred_extracted.strip().upper()
            else:
                ok = pred_letter == gt_letter
                pred_mapped_display = pred_letter
            correct += int(ok)

            if not ok and len(errors) < 50:
                errors.append(
                    {
                        "id": item.get("id")
                        or item.get("question_id")
                        or item.get("sequence"),
                        "gt": gt_letter,
                        "pred": pred_extracted,
                        "pred_mapped": pred_mapped_display,
                        "opts": options_map,
                    }
                )

    acc = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "errors_preview": errors,
    }


def evaluate_choice_multi(
    results_jsonl_paths: List[str],
    gt_field: str = "gt_answer",
    question_field: str = "question",
) -> Dict[str, object]:
    """跨多个结果文件汇总多选题评估指标。"""
    total = 0
    correct = 0
    errors: List[Dict[str, object]] = []

    for p in results_jsonl_paths:
        metrics = evaluate_choice(p, gt_field=gt_field, question_field=question_field)
        total += int(metrics.get("total", 0))
        correct += int(metrics.get("correct", 0))
        if len(errors) < 50:
            remain = 50 - len(errors)
            errors.extend(metrics.get("errors_preview", [])[:remain])

    acc = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "errors_preview": errors,
    }


__all__ = ["evaluate_choice", "evaluate_choice_multi"]

