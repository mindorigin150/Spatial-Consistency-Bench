"""若官方评估暂未接入时的简化 accuracy 计算工具。

适用于 MindCube / MMSI-Bench / CrossPoint 等场景：
- 读取 predictions_jsonl；
- 使用 task_cfg 中的 gt_field（默认 gt_answer）作为真值；
- 优先使用 predicted_answer，其次回退到 answer+extract_answer；
- 统计字符串 equality accuracy。
"""

from typing import Any, Dict

from utils import extract_answer, load_jsonl


def evaluate_simple_accuracy(task_cfg: Dict[str, Any], predictions_jsonl: str) -> Dict[str, Any]:
    gt_field = task_cfg.get("gt_field", "gt_answer")
    pred_field = task_cfg.get("pred_field", "predicted_answer")

    total = 0
    correct = 0

    for item in load_jsonl(predictions_jsonl):
        if gt_field not in item:
            continue
        gt = str(item.get(gt_field, "")).strip()
        if not gt:
            continue

        if pred_field in item:
            pred_raw = item.get(pred_field, "")
        else:
            pred_raw = item.get("answer", "")
        pred = extract_answer(pred_raw)

        total += 1
        if str(pred).strip() == gt:
            correct += 1

    accuracy = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
    }

