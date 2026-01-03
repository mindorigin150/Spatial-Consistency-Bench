"""若官方评估暂未接入时的简化 accuracy 计算工具。

适用于 MindCube / MMSI-Bench / CrossPoint 等场景：
- 读取 predictions_jsonl；
- 使用 task_cfg 中的 gt_field（默认 gt_answer）作为真值；
- 根据 eval_type:
  - eval_type == \"choice\": 使用统一的多选题评估（字母提取 + 选项解析）；
  - 其他情况：使用字符串 equality accuracy。
"""

from typing import Any, Dict

from ..evaluation import evaluate_choice_multi
from ..utils import extract_answer, load_jsonl


def evaluate_simple_accuracy(task_cfg: Dict[str, Any], predictions_jsonl: str) -> Dict[str, Any]:
    gt_field = task_cfg.get("gt_field", "gt_answer")
    pred_field = task_cfg.get("pred_field", "predicted_answer")
    eval_type = task_cfg.get("eval_type", "").lower()

    # 多选题：复用 evaluate_choice_multi 的逻辑，避免 "B: Back" 这类答案被误判为错误
    if eval_type == "choice":
        question_field = task_cfg.get("question_field", "question")
        return evaluate_choice_multi(
            [predictions_jsonl],
            gt_field=gt_field,
            question_field=question_field,
        )

    # 默认：字符串相等比较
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
