# benchmark/evaluate.py
import json
from utils import extract_answer, parse_options_from_question, guess_letter_from_pred

def evaluate_choice(results_jsonl_path, gt_field="gt_answer", question_field="question"):
    total = 0
    correct = 0
    errors = []
    with open(results_jsonl_path, "r") as f:
        for line in f:
            item = json.loads(line)
            total += 1
            # 优先使用 predicted_answer，兼容部分引擎的输出约定
            pred_raw = item.get("predicted_answer")
            if pred_raw is None:
                pred_raw = item.get("answer", "")
            pred_extracted = extract_answer(pred_raw)
            gt_letter = str(item.get(gt_field, "")).strip().upper()
            q = item.get(question_field, "")
            options_map = parse_options_from_question(q)
            pred_letter = guess_letter_from_pred(pred_extracted, options_map)
            ok = (pred_letter == gt_letter)
            correct += int(ok)
            if not ok and len(errors) < 50:
                errors.append({
                    "id": item.get("id") or item.get("question_id") or item.get("sequence"),
                    "gt": gt_letter,
                    "pred": pred_extracted,
                    "pred_mapped": pred_letter,
                    "opts": options_map
                })
    acc = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "errors_preview": errors
    }

def evaluate_choice_multi(results_jsonl_paths, gt_field="gt_answer", question_field="question"):
    total = 0
    correct = 0
    errors = []
    for p in results_jsonl_paths:
        m = evaluate_choice(p, gt_field=gt_field, question_field=question_field)
        total += m.get("total", 0)
        correct += m.get("correct", 0)
        # 合并一小部分错误样例
        if len(errors) < 50:
            remain = 50 - len(errors)
            errors.extend(m.get("errors_preview", [])[:remain])
    acc = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "errors_preview": errors
    }
