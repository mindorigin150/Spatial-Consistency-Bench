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
    """MMSI-Bench 评估，对接原仓库的官方 metric。

    流程与 MMSI-Bench 提供的评估脚本保持一致：
    1) 使用 MMSI-Bench/vlmeval/dataset/mmsi_bench.py 中的评估逻辑
    2) 提取答案并计算准确率
    3) 支持按类别（category）分类统计准确率
    """
    import sys
    import os
    import re

    # 延迟导入，避免在未使用 MMSI-Bench 时强依赖其环境
    mmsi_root = os.path.join(os.path.dirname(__file__), "../../../MMSI-Bench")
    if not os.path.exists(mmsi_root):
        raise ValueError(
            f"MMSI-Bench 源码目录不存在: {mmsi_root}\n"
            "请确保 MMSI-Bench 仓库位于项目根目录下"
        )

    # 读取预测结果
    predictions = list(load_jsonl(predictions_jsonl))

    if not predictions:
        raise ValueError(f"预测文件为空: {predictions_jsonl}")

    # 使用 MMSI-Bench 的答案提取逻辑
    def extract_answer(pred: str) -> str:
        """从预测文本中提取选项（复制自 MMSI-Bench 原始逻辑）"""
        if pred is None:
            return None

        try:
            pred = str(pred)
        except Exception:
            return None

        # 提取反引号之间的内容
        pattern_1 = r'``([^`]*)``'
        match = re.search(pattern_1, pred)
        if match:
            pred = match.group(1)

        pattern_2 = r'`([^`]*)`'
        match = re.search(pattern_2, pred)
        if match:
            pred = match.group(1)

        # 提取孤立的大写字母 A-D
        pattern_3 = r'\b[A-D]\b(?!\s[a-zA-Z])'
        match = re.search(pattern_3, pred)
        if match:
            pred = match.group()
        else:
            return None

        return pred

    # 计算准确率
    correct = 0
    total = 0
    category_stats = {}  # 按类别统计

    for item in predictions:
        gt = item.get("gt_answer")
        if not gt:
            continue

        pred_raw = item.get("answer", "")
        extracted_pred = extract_answer(pred_raw)

        # 获取类别信息（如果有）
        category = item.get("category", "default")
        if category not in category_stats:
            category_stats[category] = {"total": 0, "correct": 0}

        category_stats[category]["total"] += 1
        total += 1

        # 比较答案（复制自 MMSI-Bench 原始逻辑）
        if extracted_pred is not None:
            answer = str(gt).lower().replace("\n", " ").strip()
            predict = extracted_pred.lower().replace("\n", " ").strip()
            try:
                is_correct = False
                if answer == predict[0]:
                    is_correct = True
                elif predict[0] == "(" and answer == predict[1]:
                    is_correct = True
                elif predict[0:7] == "option " and answer == predict[7]:
                    is_correct = True
                elif predict[0:14] == "the answer is " and answer == predict[14]:
                    is_correct = True

                if is_correct:
                    correct += 1
                    category_stats[category]["correct"] += 1
            except Exception:
                pass

    # 计算总体准确率
    overall_accuracy = correct / total if total > 0 else 0.0

    # 计算各类别准确率
    category_accuracy = {}
    for cat, stats in category_stats.items():
        cat_total = stats["total"]
        cat_correct = stats["correct"]
        category_accuracy[cat] = cat_correct / cat_total if cat_total > 0 else 0.0

    # 构造统一的 metrics 格式
    metrics: Dict[str, Any] = {
        "overall_accuracy": overall_accuracy,
        "total": total,
        "correct": correct,
        "categories": category_accuracy,
    }

    task_name = task_cfg.get("name", "mmsi_task")
    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "overall_accuracy",
        "score": float(overall_accuracy),
    }


register_adapter(
    "mmsi_bench",
    BenchmarkAdapter(
        name="mmsi_bench",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
