"""Spatial-Consistency-Bench 适配器。

职责：
- 将当前仓库使用的 JSONL 输入转换为统一内部格式（主要是补齐 id / images 字段）。
- 在模型预测 JSONL 上调用现有 evaluate.py 的逻辑，计算准确率等指标。
"""

import os
from typing import Any, Dict

from ..evaluation import evaluate_choice_multi
from ..utils import (
    collect_images_from_item,
    discover_input_files,
    ensure_dir,
    load_jsonl,
    save_jsonl,
)

from . import BenchmarkAdapter, register_adapter


def prepare_inputs(task_cfg: Dict[str, Any], output_jsonl: str) -> None:
    """根据 task 配置构造统一 JSONL 输入文件。

    目前 Spatial-Consistency 的原始输入已经接近目标格式，这里主要做：
    - 统一补齐 `id` 字段；
    - 若不存在 `images` 字段，则从 `image_k` 键中收集为列表。
    """
    task_name = task_cfg.get("name", "spatial_task")
    input_files = discover_input_files(task_cfg)

    out_dir = os.path.dirname(output_jsonl)
    if out_dir:
        ensure_dir(out_dir)

    def iter_records():
        counter = 0
        for path in input_files:
            for item in load_jsonl(path):
                counter += 1
                record = dict(item)
                if not record.get("id"):
                    record["id"] = (
                        record.get("question_id")
                        or record.get("sequence")
                        or f"{task_name}_{counter}"
                    )
                if "images" not in record:
                    imgs = collect_images_from_item(record)
                    if imgs:
                        record["images"] = imgs
                yield record

    save_jsonl(output_jsonl, iter_records())


def evaluate_outputs(
    task_cfg: Dict[str, Any],
    predictions_jsonl: str,
    summary_dict: Dict[str, Any],
) -> None:
    """在预测 JSONL 上计算该任务的指标，并写入 summary_dict。

    这里复用 evaluate.py 中的 choice 评估逻辑，默认按 accuracy 聚合。
    """
    gt_field = task_cfg.get("gt_field", "gt_answer")
    question_field = task_cfg.get("question_field", "question")
    task_name = task_cfg.get("name", os.path.splitext(os.path.basename(predictions_jsonl))[0])

    metrics = evaluate_choice_multi(
        [predictions_jsonl],
        gt_field=gt_field,
        question_field=question_field,
    )

    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "accuracy",
        "score": float(metrics.get("accuracy", 0.0)),
    }


register_adapter(
    "spatial_consistency",
    BenchmarkAdapter(
        name="spatial_consistency",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
