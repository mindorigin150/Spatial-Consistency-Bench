"""MindCube benchmark 适配器。

第一版实现目标：
- 假设输入为 JSONL，字段名由 tasks.yaml 中的 task_cfg 指定；
- 将原始样本转换为统一内部 JSONL（id / question / images / gt_answer 等）；
- 使用简单的准确率（pred == gt）作为基础指标，后续可再对接官方评估脚本。
"""

from typing import Any, Dict, Iterable, List

from ..utils import (
    collect_images_from_item,
    ensure_dir,
    load_jsonl,
    save_jsonl,
)

from . import BenchmarkAdapter, register_adapter
from .spatial_consistency import evaluate_outputs as _generic_eval  # 复用结构约定


def _iter_input_paths(task_cfg: Dict[str, Any]) -> List[str]:
    """从 task_cfg 中解析原始输入文件列表。

    MindCube 的具体路径/命名交由 tasks.yaml 配置，本适配器只关心字段：
    - input_paths: List[str]
    - input_path: str
    """
    if "input_paths" in task_cfg:
        return list(task_cfg["input_paths"])
    if "input_path" in task_cfg:
        return [task_cfg["input_path"]]
    # 若未配置，留给后续主流程或用户报错
    raise ValueError("MindCube task_cfg 缺少 'input_path' 或 'input_paths' 字段")


def _build_unified_records(task_cfg: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    input_files = _iter_input_paths(task_cfg)
    task_name = task_cfg.get("name", "mindcube_task")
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
    """将 MindCube 原生 JSONL 转成统一 JSONL 格式。"""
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
    """对 MindCube 预测结果做简化版评估。

    - 优先使用 predictions_jsonl 中的 `predicted_answer` 字段；
    - 若不存在，则回退到 `answer` 字段并通过 extract_answer 解析；
    - 与 task_cfg 指定的 gt_field 进行字符串相等比较，计算 accuracy。
    """
    from .utils_simple_accuracy import evaluate_simple_accuracy

    metrics = evaluate_simple_accuracy(task_cfg, predictions_jsonl)
    task_name = task_cfg.get("name", "mindcube_task")

    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "accuracy",
        "score": float(metrics.get("accuracy", 0.0)),
    }


register_adapter(
    "mindcube",
    BenchmarkAdapter(
        name="mindcube",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
