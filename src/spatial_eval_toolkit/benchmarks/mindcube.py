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
    """对 MindCube 预测结果进行评估，对接原仓库的官方 metric。

    流程与 MindCube 提供的评估系统保持一致：
    1) 使用 MindCube/src/evaluation 中的 auto_evaluate 自动检测评估模式
    2) 支持两种评估模式：
       - basic: 仅计算答案准确率
       - cogmap: 完整的认知地图评估（包括空间关系相似度）
    3) 返回详细的分层统计数据，包括按 setting 分类的准确率
    """
    import sys
    import os

    # 延迟导入，避免在未使用 MindCube 时强依赖其环境
    mindcube_root = os.path.join(os.path.dirname(__file__), "../../../MindCube")
    if not os.path.exists(mindcube_root):
        raise ValueError(
            f"MindCube 源码目录不存在: {mindcube_root}\n"
            "请确保 MindCube 仓库位于项目根目录下"
        )

    # 将 MindCube/src 添加到 Python 路径
    mindcube_src = os.path.join(mindcube_root, "src")
    if mindcube_src not in sys.path:
        sys.path.insert(0, mindcube_src)

    try:
        from evaluation import auto_evaluate
    except ImportError as e:
        raise ImportError(
            f"无法导入 MindCube 评估模块: {e}\n"
            f"请确保 MindCube 源码完整且依赖已安装"
        )

    # 调用 MindCube 官方评估
    eval_results = auto_evaluate(predictions_jsonl)

    # 提取评估结果
    results = eval_results.get("results", {})
    error_cases = eval_results.get("error_cases", {})

    # 构造统一的 metrics 格式
    total = results.get("total", 0)
    correct = results.get("gen_cogmap_correct", 0)
    accuracy = results.get("gen_cogmap_accuracy", 0.0)

    metrics: Dict[str, Any] = {
        "overall_accuracy": accuracy,
        "total": total,
        "correct": correct,
        "unfiltered_total": results.get("unfiltered_total", total),
        "settings": results.get("settings", {}),
        "error_cases_count": sum(len(v) for v in error_cases.values()),
    }

    # 如果有认知地图相似度指标，也包含进来
    if "cogmap_similarity" in results:
        metrics["cogmap_similarity"] = results["cogmap_similarity"]

    task_name = task_cfg.get("name", "mindcube_task")
    tasks = summary_dict.setdefault("tasks", {})
    tasks[task_name] = {
        "metrics": metrics,
        "primary_metric": "overall_accuracy",
        "score": float(accuracy),
    }


register_adapter(
    "mindcube",
    BenchmarkAdapter(
        name="mindcube",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
