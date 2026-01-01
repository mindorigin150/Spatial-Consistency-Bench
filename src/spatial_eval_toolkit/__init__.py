"""
Spatial Evaluation Toolkit 顶层包。

主要组件：
- ``spatial_eval_toolkit.utils``：通用工具函数（JSONL、路径、答案解析等）
- ``spatial_eval_toolkit.engines``：推理引擎抽象与 vLLM / Bagel 封装
- ``spatial_eval_toolkit.benchmarks``：四个 benchmark 的适配器

推荐通过 ``run_benchmark.py`` 或 ``python -m spatial_eval_toolkit.cli`` 使用。
"""

__all__ = [
    "utils",
    "engines",
    "benchmarks",
]

