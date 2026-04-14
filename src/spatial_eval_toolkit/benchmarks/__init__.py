"""Benchmark 适配器注册表与接口定义（包内版本）。

本模块提供轻量的 BenchmarkAdapter 抽象以及全局注册表，用于在
主流程中根据 benchmark 名称查找对应适配器。
"""

from typing import Any, Callable, Dict

AdapterPrepareFn = Callable[[Dict[str, Any], str], None]
AdapterEvalFn = Callable[[Dict[str, Any], str, Dict[str, Any]], None]


class BenchmarkAdapter:
    """单个 benchmark 的适配器封装。

    - prepare_inputs: 负责将原始数据转换为统一 JSONL 输入。
    - evaluate_outputs: 负责在预测结果 JSONL 上计算指标，并写入 summary_dict。
    """

    def __init__(
        self,
        name: str,
        prepare: AdapterPrepareFn,
        evaluate: AdapterEvalFn,
    ) -> None:
        self.name = name
        self.prepare_inputs = prepare
        self.evaluate_outputs = evaluate


ADAPTERS: Dict[str, BenchmarkAdapter] = {}


def register_adapter(name: str, adapter: BenchmarkAdapter) -> None:
    """注册一个 benchmark 适配器实现。"""
    ADAPTERS[name] = adapter


def get_adapter(name: str) -> BenchmarkAdapter:
    """按名称获取适配器，不存在时抛出异常。"""
    if name not in ADAPTERS:
        raise KeyError(f"Unknown benchmark adapter: {name!r}")
    return ADAPTERS[name]


# 导入各具体 benchmark 模块，以触发其注册逻辑。
# 注意：这些导入依赖于上面定义的 BenchmarkAdapter / register_adapter。
from . import spatial_consistency as _spatial_consistency  # noqa: F401,E402
from . import mindcube as _mindcube  # noqa: F401,E402
from . import mmsi_bench as _mmsi_bench  # noqa: F401,E402
from . import crosspoint as _crosspoint  # noqa: F401,E402
from . import mmbench as _mmbench  # noqa: F401,E402

__all__ = ["BenchmarkAdapter", "ADAPTERS", "register_adapter", "get_adapter"]
