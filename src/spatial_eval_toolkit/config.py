"""模型配置加载工具。"""

import os
from copy import deepcopy
from typing import Any, Dict, Optional

import yaml

# 默认配置搜索路径：项目根目录/config/model/
_PROJECT_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
_CONFIG_MODEL_DIR = os.path.join(_PROJECT_ROOT, "config", "model")


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典，override 值优先。"""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_model_config(
    engine: str,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """加载模型 YAML 配置。

    Args:
        engine: "bagel" 或 "vllm"，用于定位默认路径 config/model/{engine}.yaml
        config_path: 显式路径，若提供则优先使用
    """
    if config_path is None:
        config_path = os.path.join(_CONFIG_MODEL_DIR, f"{engine}.yaml")

    if not os.path.exists(config_path):
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
