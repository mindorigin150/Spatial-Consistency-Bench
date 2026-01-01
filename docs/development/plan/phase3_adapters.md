# Phase 3：Benchmark Adapter（Spatial-Consistency / MindCube / MMSI-Bench / CrossPoint）

> 目标：为四个 benchmark 建立统一的 adapter 接口，实现原生数据 ↔ 统一 JSONL 的转换，以及各自的指标计算逻辑，并落地统一的数据输出目录结构。

---

## 1. 目标与范围

- 为每个 benchmark 编写一个 adapter 模块，输出到统一目录：
  - 细粒度输出：`data/outputs/<model>/<benchmark>/<task>.jsonl`
  - 汇总结果：`data/results/<model>/<benchmark>.json`
- 适配的四个 benchmark：
  - `spatial_consistency`（当前 repo 主体）。
  - `mindcube`（`MindCube/`）。
  - `mmsi_bench`（`MMSI-Bench/`）。
  - `crosspoint`（`CrossPoint/`）。
- 统一 adapter 接口（函数式）：
  - `prepare_inputs(task_cfg, *, output_jsonl) -> None`
  - `evaluate_outputs(task_cfg, *, predictions_jsonl, summary_dict) -> None`

---

## 2. 新增目录与文件规划

- 新增目录：
  - `benchmarks/`（名字可调整，但建议简单直观）。

- 新增文件：
  - `benchmarks/__init__.py`
  - `benchmarks/spatial_consistency.py`
  - `benchmarks/mindcube.py`
  - `benchmarks/mmsi_bench.py`
  - `benchmarks/crosspoint.py`

---

## 3. 统一 adapter 接口设计

在 `benchmarks/__init__.py` 中定义统一接口与注册表：

```python
from typing import Dict, Any, Callable

AdapterPrepareFn = Callable[[Dict[str, Any], str], None]
AdapterEvalFn = Callable[[Dict[str, Any], str, Dict[str, Any]], None]

class BenchmarkAdapter:
    def __init__(self, name: str, prepare, evaluate):
        self.name = name
        self.prepare_inputs = prepare
        self.evaluate_outputs = evaluate

ADAPTERS: Dict[str, BenchmarkAdapter] = {}

def register_adapter(name: str, adapter: BenchmarkAdapter):
    ADAPTERS[name] = adapter
```

每个具体 adapter 模块实现两个函数：

```python
def prepare_inputs(task_cfg: dict, output_jsonl: str) -> None:
    ...

def evaluate_outputs(task_cfg: dict, predictions_jsonl: str, summary_dict: dict) -> None:
    ...
```

并在模块被导入时注册：

```python
from . import register_adapter, BenchmarkAdapter

register_adapter(
    "spatial_consistency",
    BenchmarkAdapter(
        name="spatial_consistency",
        prepare=prepare_inputs,
        evaluate=evaluate_outputs,
    ),
)
```

---

## 4. 各 benchmark adapter 的具体工作

### 4.1 Spatial-Consistency（当前主 benchmark）

目标：把现有流程改造成适配上述接口，同时迁移到 `data/outputs` / `data/results`。

1. `prepare_inputs`：
   - 输入：`task_cfg`（由 `tasks.yaml` 解析得到），包含：
     - `input_type`, `input_path`, `image_root` 等。
   - 行为：
     - 从现有输入 JSONL（或其他格式）中读入数据。
     - 构建内部统一 JSONL：`id`、`question`、`images`、`gt_answer` 等。
     - 写入 `output_jsonl`（位于 `data/outputs/<model>/spatial_consistency/<task>.jsonl`，由外层决定路径字符串）。

2. `evaluate_outputs`：
   - 输入：
     - `predictions_jsonl`：模型输出后的 JSONL（包含 `full_output`、`predicted_answer` 等）。
     - `summary_dict`：外层传入的 Python dict，用于累计结果。
   - 行为：
     - 复用 `evaluate.py` / `plugins/` 中的逻辑，计算各类准确率指标。
     - 将结果填入：

       ```python
       summary_dict.setdefault("tasks", {})[task_name] = {
           "metrics": {
               ...  # adapter 自己定义，例如 accuracy, per_type_acc 等
           },
           "primary_metric": "accuracy",
           "score": float_value,
       }
       ```

3. `data/results` 输出：
   - 外层在所有任务跑完后，将 `summary_dict` 包装成：

     ```python
     {
       "benchmark": "spatial_consistency",
       "model": model_name,
       "tasks": summary_dict["tasks"],
     }
     ```

   - 写到：`data/results/<model>/spatial_consistency.json`。

### 4.2 MindCube adapter

目标：在不深入修改 `MindCube/` 代码的前提下，提供一条简单 eval 路径：

1. 分析 `MindCube/README.md` 与其 eval 脚本：
   - 找到最简单的「已有 JSONL / 评估命令」，确定数据格式。
2. `prepare_inputs`：
   - 根据 `tasks.yaml` 中 MindCube 的配置，找到对应的原始 JSONL。
   - 将其转换为内部统一 JSONL：
     - 映射字段：`id`、`question`、`images`、`gt_answer`。
     - 如有多种 task 类型，可先从一个典型 task（如 `tinybench`）入手。
3. `evaluate_outputs`：
   - 首版本可以先实现「简化版」评估：
     - 直接比较 `predicted_answer` 与 `gt_answer`，算 accuracy。
   - 后续如有需要，再考虑调用 `MindCube/` 中的官方评估脚本：
     - 例如将 `predictions_jsonl` 转回其原格式，调用 `MindCube` 的 eval script，并把结果 parse 回来。

### 4.3 MMSI-Bench adapter

类似 MindCube：

1. 阅读 `MMSI-Bench/README.md` 及 `run.py` / eval 逻辑。
2. 选定一个典型任务/配置作为第一阶段支持对象。
3. 实现：
   - `prepare_inputs`：原始格式 → 统一 JSONL。
   - `evaluate_outputs`：
     - 简化版：基于 `gt_answer` / `predicted_answer` 算 accuracy。
     - 未来扩展：对接 `MMSI-Bench` 原有评估脚本，加入更细致指标。

### 4.4 CrossPoint adapter

1. 阅读 `CrossPoint/README.md`，理解其 eval 流程：
   - 数据格式（JSONL 中坐标/标签的形式）。
   - 官方 metric（例如点对应准确率等）。
2. `prepare_inputs`：
   - 将 CrossPoint-Bench 的原始 JSONL 转成统一 JSONL。
   - `metadata` 中可以保留必要的坐标/几何信息，以便将来更丰富的评估。
3. `evaluate_outputs`：
   - 最简版本：根据任务类型，定义一个可行的 accuracy 或 IoU 计算方式。
   - 长期目标：对接 CrossPoint 提供的官方 metric 计算脚本。

---

## 5. 与 tasks.yaml 的协同

在 Phase 3 中，同时对 `tasks.yaml` 进行最小必要的结构扩展：

- 为每个任务增加：
  - `benchmark`: `"spatial_consistency" | "mindcube" | "mmsi_bench" | "crosspoint"`。
  - `name`: 任务内部唯一名（便于作为 JSON key 和输出文件名）。
  - `input_type`: `"jsonl"` / `"benchmark_native"` 等。
  - `input_path` / `input_paths`: 原始数据路径。
  - `image_root`: 图片根目录。

适配逻辑：

- CLI/主流程根据 `benchmark` 字段从 `ADAPTERS` 中选择 adapter。
- 对不同 benchmark 的字段差异，统一由对应 adapter 消化，主流程不感知。

---

## 6. 验证与检查项

建议按 benchmark 逐个验证：

1. Spatial-Consistency：
   - 使用当前推荐命令（或简化命令）跑一小部分任务。
   - 检查：
     - `data/outputs/<model>/spatial_consistency/*.jsonl` 是否包含预期字段。
     - `data/results/<model>/spatial_consistency.json` 是否有合理的 metrics。
2. MindCube / MMSI-Bench / CrossPoint：
   - 初次只需用一个小任务（或手工构造的少量样例）验证：
     - prepare → 推理 → evaluate 能跑通。
     - 输出目录结构与预期一致。

---

## 7. Phase 3 输出物

- 新增：
  - `benchmarks/` 目录及四个 adapter 模块。
  - `benchmarks/__init__.py` 中的 adapter 注册表。
- 修改：
  - `tasks.yaml`：加入 `benchmark`、`name` 等字段。
  - 主流程（后续 Phase 4 中）将会调用 adapter，这里暂时只保证 adapter 本身代码正确、可被导入调用。

