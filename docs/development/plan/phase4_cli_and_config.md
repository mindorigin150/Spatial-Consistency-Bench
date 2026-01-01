# Phase 4：统一 CLI 与任务配置（tasks.yaml）

> 目标：在已有引擎与 adapter 的基础上，打通「配置 → 准备输入 → 推理 → 评估 → 写结果」的完整链路，让 `run_benchmark.py` 成为统一入口。

---

## 1. 目标与范围

- 扩展并重构 `run_benchmark.py`：
  - 支持通过 `tasks.yaml` 统一管理四个 benchmark 的任务。
  - 支持通过 `--engine`、`--benchmark-filter`、`--task-filter` 选择引擎与任务子集。
  - 将输出目录统一切换到 `data/outputs` / `data/results`。
- 保持原有常见调用方式可用（可以在内部做映射/兼容）。

---

## 2. 需要修改的文件

- `run_benchmark.py`
  - CLI 参数解析。
  - 主流程调度。
- `tasks.yaml`
  - 补充 benchmark / name / input_type 等字段。
- `benchmarks/__init__.py` 及各 adapter
  - 如有必要，配合主流程调整函数签名或参数命名。

---

## 3. CLI 设计与实现步骤

### 步骤 1：扩展 argparse

在 `run_benchmark.py` 中扩展/调整命令行参数：

- 模型相关：
  - `--model` / `--model_path`（现有参数可继续使用）。
  - `--engine`：默认 `"vllm"`，可选 `"bagel"`，后续可扩展。
- 任务与 benchmark 相关：
  - `--tasks`：任务配置文件路径，默认 `tasks.yaml`。
  - `--benchmark-filter`：可选，支持逗号分隔多值（例如 `spatial_consistency,mindcube`）。
  - `--task-filter`：可选，可以是逗号分隔任务名或简单的前缀匹配（实现时可权衡复杂度）。
- 输出相关：
  - `--outputs-dir`：默认 `data/outputs`。
  - `--results-dir`：默认 `data/results`。
  - `--data-root`：数据根目录，供 `tasks.yaml` 中相对路径拼接使用。
- 模式相关：
  - `--mode`：默认 `raw_qa`，保留原有模式。

注意：对原有用户常用参数（比如 `--model`、`--tasks`）要保持兼容，新增参数尽量不改变其语义。

### 步骤 2：解析 tasks.yaml

1. 在 `run_benchmark.py` 中实现一个任务解析函数，例如：

   ```python
   def load_tasks(tasks_path: str) -> List[TaskCfg]:
       ...
   ```

   其中 `TaskCfg` 可以是简单的 `dict` 或 `dataclass`。

2. 解析时：
   - 为每个任务保证至少有：
     - `name`
     - `benchmark`
     - `input_type`
     - `input_path`/`input_paths`
     - `image_root`（如需要）
   - 可以在这里补齐默认值（例如从全局配置继承 `image_root`）。

3. 根据 `--benchmark-filter` / `--task-filter` 对任务列表进行筛选。

### 步骤 3：主流程调度（核心逻辑）

在 `run_benchmark.py` 中实现统一主流程（伪代码）：

```python
from benchmarks import ADAPTERS
from engines import run_inference

for task in selected_tasks:
    adapter = ADAPTERS[task["benchmark"]]

    # 1. 准备输入 JSONL
    input_jsonl = build_outputs_path(
        outputs_dir=args.outputs_dir,
        model_name=model_name,
        benchmark=task["benchmark"],
        task_name=task["name"],
    )
    adapter.prepare_inputs(task, output_jsonl=input_jsonl)

    # 2. 推理
    output_jsonl = input_jsonl  # 可以就地写入，或分开输入/输出文件
    run_inference(
        engine=args.engine,
        model_config=model_config,
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        image_root=task.get("image_root"),
        mode=args.mode,
    )

    # 3. 收集评估结果
    benchmark_summary = all_summaries.setdefault(task["benchmark"], {
        "benchmark": task["benchmark"],
        "model": model_name,
        "tasks": {},
    })
    adapter.evaluate_outputs(
        task_cfg=task,
        predictions_jsonl=output_jsonl,
        summary_dict=benchmark_summary,
    )
```

### 步骤 4：写入 results JSON

1. 在所有任务完成后，遍历 `all_summaries` 字典：
   - 对每个 `benchmark_summary`：
     - 构造输出路径：`data/results/<model>/<benchmark>.json`。
     - 使用 `json.dump` 写入。
2. 确保：
   - `benchmark_summary` 至少包含：
     - `"benchmark"`：字符串。
     - `"model"`：字符串。
     - `"tasks"`：字典，内部结构由 adapter 定义。

---

## 4. 与现有使用方式的兼容性

考虑到原脚本只是草稿，可以适当调整其调用方式，但建议：

1. 保留一个最接近原用法的命令，例如：

   ```bash
   python run_benchmark.py --model <MODEL_PATH> --tasks tasks.yaml --mode raw_qa
   ```

   该命令默认：
   - `--engine vllm`
   - `--outputs-dir data/outputs`
   - `--results-dir data/results`
   - `--benchmark-filter spatial_consistency`

2. 如果需要，可以在 README 或 `inference_guide.md` 中标明「新旧用法对比」，但这属于 Phase 5。

---

## 5. 验证与检查项

完成 Phase 4 后，至少做以下验证：

- 使用仅包含 Spatial-Consistency 任务的 `tasks.yaml`：
  - 跑一小部分任务，确认：
    - `data/outputs/<model>/spatial_consistency/*.jsonl` 存在且字段正确。
    - `data/results/<model>/spatial_consistency.json` 中有合理的 metrics。
- 若时间允许，可在 MindCube / MMSI-Bench / CrossPoint 之一上做一次端到端测试：
  - 使用适配好的任务配置，跑一次完整流程。
  - 检查输出路径与内容是否符合 adapter 设计。

---

## 6. Phase 4 输出物

- 统一入口脚本：
  - 重构后的 `run_benchmark.py`，支持多 benchmark / 多引擎。
- 配置：
  - 扩展且可用的 `tasks.yaml`，记录四个 benchmark 的任务。
- 数据输出：
  - 按 `data/outputs` / `data/results` 结构生成的实际评估结果（至少验证 Spatial-Consistency）。

