# 空间推理 Eval Toolkit 设计文档（讨论稿）

> 本文档用于约定本仓库未来的整体评估框架设计，先达成共识，再分阶段实现。  
> 语言统一使用简体中文。

目标：把当前仓库改造成一个 **至少支持四个 benchmark（Spatial-Consistency-Bench, MindCube, MMSI-Bench, CrossPoint）且容易扩展** 的 eval toolkit，同时兼容 Bagel 的 `infer.py` 和常规 vLLM 推理。

---

## 1. 总体目标与原则

- **统一入口与使用方式**  
  - 用户只需要通过少量统一的 CLI 参数（模型、引擎、任务/benchmark）就可以在不同 benchmark 上测评。

- **最大化复用现有代码**  
  - Spatial-Consistency-Bench：复用现有的 `tasks.yaml`、`run_benchmark.py`、`evaluate.py`、`report.py` 中有价值的逻辑，但允许重构，使结构更清晰。
  - `MindCube/`、`MMSI-Bench/`、`CrossPoint/`：视为上游框架，通过「adapter + 轻量封装」方式接入，而不是完全重写。
  - 推理引擎：
    - Bagel：基于 `infer.py`。
    - 通用 vLLM/本地模型：基于 `run_benchmark.py` 的核心逻辑。

- **统一内部数据格式**  
  - 在 toolkit 内部使用统一的 JSONL schema 进行推理与评估：
    - 至少包含：`id`、`question`、`images`（或 `image_k*`）、`gt_answer`、`full_output`、`predicted_answer` 等。
  - 所有 benchmark 都要能映射到这个内部格式。

- **强调可扩展性与简洁性**  
  - 使用函数式 + 小模块，而不是复杂类层次。
  - 易于新增 benchmark、新增推理引擎。
  - 脚本保持脚本风格，按 AGENTS.md 要求使用 `argparse` 扩展现有入口。

---

## 2. 分层设计概览

整个 toolkit 按逻辑分为三层：

1. **核心层（与具体 benchmark 无关）**
   - 提供通用工具函数：
     - JSONL 读写（`load_jsonl`、`save_jsonl`）。
     - 路径处理、目录创建（`ensure_dir`）。
     - 答案解析（从 `<answer>...</answer>`、"Final Answer" 等形式提取）。
     - 任务配置解析（从扩展后的 `tasks.yaml` 解析内部 TaskSpec）。
   - 负责统一的 **数据目录结构**（见第 3 节）。

2. **Benchmark Adapter 层**
   - 每个 benchmark 一个 adapter 模块：
     - 负责该 benchmark 原生格式 ↔ 统一 JSONL 格式之间的转换。
     - 负责在统一 JSONL 输出上计算指标（可以调用原仓库的 eval 代码，或自己实现）。

3. **推理引擎层**
   - 提供统一的推理接口，屏蔽不同模型/框架细节：
     - `vllm_engine`：封装当前 `run_benchmark.py` 的核心逻辑。
     - `bagel_engine`：封装 `infer.py` 的逻辑。
     - 未来可以扩展 API 模型等。

CLI（例如扩展后的 `run_benchmark.py`）只负责调度：解析任务 → 调用 adapter 生成输入 → 调用引擎推理 → 调用 adapter 评估 → 写 summary。

---

## 3. 统一的数据与目录结构

### 3.1 内部 JSONL 数据格式

统一使用接近当前 Spatial-Consistency-Bench 的 JSONL schema：

- 基本字段（输入阶段）：
  - `id`：样本唯一 ID。
  - `question`：问题文本 / prompt。
  - `images`：图片路径列表，相对于某个 `image_root`。
  - 可选：`gt_answer`：用于评估的标准答案。
  - 可选：`metadata`：benchmark 特有的附加信息（字典）。

- 推理后追加字段：
  - `full_output`：模型原始输出文本。
  - `predicted_answer`：根据统一解析规则抽取出的答案。
  - `success`：本样本是否推理成功。
  - `error`：错误信息（失败时）。

所有 benchmark 的输入数据都先通过 adapter 转成这个格式，然后再喂给统一的推理引擎。

### 3.2 统一的输出目录结构（按你的建议）

在仓库根目录下新增一个统一的 `data/` 目录，用于存放所有 eval 结果，分为两类：

- **汇总结果（便于直接看）**  
  - 路径：`data/results/<model_name>/<benchmark>.json`  
  - 示例：
    - `data/results/bagel_zebra/spatial_consistency.json`
    - `data/results/bagel_zebra/mindcube.json`
    - `data/results/bagel_zebra/mmsi_bench.json`
    - `data/results/bagel_zebra/crosspoint.json`
  - 内容：**该 benchmark 下所有任务的聚合指标**，不再在这里写每道题的结果，方便快速查看整体表现。
    - 例如：
      ```json
      {
        "benchmark": "spatial_consistency",
        "model": "bagel_zebra",
        "tasks": {
          "depth_ordering": {"accuracy": 0.78, "num_samples": 1000},
          "object_counting": {"accuracy": 0.65, "num_samples": 800}
        },
        "overall": {
          "avg_accuracy": 0.72
        }
      }
      ```

- **细粒度输出（方便 case study、调试）**  
  - 路径：`data/outputs/<model_name>/<benchmark>/...`
  - 目录结构示例：
    - `data/outputs/bagel_zebra/spatial_consistency/depth_ordering.jsonl`
    - `data/outputs/bagel_zebra/spatial_consistency/object_counting.jsonl`
    - `data/outputs/bagel_zebra/mindcube/tinybench.jsonl`
    - `data/outputs/bagel_zebra/crosspoint/default.jsonl`
  - 每个 JSONL 文件对应一个具体 task，包含：
    - 输入字段：`id`、`question`、`images`、`gt_answer` 等。
    - 输出字段：`full_output`、`predicted_answer`、`success`、`error`。

对 Spatial-Consistency-Bench 来说，这意味着：

- 原先 `report.py` 中那种「把每个样本结果都塞进一个大 summary 文件」的设计会调整为：
  - summary/aggregate 信息写入 `data/results/<model>/spatial_consistency.json`。
  - 每个 task 的 per-sample 结果写到 `data/outputs/<model>/spatial_consistency/<task>.jsonl`。
- 如果以后需要做按错题聚合的 case study，可以在 `data/outputs/...` 里衍生出新的 JSON/JSONL，但 **不污染 summary 文件**。

---

## 4. Benchmark Adapter 设计

在一个新的目录（例如 `benchmarks/` 或 `plugins/benchmarks/`）下，为每个 benchmark 写一个 adapter 模块：

- 例如：
  - `benchmarks/spatial_consistency.py`
  - `benchmarks/mindcube.py`
  - `benchmarks/mmsi_bench.py`
  - `benchmarks/crosspoint.py`

每个 adapter 暴露一组统一的函数接口（函数即可，不必写类）：

1. `prepare_inputs(task_cfg, *, output_jsonl) -> None`
   - 功能：根据 `tasks.yaml` 中的任务配置，将该 benchmark 对应的原始数据转换为统一 JSONL，写入 `output_jsonl`。
   - 对于已经是接近目标格式的 benchmark（例如当前 Spatial-Consistency），只需轻量转换。

2. `evaluate_outputs(task_cfg, *, predictions_jsonl, summary_dict) -> None`
   - 功能：读取 `predictions_jsonl`（来自 `data/outputs/...`），计算该任务的指标（准确率等），并把结果写入一个 Python dict（`summary_dict`），由外层汇总后写到 `data/results/<model>/<benchmark>.json`。
   - 对于 Spatial-Consistency：
     - 可复用现有 `evaluate.py` / `plugins/` 中的逻辑。
   - 对于 MindCube / MMSI-Bench / CrossPoint：
     - 优先考虑调用原仓库中的官方 eval 脚本（如果易于封装）。
     - 如果集成成本较高，可先实现一个简化版本（例如只输出准确率），后续再逐步对齐官方指标。

3. （可选）其他辅助函数  
   - 比如 `list_subtasks()`、`default_image_root()` 等，便于 CLI 自动发现子任务。

另外，通过一个简单的注册表路由到具体 adapter，例如：

```python
BENCHMARK_ADAPTERS = {
    "spatial_consistency": spatial_consistency_adapter,
    "mindcube": mindcube_adapter,
    "mmsi_bench": mmsi_adapter,
    "crosspoint": crosspoint_adapter,
}
```

---

## 5. 推理引擎设计

为了同时支持 Bagel（`infer.py`）和通用 vLLM（`run_benchmark.py`），引入一个轻量的“推理引擎”抽象：

### 5.1 统一接口

在新模块（例如 `engines.py`）中定义一个统一的调度函数：

```python
def run_inference(
    engine: str,
    *,
    model_config: dict,
    input_jsonl: str,
    output_jsonl: str,
    image_root: str | None,
    mode: str,
    extra_args: dict | None = None,
): ...
```

具体引擎实现：

1. `vllm_engine`
   - 从现有 `run_benchmark.py` 中抽取：
     - 模型加载 `LLM(...)`。
     - prompt 构造（`build_prompt`）。
     - 批量推理与写 JSONL 的逻辑。
   - 使 `run_benchmark.py` 自身也通过这个 engine 调用，从而避免重复逻辑。

2. `bagel_engine`
   - 封装 `infer.py`：
     - 接收统一 JSONL（`id`、`question`、`images`）作为输入。
     - 转成 `infer.py` 需要的格式（如果有细节差异）。
     - 保证输出 JSONL 满足统一内部 schema（`full_output`、`predicted_answer` 等）。
   - 具体实现上，可以：
     - 在 `infer.py` 里抽出核心函数，供 engine 直接调用。
     - 保留 CLI 用法不变（`python infer.py ...`），只是在内部多一个函数封装。

3. 未来扩展
   - 若需要接入 GPT / Claude / Gemini / 其他开源模型，只需新增一个 engine 实现，并在 `ENGINES` 字典中注册即可。

CLI 层通过 `--engine` 参数选择使用哪一种引擎，例如 `--engine vllm`、`--engine bagel`。

---

## 6. 统一 CLI 工作流（基于重构后的 run_benchmark.py）

考虑到当前 AGENTS.md 建议「优先扩展已有 CLI」，我们计划 **重构并扩展 `run_benchmark.py`，将其作为统一入口**。原脚本只是草稿，可以大胆调整为更清晰的结构。

### 6.1 CLI 参数设想

在现有基础上扩展：

- 模型相关：
  - `--model` / `--model_path`：模型路径或名称。
  - `--engine`：`vllm`（默认）、`bagel`、后续其他。
- 任务相关：
  - `--tasks`: 任务配置文件（默认 `tasks.yaml`）。
  - `--task-filter`：可选，按名称/模式筛选任务（例如只跑 `mindcube_*`）。
  - `--benchmark-filter`：可选，按 benchmark 名称筛选（例如只跑 `spatial_consistency`）。
- 输出相关：
  - `--data-root`: 可以指定基础数据目录（如图片、原始 JSONL），用于组合路径。
  - `--outputs-dir`: 默认为 `data/outputs`。
  - `--results-dir`: 默认为 `data/results`。
- 模式相关：
  - `--mode`: 例如 `qa` / `text_cot` / `interleaved_cot` 等推理模式。

### 6.2 执行流程

统一工作流：

1. 解析 `tasks.yaml`，根据 `--task-filter` / `--benchmark-filter` 选出要执行的任务列表。
2. 对每个任务：
   - 根据 `task_cfg["benchmark"]` 找到对应 adapter。
   - 通过 adapter 的 `prepare_inputs` 生成统一 JSONL 输入：
     - 输出到：`data/outputs/<model>/<benchmark>/<task_name>.jsonl` 的「输入部分」（或者中间文件）。
3. 调用 `run_inference(engine=..., input_jsonl=..., output_jsonl=...)`：
   - 输出的 JSONL 即为「输入 + 模型输出」的合并结果。
4. 评估阶段：
   - 调用 adapter 的 `evaluate_outputs` 计算该任务的指标。
   - 将结果写入一个内存中的 summary 结构。
5. 所有任务跑完后：
   - 将每个 benchmark 的 summary 写入：
     - `data/results/<model>/<benchmark>.json`。

Spatial-Consistency-Bench 的使用示例：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter spatial_consistency
```

MindCube 示例（假设用 Bagel 引擎）：

```bash
python run_benchmark.py \
  --model /path/to/bagel_model \
  --engine bagel \
  --tasks tasks.yaml \
  --benchmark-filter mindcube
```

---

## 7. tasks.yaml 扩展设计

当前 `tasks.yaml` 主要面向 Spatial-Consistency。为了多 benchmark 支持，我们可以将其扩展为一个「任务注册表」：

每个任务条目包含：

- `name`：任务名，例如 `depth_ordering`、`mindcube_tinybench`。
- `benchmark`：`spatial_consistency`、`mindcube`、`mmsi_bench`、`crosspoint` 等。
- `input_type`：标记如何获取原始数据：
  - `jsonl`: 直接指定输入 JSONL 路径。
  - `benchmark_native`: 由 adapter 内部决定如何从原生数据生成 JSONL。
- `input_path` / `input_paths`：原始数据路径（相对 `data_root`）。
- `image_root`：图片根目录（相对或绝对路径，尽量避免机器特定路径）。
- 可选的评估/模式设置：
  - `eval_type`、`metric_set` 等，用于告诉 adapter 如何评估。
  - `mode`：如 `qa` / `text_cot` / `interleaved_cot`，用于影响 prompt 或解析规则。

原则：**所有具体路径都尽量收敛到 `tasks.yaml`，避免在代码中硬编码机器路径**。

---

## 8. 可扩展性的约定

### 8.1 新增 benchmark

新增一个 benchmark 的步骤：

1. 新增 adapter 模块：
   - 在 `benchmarks/` 新建一个 `<new_benchmark>.py`。
   - 实现 `prepare_inputs`、`evaluate_outputs`。
   - 把 benchmark 名加入 `BENCHMARK_ADAPTERS`。

2. 在 `tasks.yaml` 中增加该 benchmark 的任务条目：
   - 填好 `benchmark`、`name`、数据路径、图片路径等。

3. 如需要特殊的 summary 结构：
   - 可以在 adapter 的评估函数中自定义字段，summary 写入 `data/results/<model>/<benchmark>.json`。

### 8.2 新增推理引擎

1. 在 `engines.py` 中新增一个函数实现：
   - 例如 `run_inference_api(...)`。
2. 在 `ENGINES` 字典中注册：
   - `ENGINES["api"] = run_inference_api`。
3. 在 CLI 中通过 `--engine api` 调用。

---

## 9. 实现计划（分阶段）

结合你对“没有历史包袱、可以重构原脚本”的意见，计划如下：

### Phase 1：整理与抽取公共工具（不改变整体行为）

- 从 `utils.py`、`evaluate.py`、`run_benchmark.py`、`infer.py` 中整理出：
  - JSONL 读写、路径工具。
  - 统一的答案解析函数。
  - 模板化的 prompt 构建逻辑。
- 同时把现有 Spatial-Consistency 的输出迁移到 `data/outputs`/`data/results` 结构（在代码里做兼容处理）。

### Phase 2：引入推理引擎抽象

- 在 `engines.py` 中实现：
  - `vllm_engine`（重构自 `run_benchmark.py`）。
  - `bagel_engine`（重构自 `infer.py`）。
- 将 `run_benchmark.py` 改造为使用 `run_inference(engine=...)` 的统一路径。

### Phase 3：实现四个 benchmark 的 adapter

- Spatial-Consistency-Bench：
  - 先将现有逻辑包装为 adapter。
  - 调整 `report.py` 输出到 `data/results/<model>/spatial_consistency.json`。
- MindCube / MMSI-Bench / CrossPoint：
  - 优先实现一条「happy path」：一个典型任务 + 基本指标。
  - 有余力时再对齐各自官方评估脚本的全部指标。

### Phase 4：统一 CLI 和配置

- 完成 `run_benchmark.py` 对 `--engine`、`--benchmark-filter`、扩展版 `tasks.yaml` 的支持。
- 添加对 `data/outputs` / `data/results` 的路径参数支持。

### Phase 5：文档与后续改进

- 更新 `inference_guide.md`，说明：
  - 如何通过统一 CLI 跑 Bagel / vLLM。
  - 如何指定 benchmark、任务和输出目录。
- 视需要新增一个简短的 `docs/benchmarks.md`，总结各个 benchmark 的 adapter 使用方式。

---

目前框架和目录设计已经按你的建议（`data/results` + `data/outputs`）写入本文件。  
如果整体方向没有问题，下一步我会从 Phase 1 开始对现有脚本进行重构与落地实现。  

---

## 10. 当前实现进度（由 Codex 自动更新）

> 本小节用于简要记录已经完成的阶段性工作，方便与代码对应。

- Phase 1（进行中 → 初版完成）
  - 在 `utils.py` 中整理并统一了基础工具函数：
    - JSONL I/O：`load_jsonl`、`write_jsonl`、`save_jsonl`。
    - 目录工具：`ensure_dir`。
    - 选择题解析相关工具：`parse_options_from_question`、`guess_letter_from_pred` 等。
    - 统一的答案解析函数：`parse_answer` / `extract_answer`，支持 `<answer>...</answer>` 与 `Final Answer:` 两种常见模式。
    - 图像相关工具：`resolve_paths`、`collect_images_from_item`、`load_image_safe`。
    - 为未来统一目录结构预留了辅助函数：
      - `build_task_output_path(outputs_root, model_name, benchmark, task_name)`
      - `build_benchmark_results_path(results_root, model_name, benchmark)`
  - `run_benchmark.py`：
    - 改为复用 `utils.py` 中的图像路径与加载工具，避免重复实现。
    - 保持 CLI 参数与输出目录结构不变（仍使用 `results/<model>/{raw,metrics}` 与 `summary_*.json`），仅做内部依赖整理。
  - `evaluate.py`：
    - 继续通过 `extract_answer` 使用统一的答案解析逻辑，行为在原有基础上做了「向后兼容的增强」：额外支持 `Final Answer:` 模式。

- Phase 2（进行中 → 初版完成）
  - 新增 `engines.py`：
    - 定义统一的引擎调度入口 `run_inference(engine, model_config, input_jsonl, output_jsonl, image_root, mode, extra_args)`。
    - 提供简单的引擎注册表 `ENGINES` 以及 `register_engine`，便于后续扩展更多引擎类型。
    - 实现 `vllm_engine`：
      - 从原 `run_benchmark.py` 中抽取并重组 vLLM 推理主循环（包括多图 prompt 构造、批量生成、进度条展示等）。
      - 要求外部通过 `model_config["llm"]` 传入已初始化的 `vllm.LLM` 实例，从而避免在每个任务/文件内重复加载模型。
    - 实现 `bagel_engine`：
      - 通过调用新抽出的 `infer.run_bagel_inference(...)` 完成 Bagel 推理。
      - 支持通过 `model_config` / `extra_args` 覆盖 Bagel 相关推理超参（如 `num_gpus`、`enable_cot` 等）。
  - 重构 `run_benchmark.py`：
    - 删除脚本内与 prompt / vLLM 推理相关的函数与常量（`THINKING_SYSTEM_PROMPT`、`RAW_QA_SYSTEM_PROMPT`、`build_prompt`、`infer_file`），改为统一调用 `run_inference(engine="vllm", ...)`。
    - 仍在脚本内部构造一次 `LLM(...)` 实例，并通过 `model_config` 传入引擎层，以保持性能与现有 CLI 行为不变。
    - 任务循环与评估流程保持不变，输出仍写入 `results/<model>/{raw,metrics}` 与 `summary_*.json`，尚未切换到 `data/` 目录结构（将在后续 Phase 中完成）。
  - 重构 `infer.py`：
    - 抽出可复用的核心函数 `run_bagel_inference(...)`，接受显式参数（模型路径、输入/输出 JSONL、图片根目录以及推理超参），内部通过构造 `argparse.Namespace` 与 `_run_bagel_with_args` 复用原本 CLI 逻辑。
    - 将原 `main()` 的主体流程迁移到 `_run_bagel_with_args(args)`，并让 CLI `main()` 仅负责 `parse_args()` 与调用该核心函数，从而保证：
      - 现有命令行调用方式完全兼容（`python infer.py ...`）。
      - 引擎层可以直接从 Python 代码中调用 `run_bagel_inference` 进行推理。

- 验证说明
  - 目前已通过 `python -m compileall .` 对仓库进行语法级检查，确保重构后的脚本至少在导入与编译阶段无错误。
  - 尚未在本环境中跑完整的 Spatial-Consistency benchmark 实验；建议在你本地按原有命令（如 `bash run.sh` 或 `python run_benchmark.py ...`）跑一个小任务做 sanity check，确认数值表现与预期一致。

- Phase 3（benchmark adapters：已完成首版）
  - 新增 `benchmarks/` 目录与基类/注册表：
    - `benchmarks/__init__.py` 中定义 `BenchmarkAdapter` 抽象、全局注册表 `ADAPTERS`、`register_adapter`/`get_adapter` 等；
    - 导入各具体 benchmark 模块以触发注册逻辑。
  - 为四个 benchmark 实现首版 adapter：
    - `benchmarks/spatial_consistency.py`：
      - `prepare_inputs`：从 `tasks.yaml` 提供的 `test_files` 等字段读取原始 JSONL，补齐 `id`、标准化 `images` 字段，写出统一输入 JSONL；
      - `evaluate_outputs`：在统一预测 JSONL 上复用 `evaluate.py` 中的选择题评估逻辑，产出包含 `metrics` / `primary_metric` / `score` 的任务级结果。
    - `benchmarks/mindcube.py`、`benchmarks/mmsi_bench.py`、`benchmarks/crosspoint.py`：
      - 各自实现了从原始数据格式到统一 JSONL 的最小必要转换（填充 `id`、`question`、`gt_answer`、`images` 等）；
      - 统一使用 `benchmarks/utils_simple_accuracy.py` 提供的简化准确率计算函数，输出与 Spatial-Consistency 相同外壳结构的任务级结果。
  - 目前四个 benchmark 都可以在统一 JSONL schema 下完成「准备输入 → 推理 → 计算基础准确率」的闭环，后续如果需要更丰富的指标，可以在各自 adapter 内独立扩展 `metrics` 字段。

- Phase 4（统一 CLI 与输出目录：已完成首版）
  - 将 `run_benchmark.py` 重构为统一评估入口脚本：
    - 支持通过：
      - `--engine` 在 `vllm` / `bagel` 之间切换；
      - `--benchmark-filter` / `--task-filter` 选择要运行的 benchmark 与任务；
      - `--data-root` 统一为任务配置中的相对路径补前缀，避免硬编码机器路径。
    - 使用统一的输出目录布局（符合「data/outputs + data/results」的设计）：
      - 细粒度结果：
        - `data/outputs/<model_name>/<benchmark>/<task_name>_inputs.jsonl`（adapter 生成的标准化输入）；
        - `data/outputs/<model_name>/<benchmark>/<task_name>.jsonl`（推理后的预测结果）。
      - 汇总结果：
        - `data/results/<model_name>/<benchmark>.json`，只保留任务级指标与整体平均分。
    - 主循环逻辑：
      - 对每个任务调用 adapter 的 `prepare_inputs` 生成输入 JSONL；
      - 调用 `run_inference`（engine 抽象）写出预测 JSONL；
      - 调用 adapter 的 `evaluate_outputs` 在内存中的 `summary_dict` 上累积任务级结果；
      - 所有任务完成后，为每个 benchmark 计算简单平均得分 `overall.avg_score`，并写入对应的 summary JSON。
  - 与 Phase 1–2 的引擎抽象结合后，目前整个评估流程已经统一为：
    - `run_benchmark.py`（CLI 调度） → `benchmarks/*`（adapter） → `engines.py`（推理引擎） → 统一输出目录。

- Phase 5（文档与整理：当前阶段）
  - 将原先英文版的 Bagel 推理指南 `inference_guide.md` 重写为中文文档，并加入统一 eval toolkit 的使用说明：
    - 重点说明何时使用 `run_benchmark.py`（多 benchmark 统一评估）以及何时直接使用 `infer.py`（单独 Bagel 推理）；
    - 解释统一输出目录结构：`data/outputs/<model>/<benchmark>/<task>.jsonl` 与 `data/results/<model>/<benchmark>.json`。
  - 新增 `docs/benchmarks.md`：
    - 概要介绍四个 benchmark 的定位、在 `tasks.yaml` / CLI 中使用的 `benchmark` 名称；
    - 给出每个 benchmark 的典型运行命令与结果文件位置，方便查阅。
  - 本文件（`docs/development_codex.md`）本节增加了对 Phase 3–5 现实进度的简要总结，以便后续对照实现与设计。

整体而言，设计文档中提出的分层结构（统一 CLI → benchmark adapters → 推理引擎 → 工具函数）已经在代码层面落地，输出目录也按「data/outputs + data/results」的形式与最初讨论保持一致。后续如需新增 benchmark 或扩展更复杂的指标，可以直接在 `benchmarks/*` 中按当前模式迭代。 
