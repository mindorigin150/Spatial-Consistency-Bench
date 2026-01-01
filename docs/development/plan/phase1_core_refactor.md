# Phase 1：核心工具与当前流程梳理（不改变对外行为）

> 目标：理清现有流程、抽取公共工具，为后续多 benchmark / 多引擎改造打基础。  
> 要求：这一阶段尽量不改变对外使用方式（命令行参数、输出目录结构先兼容），只在内部做整理与抽象。

---

## 1. 目标与范围

- 明确当前 Spatial-Consistency-Bench 的完整评估路径：
  - `tasks.yaml` → `run_benchmark.py` → `evaluate.py` / `plugins` → `report.py` → `results/...`
- 抽取以下通用能力到独立函数/模块（保持接口简单）：
  - JSONL 读写。
  - 路径/目录工具（`ensure_dir` 等）。
  - 图片路径解析与加载（在推理和评估中复用）。
  - 答案解析逻辑（从 `<answer>` 等格式中抽取）。
- 为后续迁移到 `data/outputs` / `data/results` 做准备：
  - 暂时保留原有 `results/` 路径，同时在内部新增一个「目标目录结构」的辅助函数（尚不完全启用）。

---

## 2. 需要修改/检查的文件

- `tasks.yaml`
  - 仅阅读与理解，不在 Phase 1 做结构性修改。

- `run_benchmark.py`
  - 梳理主流程：读取任务 → 加载模型 → 构建 prompt → 推理 → 写 JSONL。
  - 抽出不会改变行为的工具函数（例如 prompt 构建、批处理循环）。

- `evaluate.py`
  - 梳理评估入口与指标计算逻辑。
  - 找出「答案解析」「遍历 JSONL」等可复用的通用部分。

- `utils.py`
  - 检查现有工具函数，避免重复造轮子。
  - 将 JSONL I/O、目录工具等统一封装。

- `plugins/example_eval.py`
  - 理解插件式评估逻辑，为未来 benchmark adapter 设计提供参考。

- `infer.py`
  - 仅阅读，理解 Bagel 推理输入/输出格式，不在 Phase 1 对其结构做大调整。

---

## 3. 具体执行步骤

### 步骤 1：梳理当前 Spatial-Consistency 工作流

1. 阅读 `run_benchmark.py`，画出当前主流程（可以在本地记笔记，无需写回 repo）：
   - 如何从 `tasks.yaml` 解析任务。
   - 如何组织输入 JSONL。
   - 如何构造 prompt，如何喂给 vLLM。
   - 输出 JSONL 的字段有哪些。
2. 阅读 `evaluate.py` 与 `plugins/example_eval.py`：
   - 确认当前评估使用的输入字段（`question`、`gt_answer`、`answer` 等）。
   - 明确评估输出结构（目前写在哪里、格式如何）。
3. 阅读 `report.py`：
   - 看清楚它如何汇总 metrics、如何读取 `results` 目录。

### 步骤 2：统一 JSONL 读写与目录工具

1. 在 `utils.py` 中检查已有函数：
   - 如果已有 `load_jsonl` / `ensure_dir` 等，确认其行为符合预期。
   - 如有必要，轻量重构命名/参数，使之更通用，注意不破坏现有调用。
2. 保持对现有脚本的 import 兼容：
   - 统一从 `utils.py` 导出：`load_jsonl`、`save_jsonl`（如需要）、`ensure_dir`。
3. 在 Phase 1 中 **不改写输出目录结构**，仅保证后续可以通过新的工具函数构造 `data/outputs` / `data/results` 路径。

### 步骤 3：抽取答案解析逻辑

1. 在 `evaluate.py` / 相关代码中定位解析 `<answer>...</answer>`、"Final Answer" 等模式的代码。
2. 将该逻辑移动或抽取到 `utils.py`（或新建一个小模块，如 `parsing.py`）中，声明一个统一函数：
   - 示例签名：`parse_answer(text: str) -> str | None`。
3. 确保：
   - 原有评估流程依然调用这个函数，行为不变。
   - 未来 `run_benchmark.py` / `infer.py` 可以复用该函数写 `predicted_answer` 字段。

### 步骤 4：整理 `run_benchmark.py` 内部结构

1. 将以下逻辑拆成独立函数（保留在同文件或移入独立模块，视复杂度而定）：
   - prompt 构造（类似现有 `build_prompt`）。
   - 批量推理：读取输入 JSONL → 组 batch → 调模型 → 写输出 JSONL。
2. 暂不引入「engine 抽象」，但适当控制函数粒度，为 Phase 2 做准备：
   - 比如预留一个类似 `run_vllm_on_jsonl(...)` 的内部函数。
3. 严格确保命令行接口和输出字段不变：
   - 可以用少量样例数据手动跑一下以确认行为没有变化（如果环境允许）。

---

## 4. 验证与检查项

在 Phase 1 结束前，建议做以下自查（无需自动化测试也可以）：

- 用当前推荐命令（如 `run.sh` 或 `python run_benchmark.py ...`）在一个小任务上跑一遍：
  - 确认输出的 JSONL 字段内容没有明显变化。
  - 确认 `evaluate.py` 和 `report.py` 仍能正常运行。
- 检查 `utils.py` 中新增/修改的函数是否被其他模块正确引用，没有循环依赖。

---

## 5. Phase 1 输出物

- 代码层面：
  - `utils.py` 中有明确的 JSONL/目录工具函数。
  - 答案解析逻辑被抽取为可复用函数。
  - `run_benchmark.py` 内部结构更清晰，但 CLI 与输出行为保持兼容。
- 文档层面：
  - 可在 `docs/development_codex.md` 中简要更新一段「当前实现进度」说明（可选），不强制。

