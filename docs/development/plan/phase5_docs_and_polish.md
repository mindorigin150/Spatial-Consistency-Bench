# Phase 5：文档完善与后续优化

> 目标：在核心功能跑通之后，补齐文档、清理旧路径/旧脚本用法，并为后续扩展留下清晰入口。

---

## 1. 目标与范围

- 更新并补充文档，确保使用者可以快速理解：
  - 如何在四个 benchmark 上跑评估。
  - 如何选择不同推理引擎（Bagel / vLLM）。
  - 如何读懂 `data/outputs` / `data/results`。
- 清理或标注旧的入口/脚本用法，避免混淆。
- 如果发现实现阶段有重复代码或小问题，在保证行为清晰的前提下做适度整理。

---

## 2. 需要更新/新增的文档

- `inference_guide.md`
  - 在现有 Bagel 使用说明的基础上，新增一节：
    - 说明如何通过统一 `run_benchmark.py` 调 Bagel 引擎。
    - 示例命令：

      ```bash
      python run_benchmark.py \
        --model /path/to/bagel \
        --engine bagel \
        --tasks tasks.yaml \
        --benchmark-filter spatial_consistency
      ```

  - 指出：
    - 何时直接用 `infer.py`（纯 Bagel 自测）。
    - 何时用统一 toolkit（多 benchmark 对比）。

- 新增文档：`docs/benchmarks.md`（名称可调整）
  - 内容包含：
    - 四个 benchmark 的简要介绍。
    - 每个 benchmark 对应的 `benchmark` 名（用于 `tasks.yaml` 与 CLI）。
    - 各自典型任务及推荐命令示例。
  - 示例结构：
    - Spatial-Consistency-Bench
    - MindCube
    - MMSI-Bench
    - CrossPoint

- 更新：`docs/development_codex.md`
  - 根据实际实现情况，标注：
    - 哪些部分已完成（Phase 1–4 的状态）。
    - 如果有设计与实现不一致的地方，在文档中说明原因。

---

## 3. 代码层面的适度整理

在确保功能正常后，可以做一些小范围的清理（避免大重构）：

- 移除明显不再使用的辅助函数或路径写法（例如早期的 `results/...` 特殊处理）。
- 对 `run_benchmark.py`、`engines.py`、`benchmarks/*` 中的函数进行简单分组与注释（遵循 PEP 8，避免冗长注释）。
- 确认：
  - `utils.py` 没有与其他模块重复的功能。
  - 没有循环依赖（例如 `engines.py` 与 `benchmarks/` 之间）。

---

## 4. 使用说明与示例命令

在文档中提供若干「典型用法」示例，便于用户直接复制使用：

- Spatial-Consistency-Bench + vLLM：

  ```bash
  python run_benchmark.py \
    --model /path/to/model \
    --engine vllm \
    --tasks tasks.yaml \
    --benchmark-filter spatial_consistency
  ```

- Spatial-Consistency-Bench + Bagel：

  ```bash
  python run_benchmark.py \
    --model /path/to/bagel \
    --engine bagel \
    --tasks tasks.yaml \
    --benchmark-filter spatial_consistency
  ```

- MindCube / MMSI-Bench / CrossPoint（示例）：

  ```bash
  python run_benchmark.py \
    --model /path/to/model \
    --engine vllm \
    --tasks tasks.yaml \
    --benchmark-filter mindcube
  ```

（具体命令根据最终 `tasks.yaml` 字段与 adapter 能力调整。）

---

## 5. 验证与发布前自查

在认为 Phase 5 完成之前，建议做一次整体自查：

- 文档是否覆盖了：
  - 四个 benchmark 的使用说明。
  - 多引擎使用方式。
  - 输出目录结构与结果解读。
- 代码与文档是否一致：
  - 文档中出现的命令在实际环境下可以直接运行（至少在一个小任务上验证）。
  - 文档中的路径与参数名称与代码保持对齐。
- 如果打算对外分享 repo：
  - README 中是否需要加入一小节「统一 eval toolkit 简介」，给出到详细文档的链接。

---

## 6. Phase 5 输出物

- 更新后的：
  - `inference_guide.md`
  - `docs/development_codex.md`
  - 新增的 `docs/benchmarks.md`（或同类文档）
- 一个相对干净、结构清晰的代码库：
  - `run_benchmark.py` 作为统一入口。
  - `engines.py` 管理推理引擎。
  - `benchmarks/` 管理各 benchmark adapter。
  - 统一的 `data/outputs` / `data/results` 目录布局。

