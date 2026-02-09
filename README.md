# Spatial Evaluation Toolkit

本仓库提供一个统一的 **空间推理评测工具集（Spatial Evaluation Toolkit）**，用于在多个 benchmark 上评估多模态模型，包括：

- `Spatial-Consistency-Bench`
- `MindCube`
- `MMSI-Bench`
- `CrossPoint`

并支持两类推理后端：

- 使用 `vllm` 的通用多模态模型；
- 使用 Bagel 官方实现的 Bagel-Zebra-CoT 模型（通过本仓库内的 `infer.py` 封装）。

详细设计与开发说明见 `docs/development.md`、`docs/development_codex.md`。

## 安装与项目结构

本仓库已经整理为标准的 `src/` 布局，核心代码都在：

- `src/spatial_eval_toolkit/`
  - `utils.py`：通用工具（JSONL 读写、路径处理、答案解析等）
  - `engines.py`：推理引擎抽象与 `vllm` / Bagel 引擎
  - `benchmarks/`：四个 benchmark 的适配器
  - `cli.py`：统一命令行入口

根目录保留了一些脚本用于兼容或单独使用：

- `run_benchmark.py`：兼容入口，内部直接调用 `spatial_eval_toolkit.cli.main`
- `evaluate.py`、`report.py`：Spatial-Consistency-Bench 相关的评估与汇总脚本
- `infer.py`：Bagel-Zebra-CoT 官方推理脚本（稍作封装，供 `bagel` 引擎复用）

安装（开发模式）：

```bash
pip install -e .
```

安装完成后可以直接使用命令行入口：

```bash
spatial-eval --model <MODEL_PATH> --tasks tasks.yaml --engine vllm
```

或者在仓库内使用原有脚本方式：

```bash
python run_benchmark.py --model <MODEL_PATH> --tasks tasks.yaml --engine vllm
```

更多参数说明与示例命令，请参考仓库内的：

- `inference_guide.md`：推理/评测使用指南（中文）
- `docs/benchmarks.md`：四个 benchmark 的说明与配置示例

## 数据与结果目录约定

统一的数据输出结构如下（以模型名 `bagel_zebra` 为例）：

- 细粒度输出（逐样本）：
  - `data/outputs/bagel_zebra/<benchmark>/<task>.jsonl`
  - 例如：`data/outputs/bagel_zebra/spatial_consistency/camera_pose.jsonl`
- 汇总结果（易于查看）：
  - `data/results/bagel_zebra/<benchmark>.json`
  - 例如：`data/results/bagel_zebra/spatial_consistency.json`

汇总 JSON 只包含任务级、benchmark 级的指标与得分，不再展开每个样本的详细结果。样本级信息统一保存在 `data/outputs/...` 下，便于后续做错题分析 / case study。

## 依赖与环境建议

本工具集的核心逻辑依赖较少，仅在 `pyproject.toml` 中声明了一些通用依赖：

- `tqdm`：进度条
- `PyYAML`：解析 `tasks.yaml`
- `Pillow`：基本图像读写

与具体推理引擎强绑定的重依赖不强制写进核心依赖，而是由用户根据自己的环境选择安装：

- **vLLM 引擎（推荐通用后端）**
  - 需要单独安装 `vllm` 以及对应的 CUDA / 驱动环境：
  - 参考 vLLM 官方文档进行安装，然后在 CLI 中使用 `--engine vllm`。
- **Bagel 引擎（Bagel-Zebra-CoT 专用）**
  - 需要在同一环境中安装 Bagel 官方仓库及其依赖（`torch`、`accelerate` 等）。
  - 官方仓库：`https://github.com/ByteDance-Seed/Bagel`
  - 建议按照官方 README 配置好 Bagel 环境后，再在同一环境中 `pip install -e .` 本工具集，并在 CLI 中使用 `--engine bagel`。

整体建议是：

- 统一用一个 Conda / venv 环境，先根据需要安装好 **模型推理相关依赖**（如 vLLM 或 Bagel 官方 requirements），再安装本工具集；
- 本仓库不再维护一个全量的 `requirements.txt`，避免把所有可能的重依赖强制绑在一起，而是：
  - 通过 `pyproject.toml` 提供最小的通用依赖；
  - 在 README 和 `inference_guide.md` 中说明不同推理后端的额外依赖和官方安装方式。

如果你有更细粒度的环境管理需求（例如单独为 vLLM / Bagel 建不同环境），推荐：

- 为每种推理后端单独建 Conda 环境；
- 在对应环境中安装该后端的官方 requirements，再以 `pip install -e .` 安装本工具集；
- 通过 `--engine` 参数切换不同环境下的使用方式。




# 不同数据集格式
- question: 问题
- gt_answer: 标准答案
- images: 图片


- MMSI-Bench:
  - question: question
  - gt_answer: gt_answer
  - images: images
- MindCube:
  - question: question
  - gt_answer: gt_answer
  - images: images
- CrossPoint:
  - question: question
  - gt_answer: gt_answer
  - images: images
- Spatial-Consistency-Bench
  - question: question
  - gt_answer: gt_answer
  - images: images
- zebra-cot:
  - question: Question
  - gt_answer: Final Answer
  - images: problem_image_x (不是列表！而是分散在顶层的键)