# Bagel / vLLM 批量推理与统一评估使用指南

本指南说明：

- 如何使用 `run_benchmark.py` 在四个 benchmark 上跑 Bagel / vLLM 等模型；
- 以及在什么情况下使用原始的 `infer.py` 脚本更加合适。

---

## 1. 统一评估入口：`run_benchmark.py`

### 1.1 基本概念

统一入口的核心思想：

- 所有 benchmark 的原始数据，先通过对应的 **benchmark adapter** 转成统一 JSONL 格式；
- 统一的推理引擎（vLLM / Bagel 等）读取 JSONL 做多模态推理；
- 统一的评估接口读取模型输出 JSONL，计算指标；
- 所有细粒度结果写到 `data/outputs/`，所有汇总指标写到 `data/results/`。

目录约定（按模型名和 benchmark 组织）：

- 细粒度输出（每条样本 / 每个任务的输入与预测）：
  - `data/outputs/<model_name>/<benchmark>/<task>.jsonl`
  - 同一个任务通常会有：
    - `{task}_inputs.jsonl`：适配器生成的标准化输入；
    - `{task}.jsonl`：推理后的预测结果（含 `full_output` / `predicted_answer` 等）。
- 汇总结果（每个 benchmark 的整体指标）：
  - `data/results/<model_name>/<benchmark>.json`
  - 只包含任务级指标和整体得分，不再展开每个样本，便于快速查看。

### 1.2 常用参数

`run_benchmark.py` 的关键参数：

- 模型与引擎：
  - `--model`: 模型路径或名称（例如 HuggingFace 路径、本地权重路径）；
  - `--engine`: 推理引擎类型，当前支持：
    - `vllm`: 通用 vLLM 引擎；
    - `bagel`: 基于本仓库的 `infer.py` 封装的 Bagel 引擎。
- 任务与数据：
  - `--tasks`: 任务配置文件（默认 `tasks.yaml`）；
  - `--benchmark-filter`: 只跑某些 benchmark，逗号分隔，如 `spatial_consistency,mindcube`；
  - `--task-filter`: 用任务名子串筛选任务，如 `camera_pose,depth`；
  - `--data-root`: 为 `tasks.yaml` 中的相对路径统一加前缀，方便把数据放在任意目录。
- 输出目录：
  - `--outputs-dir`: 细粒度输出目录根，默认 `data/outputs`；
  - `--results-dir`: 汇总结果目录根，默认 `data/results`。
- 推理相关（vLLM 主要使用）：
  - `--mode`: 推理模式，当前主要有 `qa` / `text_cot` / `interleaved_cot`，默认从 `tasks.yaml` 的 `defaults.mode` 读取；
  - `--batch-size`: 批大小；
  - `--temperature`: 采样温度；
  - `--max-tokens`: 最大生成 token 数；
  - `--tensor-parallel-size`: vLLM 的 GPU 并行数；
  - `--force`: 若指定，则忽略已有预测文件，强制重新推理。

---

## 2. 在四个 benchmark 上跑统一评估

下面示例命令假设：

- 你已经根据实际数据路径，适当修改了 `tasks.yaml` 中的路径字段；
- 或者在命令行中通过 `--data-root` 指定了一个数据根目录。

### 2.1 Spatial-Consistency-Bench + vLLM

```bash
python run_benchmark.py \
  --model /path/to/vllm-model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter spatial_consistency
```

运行结束后，可以在：

- `data/outputs/<model_name>/spatial_consistency/` 下找到每个任务的输入与预测 JSONL；
- `data/results/<model_name>/spatial_consistency.json` 中查看该 benchmark 的各任务指标与整体分数。

### 2.2 Spatial-Consistency-Bench + Bagel

如果希望用 Bagel-Zebra-CoT 之类的模型跑同样的任务：

```bash
python run_benchmark.py \
  --model /path/to/bagel_model_dir \
  --engine bagel \
  --tasks tasks.yaml \
  --benchmark-filter spatial_consistency

python run_benchmark.py \
  --model /scratch/by2593/Bagel-Zebra-CoT-SpaConp/results/checkpoints_co3d_v3/0002400 \
  --engine bagel \
  --tasks /scratch/by2593/Spatial-Consistency-Bench/config/mindcube/co3d_v3_mindcube_rawqa.yaml \
  --benchmark-filter spatial_consistency
```

此时：

- `run_benchmark.py` 会调用 `engines.py` 中的 Bagel 引擎；
- Bagel 引擎内部复用 `infer.py` 的核心逻辑，保证输出字段仍然符合统一 JSONL schema；
- 评估与结果目录结构与 vLLM 完全一致。

### 2.3 MindCube / MMSI-Bench / CrossPoint

对其他三个 benchmark 的使用方式类似，只需在 `--benchmark-filter` 中切换名称：

```bash
# MindCube
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter mindcube

# MMSI-Bench
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter mmsi_bench

# CrossPoint
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter crosspoint
```

目前每个 benchmark 的适配器会：

- 根据 `tasks.yaml` 的配置读取原始数据，转换成统一 JSONL；
- 在预测结果 JSONL 上计算至少一个主指标（如准确率），写入对应的 `<benchmark>.json` 汇总文件；
- 不同 benchmark 的内部 `metrics` 字段可能不同，但外层结构统一。

你也可以通过 `--task-filter` 进一步只跑部分任务，例如：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter spatial_consistency \
  --task-filter camera_pose,depth
```

---

## 3. 何时使用 `infer.py`（Bagel 原始脚本）

统一 eval toolkit 主要面向「多 benchmark 对比评估」。但在一些场景下，你可能仍然希望直接用 Bagel 自带的 `infer.py`：

- 只想在一个自定义 JSONL 数据集上快速跑 Bagel 模型；
- 暂时不关心和其他 benchmark 的统一评估，只要拿到预测结果；
- 希望自由控制 Bagel 的底层推理超参，而不通过统一引擎封装。

### 3.1 快速上手示例

```bash
python infer.py \
  --model_path /path/to/bagel_model_dir \
  --input_file data/test_samples.jsonl \
  --image_base_dir /path/to/images \
  --output_file results/predictions.jsonl
```

### 3.2 输入数据格式（JSONL）

`infer.py` 期望的输入文件为 JSONL，每行是一个样本，例如：

```json
{
  "id": "sample_001",
  "question": "Based on these four images...",
  "images": [
    "path/to/image1.jpg",
    "path/to/image2.jpg",
    "path/to/image3.jpg",
    "path/to/image4.jpg"
  ],
  "gt_answer": "C",
  "category": ["spatial", "reasoning"],
  "type": "multi_frame"
}
```

关键字段说明：

- `question`（或 `input_prompt`）：输入给模型的问题文本；
- `images`：图片相对路径列表（相对于 `--image_base_dir`）；
- `id`：样本唯一标识；
- `gt_answer`：可选，用于后续评估。

### 3.3 输出格式

`infer.py` 的输出也是 JSONL，每行大致包含：

```json
{
  "id": "sample_001",
  "question": "Based on these four images...",
  "gt_answer": "C",
  "success": true,
  "error": null,
  "predicted_answer": "C. Light purple sofa",
  "full_output": "<answer>C. Light purple sofa</answer>"
}
```

字段含义：

- `success` / `error`：推理是否成功及错误信息；
- `full_output`：模型原始输出；
- `predicted_answer`：从原始输出中解析出的最终答案；
- 这些字段的结构与统一 eval toolkit 中使用的内部 JSONL schema 保持兼容。

### 3.4 常用参数（简要）

- 核心路径参数：
  - `--model_path`: Bagel 模型目录；
  - `--input_file`: 输入 JSONL；
  - `--output_file`: 输出 JSONL；
  - `--image_base_dir`: 图片根目录。
- 资源相关：
  - `--num_gpus`: 使用 GPU 数量；
  - `--max_mem_per_gpu`: 每块 GPU 上的显存上限。
- 推理相关（仅列举部分）：
  - `--text_temperature`、`--cfg_text_scale`、`--cfg_img_scale` 等。

更详细的参数列表可以通过：

```bash
python infer.py --help
```

来查看。

---

## 4. 答案解析行为（Answer Extraction）

无论是通过 `run_benchmark.py` 调 vLLM / Bagel，还是直接调用 `infer.py`，最终都会使用统一的答案解析逻辑（在 `utils.py` 中）：

1. 优先从 `<answer>...</answer>` 标签中抽取：

   ```text
   <answer>C. Light purple sofa</answer>
   ```

2. 若没有标签，则尝试匹配 `"Final Answer:"` 模式：

   ```text
   Final Answer: C. Light purple sofa
   ```

3. 若都没有，则退化为取输出中最后一行的非空文本。

解析结果会写入 `predicted_answer` 字段，后续各个 benchmark 的适配器会根据各自规则（例如只看选项字母 A/B/C/D）进一步处理。

---

## 5. 推荐使用方式小结

- 如果你要在 **Spatial-Consistency-Bench / MindCube / MMSI-Bench / CrossPoint** 上做统一评测，推荐：
  - 使用 `run_benchmark.py`；
  - 通过 `--engine` 在 vLLM 与 Bagel 之间切换；
  - 在 `data/outputs` 查看细粒度结果，在 `data/results` 查看整体表现。
- 如果你只想用 Bagel 在某个自定义数据上快速跑一遍，且暂时不需要纳入统一评估框架：
  - 可以直接使用 `infer.py`，按本文件第 3 节的例子操作即可。

后续如果你希望扩展新的 benchmark 或引擎，可以参考 `benchmarks/` 与 `engines.py` 中的已有实现。 
