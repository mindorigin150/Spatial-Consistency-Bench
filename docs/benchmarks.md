# 多基准任务（Benchmarks）使用总览

本仓库当前支持至少四个空间推理相关的 benchmark，通过统一入口 `run_benchmark.py` 进行评测：

- Spatial-Consistency-Bench
- MindCube
- MMSI-Bench
- CrossPoint

本文件简要说明：

- 每个 benchmark 的定位；
- 在 `tasks.yaml` / CLI 中使用的 `benchmark` 名称；
- 典型的运行命令与输出位置。

> 说明：具体的任务列表、数据路径等，请以你本地的 `tasks.yaml` 为准；本文件主要帮助理解整体结构和命名。

---

## 1. 统一概念与目录结构

- 所有 benchmark 的原始数据，都会先被各自的 adapter 转成统一 JSONL 格式；
- 推理引擎（vLLM / Bagel 等）在统一 JSONL 上做推理；
- 评估模块在统一 JSONL 输出上计算指标。

统一输出目录结构（按模型名和 benchmark 组织）：

- 细粒度输出（输入与预测，便于 case study）：
  - `data/outputs/<model_name>/<benchmark>/<task>_inputs.jsonl`
  - `data/outputs/<model_name>/<benchmark>/<task>.jsonl`
- 汇总结果（每个 benchmark 的聚合指标，便于快速查看）：
  - `data/results/<model_name>/<benchmark>.json`

其中 `<benchmark>` 字段是适配器注册时使用的名称，也是在 `tasks.yaml` 和 CLI 的 `--benchmark-filter` 中使用的字符串。

---

## 2. Spatial-Consistency-Bench

- **定位**：多视角 / 多帧场景下的空间一致性与推理能力评估，当前仓库原始功能。
- **benchmark 名称**：`spatial_consistency`
- **典型任务**：相机位姿判断、视角一致性、多帧几何关系等。
- **适配器实现**：`benchmarks/spatial_consistency.py`

在 `tasks.yaml` 中，Spatial-Consistency 相关任务通常类似：

```yaml
- name: camera_pose
  benchmark: spatial_consistency
  test_files:
    - path/to/jsonl
  image_root: path/to/images
  eval_type: choice
  question_field: question
  gt_field: gt_answer
```

典型运行方式：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter spatial_consistency
```

输出：

- `data/outputs/<model_name>/spatial_consistency/*.jsonl`
- `data/results/<model_name>/spatial_consistency.json`

---

## 3. MindCube

- **定位**：关注立体物体在空间中的旋转、组合、嵌套等认知能力，强调“心智旋转 / 心理立方体”类推理。
- **benchmark 名称**：`mindcube`
- **典型任务**：旋转判断、方块组合、在/之间/环绕等空间关系。
- **适配器实现**：`benchmarks/mindcube.py`

在 `tasks.yaml` 中，MindCube 相关任务可能类似：

```yaml
- name: mindcube_example
  benchmark: mindcube
  input_path: MindCube/path/to/jsonl
  image_root: MindCube/path/to/images
  eval_type: choice
  question_field: question
  gt_field: gt_answer
```

典型运行方式：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter mindcube
```

评估层目前至少提供基于选项的简单准确率度量，具体 metric 字段可在生成的：

- `data/results/<model_name>/mindcube.json`

中查看。

---

## 4. MMSI-Bench

- **定位**：多图多模态空间智能评估（Multi-Image Spatial Intelligence），强调在多张图片之间进行综合推理。
- **benchmark 名称**：`mmsi_bench`
- **典型任务**：多图配对、多图排序、多图属性对比等。
- **适配器实现**：`benchmarks/mmsi_bench.py`

在 `tasks.yaml` 中，MMSI-Bench 相关任务可能类似：

```yaml
- name: mmsi_example
  benchmark: mmsi_bench
  input_path: MMSI-Bench/path/to/jsonl_or_parquet
  image_root: MMSI-Bench/path/to/images
  eval_type: choice
  question_field: question
  gt_field: gt_answer
```

典型运行方式：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter mmsi_bench
```

同样，聚合指标会写入：

- `data/results/<model_name>/mmsi_bench.json`

内部的 `metrics` 字段可能包含总样本数、正确数、准确率等。

---

## 5. CrossPoint

- **定位**：跨视角点对应与几何一致性评估，考察模型在多视角下定位同一物体或点的能力。
- **benchmark 名称**：`crosspoint`
- **典型任务**：在多张视角图片之间找到同一空间点、判断选项是否对应正确位置等。
- **适配器实现**：`benchmarks/crosspoint.py`

在 `tasks.yaml` 中，CrossPoint 相关任务可能类似：

```yaml
- name: crosspoint_example
  benchmark: crosspoint
  input_path: CrossPoint/path/to/jsonl
  image_root: CrossPoint/path/to/images
  eval_type: choice  # 或带坐标的复合评估
  question_field: question
  gt_field: gt_answer
```

典型运行方式：

```bash
python run_benchmark.py \
  --model /path/to/model \
  --engine vllm \
  --tasks tasks.yaml \
  --benchmark-filter crosspoint
```

聚合结果写入：

- `data/results/<model_name>/crosspoint.json`

其中 `metrics` 目前至少包含按选项的准确率；如果后续接入更细粒度的坐标指标，也会在该字段中扩展。

---

## 6. 如何扩展新的 benchmark

如果你希望在当前框架下新增一个新的 benchmark，大致需要：

1. 在 `benchmarks/` 下新增一个模块（例如 `my_bench.py`），并在其中：
   - 实现一个 `prepare_inputs(task_cfg, output_jsonl)` 函数，用于把原始数据转成统一 JSONL；
   - 实现一个 `evaluate_outputs(task_cfg, predictions_jsonl, summary_dict)` 函数，用于在预测 JSONL 上计算指标；
   - 构造一个 `BenchmarkAdapter` 实例，并通过 `register_adapter("my_bench", adapter)` 注册。
2. 在 `tasks.yaml` 中为这个 benchmark 加入任务配置，设置 `benchmark: my_bench`。
3. 通过 CLI：

   ```bash
   python run_benchmark.py \
     --model /path/to/model \
     --engine vllm \
     --tasks tasks.yaml \
     --benchmark-filter my_bench
   ```

更多细节可以参考当前已有的四个 adapter 实现，以及 `docs/development_codex.md` 中的设计说明。 
