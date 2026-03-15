#!/usr/bin/env bash
# 用法：bash scripts/bash_scripts/run_bench.sh <model_path> [model_config]
# 示例：bash scripts/bash_scripts/run_bench.sh models/BAGEL-7B-MoT
#        bash scripts/bash_scripts/run_bench.sh models/bagel_co3d_v8_3000 config/model/temperature/bagel_0_easi.yaml

MODEL=${1:?'请传入模型路径，例如 models/BAGEL-7B-MoT'}
MODEL_CONFIG=${2:-config/model/temperature/bagel_0.yaml}

run() {
    echo ">>> $*"
    python run_benchmark.py --model "$MODEL" --model-config "$MODEL_CONFIG" --tasks "$1"
}

run config/mindcube/tasks_mindcube_tinybench_qa_easi.yaml
run config/mmsi/tasks_mmsi_qa.yaml
run config/crosspoint/tasks_crosspoint_relative_1_qa.yaml
