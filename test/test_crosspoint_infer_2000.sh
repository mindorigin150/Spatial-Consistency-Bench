#!/bin/bash
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# bash test_single_sample.sh
# 使用 Bagel 模型对单条或少量数据进行推理测试

# 设置路径变量
MODEL_PATH=/scratch/by2593/Spatial-Consistency-Bench/models/bagel_co3d_v4_2000
IMAGE_DIR=/scratch/by2593/Spatial-Consistency-Bench/CrossPoint/data/images

# 基本推理（不启用 CoT）
# python infer.py \
#   --model_path $CHECKPOINT \
#   --base_model_path $BASE_MODEL \
#   --input_file example_single_test.jsonl \
#   --image_base_dir $IMAGE_DIR \
#   --output_file my_predictions.jsonl \
#   --num_gpus 1

# 启用 CoT 推理（包含思维链和中间图像生成）
python infer.py \
  --model_path $MODEL_PATH \
  --input_file /scratch/by2593/Spatial-Consistency-Bench/CrossPoint/data/crosspoint_minibatch.jsonl \
  --image_base_dir $IMAGE_DIR \
  --output_file data/outputs/bagel_co3d_v4_2000/crosspoint_minibatch/output.jsonl \
  --output_dir data/outputs/bagel_co3d_v4_2000/crosspoint_minibatch/ \
  --enable_cot \
  --max_cot_iterations 8 \
  --save_cot_artifacts \
  --num_gpus 1

# 更多参数选项：
# --text_temperature 0.3       # 文本生成温度
# --cfg_text_scale 4.0         # 文本 CFG scale
# --cfg_img_scale 2.0          # 图像 CFG scale
# --num_timesteps 50           # 扩散步数
# --seed 42                    # 随机种子
# --quiet                      # 静默模式，只输出摘要
