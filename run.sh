python run_benchmark.py \
    --model "/run/determined/NAS1/public/HuggingFace/Qwen/Qwen3-VL-4B-Instruct" \
    --tasks "tasks.yaml" \
    --results-dir "results" \
    --mode "raw_qa" \
    --batch-size "64" \
    --temperature 0.0 \
    --max-tokens 4096 \
    --tensor-parallel-size 1