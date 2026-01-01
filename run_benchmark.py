# benchmark/run_benchmark.py
import argparse
import json
import os

from vllm import LLM

from engines import run_inference
from utils import discover_input_files, ensure_dir
from evaluate import evaluate_choice_multi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tasks", type=str, default="tasks.yaml")
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--mode", type=str, choices=["ffr", "raw_qa"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import yaml
    with open(args.tasks, "r") as f:
        cfg = yaml.safe_load(f)

    defaults = cfg.get("defaults", {})
    tasks = cfg.get("tasks", [])
    mode = args.mode or defaults.get("mode", "raw_qa")

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=65536,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        mm_processor_cache_gb=0,
        enforce_eager=True,
        # compilation_config={"level": 0, "use_inductor": False, "use_cudagraph": False},
    )
    model_config = {
        "llm": llm,
        "model": args.model,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    model_name = args.model.strip("/").split("/")[-1]

    summary = {}

    for t in tasks:
        name = t["name"]
        input_files = discover_input_files(t)
        image_root = t.get("image_root", defaults.get("image_root"))
        eval_type = t.get("eval_type", "choice")
        question_field = t.get("question_field", "question")
        gt_field = t.get("gt_field", "gt_answer")

        raw_dir = os.path.join(args.results_dir, model_name, "raw")
        metrics_dir = os.path.join(args.results_dir, model_name, "metrics")
        ensure_dir(raw_dir); ensure_dir(metrics_dir)

        # 逐文件推理，生成多个 raw 部分文件
        raw_parts = []
        for idx, qfile in enumerate(input_files):
            base = os.path.splitext(os.path.basename(qfile))[0]
            raw_out = os.path.join(raw_dir, f"{name}_{mode}_{idx:02d}_{base}.jsonl")
            raw_parts.append(raw_out)
            if not os.path.exists(raw_out) or args.force:
                print(f"[Run] {name} part {idx}: {qfile}")
                run_inference(
                    engine="vllm",
                    model_config=model_config,
                    input_jsonl=qfile,
                    output_jsonl=raw_out,
                    mode=mode,
                    image_root=image_root,
                    extra_args={
                        "question_field": question_field,
                    },
                )
            else:
                print(f"[Skip] exists: {raw_out}")

        # 聚合评测
        print(f"[Eval] {name} (parts={len(raw_parts)})")
        if eval_type == "choice":
            metrics = evaluate_choice_multi(raw_parts, gt_field=gt_field, question_field=question_field)
        else:
            metrics = evaluate_choice_multi(raw_parts, gt_field=gt_field, question_field=question_field)

        metrics_out = os.path.join(metrics_dir, f"{name}_{mode}.json")
        with open(metrics_out, "w") as mf:
            json.dump(metrics, mf, indent=2, ensure_ascii=False)

        summary[name] = metrics

    summary_out = os.path.join(args.results_dir, model_name, f"summary_{mode}.json")
    with open(summary_out, "w") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print(f"Summary -> {summary_out}")

if __name__ == "__main__":
    main()
