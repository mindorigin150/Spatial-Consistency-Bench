# benchmark/report.py
import os
import json
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--mode", type=str, default="raw_qa")
    args = ap.parse_args()

    path = os.path.join(args.results_dir, args.model_name, f"summary_{args.mode}.json")
    if not os.path.exists(path):
        print(f"Not found: {path}")
        return
    with open(path, "r") as f:
        summary = json.load(f)

    print("Task,Total,Correct,Accuracy")
    for task, m in summary.items():
        print(f"{task},{m.get('total',0)},{m.get('correct',0)},{m.get('accuracy',0):.4f}")

if __name__ == "__main__":
    main()
