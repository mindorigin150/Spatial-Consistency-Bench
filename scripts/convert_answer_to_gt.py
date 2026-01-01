#!/usr/bin/env python3
"""
Utility script to align JSONL files to the unified schema by
moving the ground-truth field from `answer` to `gt_answer`.

Typical usage (CrossPoint-Bench example):

  python scripts/convert_answer_to_gt.py \
      --input CrossPoint/data/CrossPoint-Bench/CrossPoint-Bench.jsonl

By default this rewrites the input file in-place. Use --output to
write to a new file instead, and --keep-answer to preserve the
original `answer` field.
"""

import argparse
import json
from typing import Any, Dict


def convert_record(
    record: Dict[str, Any],
    keep_answer: bool = False,
) -> Dict[str, Any]:
    """Convert a single JSON object in-place style and return it."""
    if "answer" in record and "gt_answer" not in record:
        record["gt_answer"] = record["answer"]
        if not keep_answer:
            # For unified schema we typically want `gt_answer` only.
            record.pop("answer", None)
    return record


def convert_file(
    input_path: str,
    output_path: str,
    keep_answer: bool = False,
) -> None:
    """Convert all lines in a JSONL file."""
    converted_lines = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj = convert_record(obj, keep_answer=keep_answer)
            converted_lines.append(json.dumps(obj, ensure_ascii=False))

    with open(output_path, "w", encoding="utf-8") as f:
        for line in converted_lines:
            f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Convert JSONL files by moving ground-truth from "
            "`answer` to `gt_answer`."
        )
    )
    ap.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input JSONL path.",
    )
    ap.add_argument(
        "--output",
        "-o",
        default=None,
        help=(
            "Output JSONL path. If omitted, the input file is "
            "overwritten in-place."
        ),
    )
    ap.add_argument(
        "--keep-answer",
        action="store_true",
        help="Keep the original `answer` field instead of removing it.",
    )

    args = ap.parse_args()
    input_path: str = args.input
    output_path: str = args.output or args.input

    convert_file(
        input_path=input_path,
        output_path=output_path,
        keep_answer=bool(args.keep_answer),
    )


if __name__ == "__main__":
    main()

