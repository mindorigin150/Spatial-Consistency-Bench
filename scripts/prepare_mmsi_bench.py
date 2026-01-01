import argparse
import base64
import json
import os
from typing import List, Sequence

import pandas as pd
from tqdm import tqdm


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def decode_image_bytes(image_bytes: bytes, output_path: str) -> None:
    ensure_dir(os.path.dirname(output_path))
    with open(output_path, "wb") as file:
        file.write(image_bytes)


def decode_image_base64(b64_str: str, output_path: str) -> None:
    ensure_dir(os.path.dirname(output_path))
    data = base64.b64decode(b64_str)
    with open(output_path, "wb") as file:
        file.write(data)


def dump_parquet_sample_images(
    row: pd.Series, image_root: str, sample_id: str
) -> List[str]:
    """
    按 MMSI-Bench 官方 README 的方式，从 Parquet 中解码图片：

    df = pd.read_parquet('MMSI_Bench.parquet')
    images = row['images']
    for n, img_data in enumerate(images):
        with open(image_path, \"wb\") as f:
            f.write(img_data)
    """
    images = row.get("images", None)
    if images is None:
        return []

    relative_paths: List[str] = []
    for index, img_data in enumerate(images):
        if img_data is None:
            continue

        filename = f"{sample_id}_{index}.jpg"
        output_path = os.path.join(image_root, filename)
        # 与官方示例保持一致：直接把 img_data 作为二进制写入文件
        decode_image_bytes(img_data, output_path)
        relative_paths.append(filename)
    return relative_paths


def dump_tsv_sample_images(
    row: pd.Series, image_root: str, sample_id: str
) -> List[str]:
    """
    处理 MMSI_Bench.tsv 中的图片字段。
    参考 MMSI-Bench 官方实现的逻辑：
    - 优先使用 image_path（若已存在路径）；
    - 否则使用 image 列（base64 或 JSON list of base64）。
    """
    # 若已经有 image_path 字段，则直接返回其内容（视为相对路径）
    if "image_path" in row and isinstance(row["image_path"], str) and row["image_path"]:
        return [row["image_path"]]

    img_field = row.get("image", None)
    if img_field is None:
        return []

    # pandas 读入后可能是字符串或其他类型，这里统一成字符串再处理
    if not isinstance(img_field, str):
        img_field = str(img_field)

    relative_paths: List[str] = []

    # 多图：image 字段是 JSON 数组字符串
    if img_field.startswith("[") and img_field.endswith("]"):
        try:
            image_list = json.loads(img_field)
        except json.JSONDecodeError:
            image_list = [img_field]
    else:
        image_list = [img_field]

    for index, b64 in enumerate(image_list):
        if b64 in (None, "", "nan"):
            continue
        filename = f"{sample_id}_{index}.jpg"
        output_path = os.path.join(image_root, filename)
        decode_image_base64(b64, output_path)
        relative_paths.append(filename)

    return relative_paths


def convert_mmsi_bench(
    source_path: str,
    output_jsonl: str,
    image_root: str,
) -> None:
    ext = os.path.splitext(source_path)[1].lower()
    ensure_dir(os.path.dirname(output_jsonl))
    ensure_dir(image_root)

    if ext == ".parquet":
        data_frame = pd.read_parquet(source_path)
        is_parquet = True
    elif ext in {".tsv", ".csv"}:
        # 官方文件名为 MMSI_bench.tsv
        sep = "\t" if ext == ".tsv" else ","
        data_frame = pd.read_csv(source_path, sep=sep)
        is_parquet = False
    else:
        raise ValueError(f"Unsupported source extension: {ext}")

    with open(output_jsonl, "w", encoding="utf-8") as writer:
        for _, row in tqdm(data_frame.iterrows(), total=len(data_frame), desc="Converting MMSI-Bench"):
            # 统一样本 id
            if "id" in row and not pd.isna(row["id"]):
                sample_id = str(row["id"])
            elif "index" in row and not pd.isna(row["index"]):
                sample_id = str(row["index"])
            else:
                sample_id = str(row.name)

            if is_parquet:
                image_paths = dump_parquet_sample_images(row, image_root, sample_id)
            else:
                image_paths = dump_tsv_sample_images(row, image_root, sample_id)

            question = row.get("question", "")
            answer = row.get("answer", None)

            record = {}
            for column in data_frame.columns:
                # 原始图片字段与原始 answer 字段不直接透传
                if column in {"images", "image", "answer"}:
                    continue
                value = row.get(column)
                if isinstance(value, (pd.Series,)):
                    value = value.to_dict()
                record[column] = value

            record["id"] = sample_id
            record["question"] = str(question)
            if answer is not None and not (isinstance(answer, float) and pd.isna(answer)):
                record["gt_answer"] = str(answer).strip()
            record["images"] = image_paths

            writer.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "将 MMSI-Bench 的原始数据（MMSI_Bench.parquet 或 MMSI_bench.tsv）"
            "转换为当前 eval toolkit 使用的统一 JSONL + 图片目录。"
        )
    )
    parser.add_argument(
        "--source",
        type=str,
        required=False,
        default="MMSI-Bench/data/MMSI_Bench.parquet",
        help="原始数据路径，可以是 .parquet 或 .tsv（默认：MMSI-Bench/data/MMSI_Bench.parquet）。",
    )
    parser.add_argument(
        "--output-jsonl",
        type=str,
        required=False,
        default="data/benchmarks/mmsi_bench/MMSI_Bench.jsonl",
        help="输出的 JSONL 文件路径（默认：data/benchmarks/mmsi_bench/MMSI_Bench.jsonl）。",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        required=False,
        default="data/benchmarks/mmsi_bench/images",
        help="图片输出根目录（默认：data/benchmarks/mmsi_bench/images）。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_mmsi_bench(
        source_path=args.source,
        output_jsonl=args.output_jsonl,
        image_root=args.image_root,
    )


if __name__ == "__main__":
    main()
