"""通用工具函数（IO、答案解析、图片收集等）。"""

import glob
import json
import os
import re
from typing import Dict, Iterable, List, Optional

from PIL import Image

ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*(.*?)(?:\n|$)", re.IGNORECASE)
# 选项行：支持 `A. foo` / `A) foo` / `A: foo` / `A：foo`
OPT_LINE_RE = re.compile(r"^\s*([A-Z])\s*[\.\):：]\s*(.+?)\s*$")
IMG_KEY_RE = re.compile(r"^image_(\d+)$")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, records: Iterable[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_jsonl(path: str, records: Iterable[Dict]) -> None:
    """与 write_jsonl 等价的别名，便于在文档与代码中使用更直观的命名。"""
    write_jsonl(path, records)


def parse_answer(text: Optional[str]) -> str:
    """统一的答案解析逻辑。

    优先级：
    1) <answer>...</answer> 标签
    2) 'Final Answer: ...' 形式
    3) 否则返回最后一行非空文本
    """
    if not text:
        return ""
    text = str(text)

    m = ANSWER_TAG_RE.search(text)
    if m:
        return m.group(1).strip()

    m = FINAL_ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return text.strip()


def extract_answer(text: Optional[str]) -> str:
    """向后兼容的封装，供现有评估/推理代码使用。"""
    return parse_answer(text)


def parse_options_from_question(question: Optional[str]) -> Dict[str, str]:
    """从问题文本中解析多选题选项映射（A/B/C/D -> 文本）。"""
    opts: Dict[str, str] = {}
    if not question:
        return opts
    text = str(question)

    # 逐行解析：典型格式如
    # A. foo
    # B) bar
    # C: baz
    for line in text.splitlines():
        m = OPT_LINE_RE.match(line)
        if m:
            key = m.group(1).upper()
            value = m.group(2).strip()
            if key and value:
                opts[key] = value

    # 若逐行未解析出选项，则兼容一行内写法：
    # "... Options: A: foo, B: bar, C: baz, D: qux"
    if not opts:
        # 捕获从 "Options:" 之后到文本结束的部分
        m = re.search(r"Options?:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if m:
            tail = m.group(1).strip()
            # 使用正则在整段文本中依次提取
            # 形如 "A: ...", "B. ...", "C) ..." 的选项，
            # 每个选项的内容一直延伸到下一个选项字母或文本结束。
            pattern = re.compile(
                r"([A-Za-z])\s*[\.\):：]\s*(.*?)(?=(?:[A-Za-z]\s*[\.\):：])|\Z)",
                re.DOTALL,
            )
            for m_opt in pattern.finditer(tail):
                key = m_opt.group(1).upper()
                value = m_opt.group(2).strip(" \n\t.,;")
                if key and value:
                    opts[key] = value

    # 第三种兼容：选项内联在问题末尾，无 "Options:" 前缀，例如
    # "... what is behind me? A. Wooden dining table B. Brown curtains C. TV D. Sofa"
    # 策略：从文本中找到第一个 "A." 位置开始，用同一正则提取连续选项，
    # 并要求至少解析出两个以上才视为有效（避免误匹配普通文本中的 "A."）。
    if not opts:
        inline_start = re.search(r"(?:^|\s)A\s*[\.\):：]\s*", text)
        if inline_start:
            tail = text[inline_start.start():]
            pattern = re.compile(
                r"([A-Za-z])\s*[\.\):：]\s*(.*?)(?=(?:\s[A-Za-z]\s*[\.\):：])|\Z)",
                re.DOTALL,
            )
            inline_opts: Dict[str, str] = {}
            for m_opt in pattern.finditer(tail):
                key = m_opt.group(1).upper()
                value = m_opt.group(2).strip(" \n\t.,;")
                if key and value:
                    inline_opts[key] = value
            if len(inline_opts) >= 2:
                opts = inline_opts

    return opts


def norm_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def guess_letter_from_pred(
    prediction: Optional[str],
    options_map: Optional[Dict[str, str]],
) -> str:
    """从模型输出文本中尽量猜测出选项字母（A/B/C/D）。"""
    if not prediction:
        return ""
    prediction = prediction.strip()
    if len(prediction) == 1 and prediction.isalpha():
        return prediction.upper()
    # 开头为 `A.` / `A)` / `A:` / `A：` 等
    m = re.match(r"^\s*([A-Za-z])\s*[\.\):：]", prediction)
    if m:
        return m.group(1).upper()
    # "Point A", "Option B", "Answer C" 等常见格式
    m = re.match(r"^\s*(?:point|option|answer|choice)\s+([A-Za-z])\b", prediction, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    prediction_norm = norm_text(prediction)
    if options_map:
        normalized_options = {
            key: norm_text(value) for key, value in options_map.items()
        }
        for key, value in normalized_options.items():
            if prediction_norm == value:
                return key
        for key, value in normalized_options.items():
            if value and value in prediction_norm:
                return key
    return ""


def discover_input_files(task_cfg: Dict) -> List[str]:
    """返回该 task 的输入文件列表（按优先级）。"""
    if "test_files" in task_cfg:
        files = list(task_cfg["test_files"])
        return sorted(files)
    if "file_root" in task_cfg:
        root = task_cfg["file_root"]
        pattern = task_cfg.get("pattern", "*.jsonl")
        files = glob.glob(os.path.join(root, pattern))
        return sorted(files)
    if "test_file" in task_cfg:
        return [task_cfg["test_file"]]
    raise ValueError(
        "No input specified. Please set 'test_files' or 'file_root(+pattern)' or 'test_file'."
    )


def resolve_paths(paths: List[str], image_root: Optional[str] = None) -> List[str]:
    """将相对路径列表解析为绝对路径（结合 image_root）。"""
    resolved: List[str] = []
    for path in paths:
        if os.path.isabs(path):
            resolved.append(path)
        else:
            resolved.append(os.path.join(image_root, path) if image_root else path)
    return resolved


def collect_images_from_item(item: Dict) -> List[str]:
    """从记录中提取图片路径列表。"""
    if "images" in item and isinstance(item["images"], list):
        return list(item["images"])
    pairs = []
    for key, value in item.items():
        match = IMG_KEY_RE.match(key)
        if match and isinstance(value, str) and value:
            idx = int(match.group(1))
            pairs.append((idx, value))
    pairs.sort(key=lambda x: x[0])
    return [v for _, v in pairs]


def load_image_safe(path: str) -> Optional[Image.Image]:
    """安全地加载图片，失败时返回 None 并打印错误。"""
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        print(f"Image load error: {path} ({exc})")
        return None


def build_task_output_path(
    outputs_root: str,
    model_name: str,
    benchmark: str,
    task_name: str,
) -> str:
    """构造统一数据目录中，单个 task 的预测输出路径。"""
    return os.path.join(outputs_root, model_name, benchmark, f"{task_name}.jsonl")


def build_benchmark_results_path(
    results_root: str,
    model_name: str,
    benchmark: str,
) -> str:
    """构造统一数据目录中，单个 benchmark 的汇总结果路径。"""
    return os.path.join(results_root, model_name, f"{benchmark}.json")
