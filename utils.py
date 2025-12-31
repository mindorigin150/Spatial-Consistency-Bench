# benchmark/utils.py
import os
import re
import json
import glob

ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
OPT_LINE_RE = re.compile(r"^\s*([A-Z])\s*[\.\)]\s*(.+?)\s*$")

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def load_jsonl(path):
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def extract_answer(text):
    if not text:
        return ""
    m = ANSWER_TAG_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()

def parse_options_from_question(q):
    opts = {}
    if not q:
        return opts
    for line in str(q).splitlines():
        m = OPT_LINE_RE.match(line)
        if m:
            k = m.group(1).upper()
            v = m.group(2).strip()
            if k and v:
                opts[k] = v
    return opts

def norm_text(s):
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def guess_letter_from_pred(pred, options_map):
    if not pred:
        return ""
    p = pred.strip()
    if len(p) == 1 and p.isalpha():
        return p.upper()
    m = re.match(r"^\s*([A-Za-z])\s*[\.\)]", p)
    if m:
        return m.group(1).upper()
    p_norm = norm_text(p)
    if options_map:
        inv = {k: norm_text(v) for k, v in options_map.items()}
        for k, v in inv.items():
            if p_norm == v:
                return k
        for k, v in inv.items():
            if v and v in p_norm:
                return k
    return ""

def discover_input_files(task_cfg):
    """
    返回该 task 的输入文件列表（按优先级）：
    1) test_files: 显式列表
    2) file_root + pattern: 在 root 下按通配符搜集
    3) test_file: 单文件
    """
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
    raise ValueError("No input specified. Please set 'test_files' or 'file_root(+pattern)' or 'test_file'.")
