# -*- coding: utf-8 -*-
"""流水线公共小工具：控制台编码、JSON/CSV 读写、依赖探测。"""

import csv
import importlib.util
import json
import os
import sys


def setup_console():
    """Windows 控制台默认可能是 GBK，统一成 UTF-8，避免中文日志炸掉。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path, obj):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        raise ValueError(f"write_csv: 没有数据可写: {path}")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    # utf-8-sig 让 Excel 直接打开中文 CSV 不乱码；read_csv 兼容 BOM
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def has_module(name):
    return importlib.util.find_spec(name) is not None


def parse_int_list(text):
    """'1,2,3' / '1;2;3' -> [1,2,3]"""
    if text is None or text == "":
        return []
    return [int(x) for x in str(text).replace(";", ",").split(",") if x.strip() != ""]


def parse_float_list(text):
    if text is None or text == "":
        return []
    return [float(x) for x in str(text).replace(";", ",").split(",") if x.strip() != ""]


def relpath(path, start):
    try:
        return os.path.relpath(path, start).replace("\\", "/")
    except ValueError:
        return path


def human_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def banner(title):
    line = "=" * 68
    print(line)
    print(title)
    print(line)
