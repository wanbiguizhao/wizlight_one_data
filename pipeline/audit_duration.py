# -*- coding: utf-8 -*-
"""wav 时长体检：统计「预计会出错」的 wav 数量和时长。

判定规则（都可在命令行调整）
--------------------------
* ``truncated`` : 有效 Fbank 帧数 > max_frames（默认 330 帧 ≈ 3.30 s）。
  超出的音频不会进入模型，尾部信息直接丢失，是最主要的时长风险。
* ``too_short`` : 短于一个分析窗（25 ms）或 ``--min-sec``。
* ``bad_format``: 不是 16 kHz / 16 bit / 单声道（训练数据契约）。
* ``unreadable``: 文件不存在、WAV 损坏、data 块被截断。
* ``duration_mismatch``: CSV 里的 duration_sec 与实测时长差超过
  ``--tolerance``，只提示，不计入风险（s2 以实际 wav 为准）。

输出
----
* 终端：总数、总时长、风险数量/时长、截断损失、时长分布、最长样本；
* ``<out-dir>/flagged.csv``：逐条风险/提示明细；
* ``<out-dir>/summary.json``：机器可读汇总。

用法：
    python pipeline/audit_duration.py
    python pipeline/audit_duration.py --labels pipeline/build/s1_tts/labels.csv
    python pipeline/audit_duration.py path/to/wav_dir --max-frames 128
    python pipeline/audit_duration.py --labels ... --no-measure   # 只信 CSV 时长
"""

import argparse
import csv
import glob
import os
import sys
import time

import audio_io
import common
import config


WAV_EXTS = (".wav",)
AUDIT_REASONS = ("truncated", "too_short", "bad_format", "empty", "unreadable")
CSV_FIELDS = [
    "audio", "duration_sec", "source_duration_sec", "diff_sec",
    "sample_rate", "channels", "bits", "n_samples", "fbank_frames",
    "max_frames", "excess_sec", "reasons", "warnings", "error",
]


# ==========================================================================
# 输入
# ==========================================================================
def _is_wav(path):
    return os.path.splitext(path)[1].lower() in WAV_EXTS


def _expand_input(raw, recursive=True):
    raw = os.path.expanduser(raw)
    if any(ch in raw for ch in "*?["):
        matches = sorted(glob.glob(raw, recursive=recursive))
        return [m for m in matches if os.path.isfile(m) and _is_wav(m)]

    if os.path.isdir(raw):
        found = []
        if recursive:
            for root, dirs, files in os.walk(raw):
                dirs.sort()
                for name in sorted(files):
                    if _is_wav(name):
                        found.append(os.path.join(root, name))
        else:
            for name in sorted(os.listdir(raw)):
                path = os.path.join(raw, name)
                if os.path.isfile(path) and _is_wav(name):
                    found.append(path)
        return found

    if os.path.isfile(raw):
        return [raw]
    raise SystemExit(f"输入不存在: {raw}")


def _to_float(value):
    try:
        text = str(value).strip()
        return float(text) if text else None
    except (TypeError, ValueError):
        return None


def _items_from_labels(path, args):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise SystemExit(f"清单不存在: {path}")
    rows = common.read_csv(path)
    base = os.path.dirname(path)
    items = []
    for i, row in enumerate(rows):
        rel = (row.get(args.audio_column) or "").strip()
        if not rel:
            raise SystemExit(f"{path} 第 {i + 2} 行缺少 {args.audio_column} 列或为空")
        audio_path = rel if os.path.isabs(rel) else os.path.join(base, rel)
        items.append({
            "path": os.path.abspath(audio_path),
            "csv_duration": _to_float(row.get(args.duration_column)),
            "row": row,
        })
    return items


def _items_from_inputs(inputs, recursive):
    items = []
    for raw in inputs:
        for path in _expand_input(raw, recursive=recursive):
            items.append({
                "path": os.path.abspath(path),
                "csv_duration": None,
                "row": None,
            })
    return items


def collect_items(args):
    if args.inputs and args.labels:
        raise SystemExit("--labels 与位置参数（wav/目录）不能同时使用")

    if args.labels:
        items = _items_from_labels(args.labels, args)
    elif args.inputs:
        items = _items_from_inputs(args.inputs, args.recursive)
    else:
        default = os.path.join(config.S1_OUT, "labels.csv")
        if not os.path.exists(default):
            raise SystemExit(
                "没有指定输入。用法示例：\n"
                "  python pipeline/audit_duration.py "
                "--labels pipeline/build/s1_tts/labels.csv\n"
                "  python pipeline/audit_duration.py path/to/wav_dir"
            )
        items = _items_from_labels(default, args)

    # 按绝对路径去重，保持首次出现顺序
    unique, seen = [], set()
    for item in items:
        if item["path"] in seen:
            continue
        seen.add(item["path"])
        unique.append(item)

    if args.limit > 0:
        unique = unique[: args.limit]
    return unique


# ==========================================================================
# 时长与风险判定
# ==========================================================================
def fbank_frame_count(n_samples, cfg=None):
    """与 features.fbank 一致的帧数；0 个采样点返回 0。"""
    cfg = cfg or config.FEATURE
    win = int(cfg["win_length"])
    hop = int(cfg["hop_length"])
    n_samples = int(n_samples)
    if n_samples <= 0:
        return 0
    if n_samples < win:
        return 1
    return 1 + (n_samples - win) // hop


def max_analyzed_sec(max_frames, cfg=None):
    """max_frames 帧实际覆盖到的音频终点（秒）。

    第 0 帧覆盖 [0, win)，第 max_frames-1 帧覆盖到
    (max_frames-1)*hop + win，之后的采样点不会进入模型。
    """
    cfg = cfg or config.FEATURE
    win = int(cfg["win_length"])
    hop = int(cfg["hop_length"])
    sr = int(cfg["sample_rate"])
    max_frames = int(max_frames)
    if max_frames <= 0:
        return 0.0
    return ((max_frames - 1) * hop + win) / float(sr)


def _base_row(item, max_frames):
    return {
        "audio": item["path"],
        "duration_sec": 0.0,
        "source_duration_sec": item.get("csv_duration"),
        "diff_sec": "",
        "sample_rate": "",
        "channels": "",
        "bits": "",
        "n_samples": "",
        "fbank_frames": "",
        "max_frames": int(max_frames),
        "excess_sec": 0.0,
        "reasons": [],
        "warnings": [],
        "error": "",
        "measured": False,
    }


def measure_item(item, args, max_frames, max_sec, min_sec):
    row = _base_row(item, max_frames)
    csv_duration = item.get("csv_duration")

    try:
        file_bytes = os.path.getsize(item["path"])
    except OSError as exc:
        row["error"] = str(exc)
        row["reasons"].append("unreadable")
        if csv_duration is not None:
            row["duration_sec"] = round(float(csv_duration), 3)
        return row

    if file_bytes == 0:
        row["error"] = "0 字节空文件"
        row["reasons"].append("empty")
        if csv_duration is not None:
            row["duration_sec"] = round(float(csv_duration), 3)
        return row

    try:
        info = audio_io.inspect_wav(item["path"])
    except Exception as exc:
        row["error"] = str(exc)
        row["reasons"].append("unreadable")
        if csv_duration is not None:
            row["duration_sec"] = round(float(csv_duration), 3)
        return row

    sample_rate = int(info.get("sample_rate") or 0)
    channels = int(info.get("channels") or 0)
    bits = int(info.get("bits") or 0)
    if sample_rate <= 0 or channels <= 0 or bits <= 0:
        row["error"] = "WAV 头缺少 fmt 信息"
        row["reasons"].append("unreadable")
        if csv_duration is not None:
            row["duration_sec"] = round(float(csv_duration), 3)
        return row

    block = max(1, channels * bits // 8)
    n_samples = int(info.get("frames", 0))
    if not info.get("data_complete", True):
        # data 块被截断：按文件里真实存在的采样点算，别信声明长度
        available = max(0, int(info.get("bytes", 0)) - int(info.get("data_offset", 0)))
        n_samples = min(n_samples, available // block)
        row["reasons"].append("unreadable")
        row["error"] = "data 块不完整（文件被截断）"

    duration = n_samples / float(sample_rate)
    # 模型始终吃 16 kHz，非 16k 文件按重采样后的采样点数估算 Fbank 帧数
    model_samples = int(round(duration * config.SAMPLE_RATE))
    frames = fbank_frame_count(model_samples)

    row.update({
        "duration_sec": round(duration, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "bits": bits,
        "n_samples": n_samples,
        "fbank_frames": frames,
        "measured": True,
    })

    if (sample_rate, channels, bits) != (
        config.SAMPLE_RATE, config.CHANNELS, config.SAMPLE_WIDTH_BYTES * 8
    ):
        row["reasons"].append("bad_format")

    if n_samples <= 0 or duration < min_sec:
        row["reasons"].append("too_short")

    if frames > max_frames:
        row["reasons"].append("truncated")
        row["excess_sec"] = round(max(0.0, duration - max_sec), 3)

    if csv_duration is not None:
        diff = duration - float(csv_duration)
        row["diff_sec"] = round(diff, 3)
        if abs(diff) > args.tolerance:
            row["warnings"].append("duration_mismatch")

    return row


def row_from_duration(item, args, max_frames, max_sec, min_sec):
    """--no-measure：只读 CSV 时长，不碰 wav 文件。"""
    row = _base_row(item, max_frames)
    duration = item.get("csv_duration")
    if duration is None:
        raise SystemExit(
            f"--no-measure 需要 CSV 里有 {args.duration_column} 列: {item['path']}"
        )
    duration = float(duration)
    n_samples = int(round(duration * config.SAMPLE_RATE))
    frames = fbank_frame_count(n_samples)
    row.update({
        "duration_sec": round(duration, 3),
        "sample_rate": config.SAMPLE_RATE,
        "channels": config.CHANNELS,
        "bits": config.SAMPLE_WIDTH_BYTES * 8,
        "n_samples": n_samples,
        "fbank_frames": frames,
    })
    if duration < min_sec:
        row["reasons"].append("too_short")
    if frames > max_frames:
        row["reasons"].append("truncated")
        row["excess_sec"] = round(max(0.0, duration - max_sec), 3)
    return row


def run_audit(items, args):
    max_frames = int(args.max_frames)
    max_sec = max_analyzed_sec(max_frames)
    min_sec = float(args.min_sec)
    if min_sec <= 0:
        min_sec = int(config.FEATURE["win_length"]) / float(config.FEATURE["sample_rate"])

    rows = []
    total = len(items)
    progress = (not args.quiet) and total >= 200
    for i, item in enumerate(items, 1):
        if args.no_measure:
            row = row_from_duration(item, args, max_frames, max_sec, min_sec)
        else:
            row = measure_item(item, args, max_frames, max_sec, min_sec)
        rows.append(row)
        if progress and (i % 200 == 0 or i == total):
            sys.stderr.write(f"\r  读取 wav 头 {i}/{total} ...")
            if i == total:
                sys.stderr.write("\n")
            sys.stderr.flush()
    return rows, max_sec, min_sec


# ==========================================================================
# 汇总
# ==========================================================================
def _fmt_edge(value):
    text = f"{float(value):.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def build_buckets(rows, max_sec):
    edges = sorted({0.0, 0.5, 1.0, 1.5, 2.0, round(float(max_sec), 3), 3.0, 4.0})
    buckets = []
    for i, low in enumerate(edges):
        high = edges[i + 1] if i + 1 < len(edges) else None
        subset = [
            r for r in rows
            if r["duration_sec"] >= low
            and (high is None or r["duration_sec"] < high)
        ]
        label = (
            f"{_fmt_edge(low)}-{_fmt_edge(high)}" if high is not None
            else f">={_fmt_edge(low)}"
        )
        buckets.append({
            "label": label,
            "low": low,
            "high": high,
            "files": len(subset),
            "duration_sec": round(sum(r["duration_sec"] for r in subset), 3),
        })
    return buckets


def build_summary(rows, args, max_sec, min_sec, labels_path):
    total = len(rows)
    total_duration = sum(r["duration_sec"] for r in rows)
    risk = [r for r in rows if r["reasons"]]
    risk_duration = sum(r["duration_sec"] for r in risk)
    warnings = [r for r in rows if r["warnings"]]

    categories = {}
    for reason in AUDIT_REASONS:
        subset = [r for r in rows if reason in r["reasons"]]
        categories[reason] = {
            "files": len(subset),
            "duration_sec": round(sum(r["duration_sec"] for r in subset), 3),
        }

    longest = sorted(
        [r for r in rows if r["measured"]] or rows,
        key=lambda r: r["duration_sec"], reverse=True,
    )
    if args.top > 0:
        longest = longest[: args.top]
    else:
        longest = []

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "labels": labels_path,
        "max_frames": int(args.max_frames),
        "max_sec": round(float(max_sec), 6),
        "min_sec": round(float(min_sec), 6),
        "tolerance": float(args.tolerance),
        "measured": not args.no_measure,
        "total_files": total,
        "total_duration_sec": round(total_duration, 3),
        "total_duration_min": round(total_duration / 60.0, 3),
        "risk_files": len(risk),
        "risk_duration_sec": round(risk_duration, 3),
        "risk_duration_min": round(risk_duration / 60.0, 3),
        "risk_ratio": round(len(risk) / float(total), 6) if total else 0.0,
        "truncated_lost_sec": round(sum(r["excess_sec"] for r in rows), 3),
        "truncated_lost_min": round(sum(r["excess_sec"] for r in rows) / 60.0, 3),
        "categories": categories,
        "warning_files": len(warnings),
        "warning_duration_sec": round(sum(r["duration_sec"] for r in warnings), 3),
        "duration_mismatch_files": sum(
            1 for r in rows if "duration_mismatch" in r["warnings"]
        ),
        "buckets": build_buckets(rows, max_sec),
        "longest": [
            {
                "audio": r["audio"],
                "duration_sec": r["duration_sec"],
                "excess_sec": r["excess_sec"],
                "reasons": list(r["reasons"]),
                "warnings": list(r["warnings"]),
                "error": r["error"],
            }
            for r in longest
        ],
    }


# ==========================================================================
# 输出
# ==========================================================================
def _bar(count, max_count, width=24):
    if count <= 0 or max_count <= 0:
        return ""
    return "#" * max(1, int(round(count / float(max_count) * width)))


def format_report(summary, args):
    lines = [
        "=" * 72,
        f"wav 时长体检 | 输入 {summary['total_files']} 条 | "
        f"总时长 {summary['total_duration_min']:.1f} 分钟",
        f"模型输入 {summary['max_frames']} 帧 ≈ {summary['max_sec']:.2f} s | "
        f"过短阈值 {summary['min_sec'] * 1000:.0f} ms",
        "=" * 72,
    ]
    if not summary["measured"]:
        lines += ["[提示] --no-measure：未读取 wav 头，只使用 CSV 的 duration 列。", ""]

    if summary["risk_files"]:
        lines.append(
            f"预计风险 : {summary['risk_files']} 条 "
            f"({summary['risk_ratio']:.1%})，合计 {summary['risk_duration_min']:.1f} 分钟"
        )
    else:
        lines.append("预计风险 : 0 条")

    cats = summary["categories"]
    trunc = cats["truncated"]
    lines.append(
        f"  截断     : {trunc['files']} 条 | "
        f"{trunc['duration_sec'] / 60.0:.1f} 分钟 | "
        f"尾部丢失 {summary['truncated_lost_min']:.1f} 分钟"
    )
    for key, label in (
        ("too_short", "过短"),
        ("bad_format", "格式不符"),
        ("empty", "空文件"),
        ("unreadable", "不可读"),
    ):
        item = cats[key]
        pct = item["files"] / float(summary["total_files"]) if summary["total_files"] else 0.0
        lines.append(
            f"  {label:<7}: {item['files']} 条 ({pct:.1%}) | "
            f"{item['duration_sec'] / 60.0:.1f} 分钟"
        )
    if cats["empty"]["files"] or cats["unreadable"]["files"]:
        lines.append(
            "  （空文件/不可读文件若 CSV 有 duration_sec，按该时长计入总时长与分布）"
        )
    lines.append(
        f"  标签时长不一致: {summary['duration_mismatch_files']} 条"
        "（仅提示，不计入风险）"
    )

    lines.append("")
    lines.append("时长分布:")
    max_count = max((b["files"] for b in summary["buckets"]), default=0)
    for bucket in summary["buckets"]:
        pct = bucket["files"] / float(summary["total_files"]) if summary["total_files"] else 0.0
        lines.append(
            f"  {bucket['label']:<13} {bucket['files']:>6}  {pct:>5.1%}  "
            f"{_bar(bucket['files'], max_count)}"
        )

    if summary["longest"]:
        lines += ["", f"最长 {len(summary['longest'])} 条:"]
        for i, item in enumerate(summary["longest"], 1):
            flags = ",".join(item["reasons"] + item["warnings"]) or "ok"
            excess = (
                f"，超出 {item['excess_sec']:.2f} s" if item["excess_sec"] else ""
            )
            lines.append(
                f"  {i:>2}. {item['duration_sec']:>6.2f} s{excess}  "
                f"{item['audio']} [{flags}]"
            )

    lines += [
        "",
        "-" * 72,
        "判定：truncated=尾部不会进入模型；too_short=短于一个分析窗；",
        "      bad_format=非 16k/16bit/mono；empty=0 字节；unreadable=缺失/损坏/截断。",
    ]
    if not args.no_write:
        out_dir = os.path.abspath(args.out_dir)
        lines += [
            f"明细: {os.path.join(out_dir, 'flagged.csv')}",
            f"汇总: {os.path.join(out_dir, 'summary.json')}",
        ]
    return "\n".join(lines)


def write_flagged_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    flagged = [r for r in rows if r["reasons"] or r["warnings"]]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in flagged:
            out = dict(row)
            out["source_duration_sec"] = (
                "" if row["source_duration_sec"] is None
                else row["source_duration_sec"]
            )
            out["reasons"] = ";".join(row["reasons"])
            out["warnings"] = ";".join(row["warnings"])
            writer.writerow(out)
    return path


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="wav 时长体检：统计预计会因截断/过短/格式问题出错的 wav",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python pipeline/audit_duration.py\n"
            "  python pipeline/audit_duration.py --labels pipeline/build/s1_tts/labels.csv\n"
            "  python pipeline/audit_duration.py path/to/wav_dir --max-frames 128\n"
            "  python pipeline/audit_duration.py --labels ... --no-measure\n"
        ),
    )
    p.add_argument("inputs", nargs="*", help="wav 文件 / 目录 / 通配符，可多个")
    p.add_argument("--labels", default="",
                   help="labels.csv / manifest.csv；默认用 pipeline/build/s1_tts/labels.csv")
    p.add_argument("--audio-column", default="audio_path")
    p.add_argument("--duration-column", default="duration_sec")
    p.add_argument("--no-recursive", dest="recursive", action="store_false",
                   help="目录输入不递归（默认递归）")
    p.set_defaults(recursive=True)
    p.add_argument("--limit", type=int, default=0, help="只体检前 N 条（0=全部）")
    p.add_argument("--no-measure", action="store_true",
                   help="只信 CSV 的 duration 列，不读 wav 头（快，但查不出坏文件）")
    p.add_argument("--max-frames", type=int, default=config.FEATURE["max_frames"],
                   help=f"模型输入帧数，默认 {config.FEATURE['max_frames']}")
    p.add_argument("--min-sec", type=float, default=0.0,
                   help="过短阈值（秒）；0=使用一个分析窗 25 ms")
    p.add_argument("--tolerance", type=float, default=0.05,
                   help="CSV duration 与实测时长的允许误差（秒）")
    p.add_argument("--top", type=int, default=10, help="终端展示最长 N 条（0=不展示）")
    p.add_argument("--out-dir", default=os.path.join(config.BUILD_DIR, "audit_duration"))
    p.add_argument("--no-write", action="store_true", help="不写 flagged.csv / summary.json")
    p.add_argument("--fail-on-risk", action="store_true",
                   help="发现任何风险时退出码 1")
    p.add_argument("--quiet", action="store_true", help="不打印体检报告")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)

    items = collect_items(args)
    if not items:
        raise SystemExit("没有找到 wav 输入")

    rows, max_sec, min_sec = run_audit(items, args)
    labels_path = os.path.abspath(args.labels) if args.labels else (
        os.path.join(config.S1_OUT, "labels.csv") if not args.inputs else ""
    )
    summary = build_summary(rows, args, max_sec, min_sec, labels_path)

    if not args.no_write:
        out_dir = common.ensure_dir(os.path.abspath(args.out_dir))
        write_flagged_csv(os.path.join(out_dir, "flagged.csv"), rows)
        common.write_json(os.path.join(out_dir, "summary.json"), summary)

    if not args.quiet:
        print(format_report(summary, args))

    if args.fail_on_risk and summary["risk_files"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
