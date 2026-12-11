# -*- coding: utf-8 -*-
"""技能6：加载训练好的模型，对 wav 做单条/批量推理并输出格式化识别结果。

训练完成后（技能3 产出 ``model.pt``），或量化后（技能5 产出 ncnn
``model.ncnn.param/bin``），用本脚本把音频变成统一结构的业务结果：

    audio / duration_sec / valid / reason / intent /
    room{id,code,text,conf} / action{...} / param{...} /
    confidence / binding_fixed / topk / backend

支持终端可读格式、JSON、JSONL、CSV。默认 ``--backend auto`` 按
ncnn -> torch 探测；**没有训练产物时拒绝用 surrogate 输出假结果**，
只有显式 ``--backend surrogate --allow-surrogate`` 才允许（仅链路自检）。

用法：
    python pipeline/s6_infer.py path/to/a.wav
    python pipeline/s6_infer.py a.wav b.wav --format json --out results.json
    python pipeline/s6_infer.py path/to/wav_dir --format csv --out preds.csv
    python pipeline/s6_infer.py --csv test_samples.csv --format jsonl --limit 20
"""

import argparse
import csv
import glob
import io
import json
import os
import sys

import numpy as np

import audio_io
import common
import config
import features
import s4_verify_pc
import slots
import textgen


ROOM_CODES = [code for code, _ in slots.ROOMS]
ACTION_CODES = [code for code, _ in slots.ACTIONS]
PARAM_CODES = [code for code, _ in slots.PARAMS]

INVALID_TEXT = "<无效>"
ERROR_TEXT = "<错误>"
WAV_EXTS = (".wav",)

REASON_TEXT = {
    "": "可执行",
    "invalid_class": "模型判为无效指令",
    "low_room_conf": "房间置信度低",
    "low_action_conf": "动作置信度低",
    "low_param_conf": "参数置信度低",
    "error": "音频读取或推理失败",
}

CSV_FIELDS = [
    "audio", "valid", "reason", "intent",
    "room_id", "room_code", "room_text", "room_conf",
    "action_id", "action_code", "action_text", "action_conf",
    "param_id", "param_code", "param_text", "param_conf",
    "confidence", "binding_fixed",
    "duration_sec", "sample_rate", "resampled", "truncated",
    "reference_text", "error", "backend",
]


# ==========================================================================
# 输入收集
# ==========================================================================
def _is_wav(path):
    return os.path.splitext(path)[1].lower() in WAV_EXTS


def _expand_input(raw, recursive=True):
    """把文件 / 目录 / 通配符展开成 wav 路径列表（顺序稳定、已去重）。"""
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


def collect_items(args):
    """返回 [{'path', 'text', 'row'}]，是推理的唯一输入队列。"""
    items = []
    seen = set()

    if args.csv:
        csv_path = os.path.abspath(args.csv)
        if not os.path.exists(csv_path):
            raise SystemExit(f"清单不存在: {csv_path}")
        rows = common.read_csv(csv_path)
        base = os.path.dirname(csv_path)
        for i, row in enumerate(rows):
            rel = (row.get(args.audio_column) or "").strip()
            if not rel:
                raise SystemExit(
                    f"{csv_path} 第 {i + 2} 行缺少 {args.audio_column} 列或为空"
                )
            path = rel if os.path.isabs(rel) else os.path.join(base, rel)
            path = os.path.abspath(path)
            if path in seen:
                continue
            seen.add(path)
            items.append({
                "path": path,
                "text": (row.get(args.text_column) or "").strip(),
                "row": row,
            })
    else:
        for raw in args.inputs:
            for path in _expand_input(raw, recursive=args.recursive):
                path = os.path.abspath(path)
                if path in seen:
                    continue
                seen.add(path)
                items.append({"path": path, "text": "", "row": None})

    if args.limit > 0:
        items = items[: args.limit]
    return items


# ==========================================================================
# 单条推理
# ==========================================================================
# TTA 的变速因子。真实录音测下来，只做「原句 + 慢4% + 快4%」三份平均就够：
# 再拆更多份收益递减，而端侧开销是线性增长的。
TTA_FACTORS = (1.0, 0.96, 1.04)


def load_audio(path):
    """读 wav -> (float32 单声道, 原采样率, 是否重采样)。

    推理与训练必须吃同一种 16 kHz 音频；非 16k 用抗混叠重采样，
    不用 ``resample_linear``（24k -> 16k 会折叠 8~12 kHz）。
    """
    wav, sr = audio_io.read_wav(path)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise ValueError("空音频（0 个采样点）")
    resampled = int(sr) != int(config.SAMPLE_RATE)
    if resampled:
        if int(sr) <= 0:
            raise ValueError(f"非法采样率: {sr}")
        wav = audio_io.resample_antialias(wav, sr, config.SAMPLE_RATE)
    return wav, int(sr), resampled


def num_frames(n_samples, cfg=None):
    """与 ``features.fbank`` 一致的帧数；不足一窗时按 1 帧算。"""
    cfg = cfg or config.FEATURE
    win = int(cfg["win_length"])
    hop = int(cfg["hop_length"])
    if n_samples < win:
        return 1
    return 1 + (n_samples - win) // hop


def _first_probs(probs):
    """后端输出 -> 三个一维概率数组（去掉 batch 维，兼容 list/tuple/ndarray）。"""
    out = []
    for p in probs:
        p = np.asarray(p, dtype=np.float32)
        if p.ndim == 2:
            p = p[0]
        out.append(p.reshape(-1))
    return out


def render_intent(room_id, action_id, param_id):
    """把合法三元组渲染成一句规范中文指令；非法/越界返回空串。"""
    try:
        room_id = int(room_id)
        action_id = int(action_id)
        param_id = int(param_id)
    except (TypeError, ValueError):
        return ""

    if not (0 <= room_id < len(slots.ROOMS)):
        return ""
    if not (0 <= param_id < len(slots.PARAMS)):
        return ""
    if slots.is_invalid_label((room_id, action_id, param_id)):
        return ""
    if not slots.is_binding_valid(action_id, param_id):
        return ""

    templates = textgen.TEMPLATES.get(action_id)
    if not templates:
        return ""
    return templates[0].format(
        room=slots.ROOM_TEXT_BY_ID[room_id],
        param=slots.PARAM_TEXT_BY_ID[param_id],
    )


def _slot_payload(idx, prob, texts, codes, invalid_id):
    idx = int(idx)
    is_valid = 0 <= idx < invalid_id
    return {
        "id": idx,
        "code": codes[idx] if is_valid else None,
        "text": texts[idx] if is_valid else INVALID_TEXT,
        "conf": round(float(prob), 6),
    }


def _topk_payload(probs, k):
    payload = {}
    heads = (
        ("room", probs[0], slots.ROOM_TEXT_BY_ID, ROOM_CODES, slots.INVALID_ROOM),
        ("action", probs[1], slots.ACTION_TEXT_BY_ID, ACTION_CODES, slots.INVALID_ACTION),
        ("param", probs[2], slots.PARAM_TEXT_BY_ID, PARAM_CODES, slots.INVALID_PARAM),
    )
    for name, prob, texts, codes, invalid_id in heads:
        order = np.argsort(-np.asarray(prob))[:k]
        payload[name] = [
            _slot_payload(int(i), prob[i], texts, codes, invalid_id) for i in order
        ]
    return payload


def make_result(audio_path, probs, thresholds, topk=3, **extras):
    """把三个头的概率解码成一条统一结构的识别结果。"""
    probs = [np.asarray(p, dtype=np.float32).reshape(-1) for p in probs]
    decoded = slots.decode_result(
        probs[0], probs[1], probs[2], thresholds=thresholds,
    )

    # 置信度取「实际报告槽位」的概率。绑定修正后 param_id 可能被改成 0，
    # 不能拿被丢弃参数的概率充数。
    room_prob = float(probs[0][decoded["room_id"]])
    action_prob = float(probs[1][decoded["action_id"]])
    param_prob = float(probs[2][decoded["param_id"]])

    result = {
        "audio": audio_path,
        "valid": bool(decoded["valid"]),
        "reason": decoded["reason"],
        "intent": (
            render_intent(
                decoded["room_id"], decoded["action_id"], decoded["param_id"],
            )
            if decoded["valid"] else ""
        ),
        "confidence": round(min(room_prob, action_prob, param_prob), 6),
        "room": _slot_payload(
            decoded["room_id"], room_prob,
            slots.ROOM_TEXT_BY_ID, ROOM_CODES, slots.INVALID_ROOM,
        ),
        "action": _slot_payload(
            decoded["action_id"], action_prob,
            slots.ACTION_TEXT_BY_ID, ACTION_CODES, slots.INVALID_ACTION,
        ),
        "param": _slot_payload(
            decoded["param_id"], param_prob,
            slots.PARAM_TEXT_BY_ID, PARAM_CODES, slots.INVALID_PARAM,
        ),
        "binding_fixed": bool(decoded["binding_fixed"]),
        # 三头完整概率：给 calib_real.py 对答案/扫阈值用（CSV 输出不含这一列）
        "probs": [[round(float(v), 6) for v in probs[h]] for h in range(3)],
    }
    if topk and topk > 1:
        result["topk"] = _topk_payload(probs, topk)
    result.update(extras)
    return result


def error_result(audio_path, message):
    """读文件/推理失败也占一行，保证批量输出的行数与输入一一对应。"""
    def empty_slot():
        return {"id": -1, "code": None, "text": ERROR_TEXT, "conf": 0.0}

    return {
        "audio": audio_path,
        "valid": False,
        "reason": "error",
        "error": str(message),
        "intent": "",
        "confidence": 0.0,
        "room": empty_slot(),
        "action": empty_slot(),
        "param": empty_slot(),
        "binding_fixed": False,
    }


def infer_one(backend, item, thresholds, topk=3, tta=1):
    wav, source_sr, resampled = load_audio(item["path"])
    # 只喂有效帧：短句不做补齐，算力随时长下降（与 ESP32 C 侧同一条语义）
    if tta and tta > 1:
        factors = TTA_FACTORS[: int(tta)]
        acc = None
        for f in factors:
            w = wav if abs(f - 1.0) < 1e-6 else audio_io.time_stretch(wav, f)
            p = _first_probs(backend.predict_proba(
                features.extract_input(w)[None, None, :, :]))
            lp = [np.log(np.clip(a, 1e-12, None)) for a in p]
            acc = lp if acc is None else [a + b for a, b in zip(acc, lp)]
        # 用几何平均（对数域平均后再归一化）而不是算术平均：
        # 算术平均会把分布压平，同一批数据的判对置信从 0.79 掉到 0.59，
        # 阈值全部失效；几何平均准确率相同但保留了置信度（0.62）。
        probs = []
        for a in acc:
            q = np.exp(a / float(len(factors)))
            s = float(q.sum())
            probs.append(q / s if s > 0 else np.full_like(q, 1.0 / q.size))
    else:
        feat = features.extract_input(wav)
        x = feat[None, None, :, :]
        probs = _first_probs(backend.predict_proba(x))
    truncated = num_frames(wav.size) > int(config.FEATURE["max_frames"])

    result = make_result(
        item["path"], probs, thresholds, topk=topk,
        duration_sec=round(wav.size / float(config.SAMPLE_RATE), 3),
        source_sample_rate=source_sr,
        resampled=resampled,
        truncated=truncated,
        backend=backend.name,
    )
    return result


# ==========================================================================
# 输出格式化
# ==========================================================================
def format_table(records, meta):
    """终端可读报告：每条一块，含槽位、指令、置信度、Top-K 与拒绝原因。"""
    th = meta["thresholds"]
    max_sec = (
        int(config.FEATURE["max_frames"]) * int(config.FEATURE["hop_length"])
        / float(config.FEATURE["sample_rate"])
    )
    lines = [
        "=" * 72,
        f"技能6 格式化推理 | 后端 {meta['backend']} | {len(records)} 条 | "
        f"阈值 {th['room']:.2f}/{th['action']:.2f}/{th['param']:.2f}",
        "=" * 72,
    ]
    if meta.get("surrogate"):
        lines += [
            "[警告] 当前是 surrogate 替代模型（固定随机权重），识别结果没有意义，",
            "       仅用于确认脚本 / 特征 / 输出链路能跑通。",
            "",
        ]

    ok_count = reject_count = error_count = 0
    confidences = []

    for i, r in enumerate(records, 1):
        name = os.path.basename(r["audio"])
        lines.append(f"[{i}/{len(records)}] {name}")

        if r.get("error"):
            lines.append(f"      状态 : ✗ 失败 — {r['error']}")
            error_count += 1
            lines.append("")
            continue

        lines.append(f"      时长 : {r['duration_sec']:.2f} s")
        lines.append(
            f"      识别 : {r['room']['text']} / "
            f"{r['action']['text']} / {r['param']['text']}"
        )
        if r["intent"]:
            lines.append(f"      指令 : {r['intent']}")
        lines.append(
            f"      置信 : {r['confidence']:.3f} "
            f"(房间 {r['room']['conf']:.3f} / 动作 {r['action']['conf']:.3f} / "
            f"参数 {r['param']['conf']:.3f})"
        )

        if r.get("binding_fixed"):
            lines.append("      修正 : 动作与参数不匹配，参数已退化为「无参数」")
        if r.get("resampled"):
            lines.append(
                f"      注意 : 输入 {r.get('source_sample_rate')} Hz，"
                "已重采样到 16 kHz"
            )
        if r.get("truncated"):
            lines.append(f"      注意 : 超过 {max_sec:.2f} s，已截断")
        if r.get("reference_text"):
            lines.append(f"      参考 : {r['reference_text']}")

        confidences.append(r["confidence"])
        if r["valid"]:
            suffix = "（动作-参数已纠正）" if r.get("binding_fixed") else ""
            lines.append(f"      状态 : ✓ 可执行{suffix}")
            ok_count += 1
        else:
            reason = REASON_TEXT.get(r["reason"], r["reason"])
            lines.append(f"      状态 : ✗ 已拒绝（{reason}）")
            reject_count += 1

        topk = r.get("topk")
        if topk:
            lines.append("      备选 :")
            for key, label in (("room", "房间"), ("action", "动作"), ("param", "参数")):
                parts = [
                    f"{e['text']} {e['conf']:.3f}" for e in topk.get(key, [])
                ]
                lines.append(f"        {label} : " + " / ".join(parts))

        lines.append("")

    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    lines += [
        "-" * 72,
        f"合计: {len(records)} 条 | 可执行 {ok_count} | 拒绝 {reject_count} | "
        f"失败 {error_count} | 平均置信度 {mean_conf:.3f}",
    ]
    return "\n".join(lines)


def json_document(records, meta):
    return {
        "schema": "wizlight.command-result/v1",
        "backend": meta["backend"],
        "backend_desc": meta.get("backend_desc", ""),
        "thresholds": meta["thresholds"],
        "count": len(records),
        "surrogate": bool(meta.get("surrogate")),
        "results": records,
    }


def csv_rows(records):
    rows = []
    for r in records:
        rows.append({
            "audio": r["audio"],
            "valid": int(bool(r["valid"])),
            "reason": r["reason"],
            "intent": r["intent"],
            "room_id": r["room"]["id"],
            "room_code": r["room"]["code"] or "",
            "room_text": r["room"]["text"],
            "room_conf": f"{r['room']['conf']:.6f}",
            "action_id": r["action"]["id"],
            "action_code": r["action"]["code"] or "",
            "action_text": r["action"]["text"],
            "action_conf": f"{r['action']['conf']:.6f}",
            "param_id": r["param"]["id"],
            "param_code": r["param"]["code"] or "",
            "param_text": r["param"]["text"],
            "param_conf": f"{r['param']['conf']:.6f}",
            "confidence": f"{r['confidence']:.6f}",
            "binding_fixed": int(bool(r["binding_fixed"])),
            "duration_sec": f"{r.get('duration_sec', 0.0):.3f}",
            "sample_rate": r.get("source_sample_rate", config.SAMPLE_RATE),
            "resampled": int(bool(r.get("resampled", False))),
            "truncated": int(bool(r.get("truncated", False))),
            "reference_text": r.get("reference_text", ""),
            "error": r.get("error", ""),
            "backend": r.get("backend", ""),
        })
    return rows


def _write_text(path, text):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def _csv_text(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _jsonl_text(records):
    return "\n".join(
        json.dumps(r, ensure_ascii=False) for r in records
    ) + ("\n" if records else "")


def resolve_format(args):
    if args.format != "auto":
        return args.format
    if not args.out:
        return "table"
    ext = os.path.splitext(args.out)[1].lower()
    return {
        ".json": "json",
        ".jsonl": "jsonl",
        ".ndjson": "jsonl",
        ".csv": "csv",
    }.get(ext, "table")


# ==========================================================================
# 模型加载
# ==========================================================================
def _backend_desc(backend, args):
    if backend.name == "ncnn":
        param = args.param or os.path.join(args.model_dir, "model.ncnn.param")
        return f"ncnn: {param}"
    if backend.name == "torch":
        model = args.torch_model or os.path.join(args.model_dir, "model.pt")
        return f"torch TorchScript: {model}"
    return "surrogate（固定随机权重）"


def load_backend(args):
    ns = argparse.Namespace(
        backend=args.backend,
        model_dir=os.path.abspath(args.model_dir),
        param=args.param,
        bin=args.bin,
        torch_model=args.torch_model,
        device=args.device,
        input_blob=args.input_blob,
        output_blobs=args.output_blobs,
    )
    try:
        backend = s4_verify_pc.build_backend(ns)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"模型加载失败: {exc}")

    if backend.name == "surrogate":
        if args.backend != "surrogate" and not args.allow_surrogate:
            model_pt = os.path.join(ns.model_dir, "model.pt")
            param = args.param or os.path.join(ns.model_dir, "model.ncnn.param")
            binary = args.bin or os.path.join(ns.model_dir, "model.ncnn.bin")
            if os.path.exists(model_pt) and not common.has_module("torch"):
                detail = (
                    f"找到 {model_pt}，但当前解释器没有 torch：\n"
                    f"  {sys.executable}\n"
                    "  请先 pip install torch，或换用装了 torch 的 Python"
                )
            elif os.path.exists(param) and os.path.exists(binary) \
                    and not common.has_module("ncnn"):
                detail = (
                    f"找到 {param} / {binary}，但当前解释器没有 ncnn：\n"
                    f"  {sys.executable}\n"
                    "  请先 pip install ncnn"
                )
            else:
                detail = (
                    f"期望文件: {model_pt}\n"
                    "            （或 ncnn 的 model.ncnn.param / model.ncnn.bin）"
                )
            raise SystemExit(
                "没有找到可用的训练模型，已拒绝用 surrogate 输出假结果。\n"
                f"  {detail}\n"
                "  先训练  : python pipeline/s3_train.py --data-dir "
                "pipeline/build/s2_dataset\n"
                "  仅自检  : --backend surrogate --allow-surrogate"
            )
        if not args.quiet:
            print(
                "[警告] 使用 surrogate 替代模型（固定随机权重），"
                "输出结果没有识别意义。",
                file=sys.stderr,
            )

    return backend, _backend_desc(backend, args)


def check_model_meta(args):
    """训练产物带 model_meta.json 时，校验特征参数没有漂移。"""
    path = os.path.join(os.path.abspath(args.model_dir), "model_meta.json")
    if not os.path.exists(path):
        return None
    meta = common.read_json(path)
    diffs = []

    feat = meta.get("feature") or {}
    for key in ("sample_rate", "win_length", "hop_length", "n_fft", "n_mels", "max_frames"):
        if key not in feat:
            continue
        if int(feat[key]) != int(config.FEATURE[key]):
            diffs.append(f"{key}: 训练={feat[key]} 当前={config.FEATURE[key]}")
    for key in ("preemphasis", "log_eps", "cmvn_eps"):
        if key not in feat:
            continue
        old, new = float(feat[key]), float(config.FEATURE[key])
        if abs(old - new) > max(1e-12, 1e-6 * max(abs(old), abs(new))):
            diffs.append(f"{key}: 训练={old} 当前={new}")
    for key in ("norm", "cmvn", "pad_mode", "length_mode"):
        if key not in feat:
            continue
        if str(feat[key]) != str(config.FEATURE.get(key)):
            diffs.append(f"{key}: 训练={feat[key]} 当前={config.FEATURE.get(key)}")
    shape = meta.get("input_shape")
    if shape and list(shape) != list(config.input_shape()):
        diffs.append(f"input_shape: 训练={shape} 当前={list(config.input_shape())}")

    if diffs:
        detail = "\n  ".join(diffs)
        if args.ignore_meta:
            if not args.quiet:
                print(
                    f"[警告] 训练特征与当前 config 不一致，按 --ignore-meta 继续：\n"
                    f"  {detail}",
                    file=sys.stderr,
                )
        else:
            raise SystemExit(
                "模型训练特征与当前 config 不一致，推理结果会不可信：\n"
                f"  {detail}\n"
                "请用训练时的 config 推理，或确认差异后加 --ignore-meta。"
            )
    return meta


# ==========================================================================
# 主流程
# ==========================================================================
def run_batch(backend, items, thresholds, topk, quiet=False, fail_fast=False, tta=1):
    records = []
    total = len(items)
    progress = (not quiet) and total >= 20

    for i, item in enumerate(items, 1):
        try:
            record = infer_one(backend, item, thresholds, topk=topk, tta=tta)
        except Exception as exc:       # 单条坏文件不拖垮整批
            if fail_fast:
                raise SystemExit(f"推理失败: {item['path']}: {exc}")
            record = error_result(item["path"], exc)
            record["backend"] = backend.name
            if not quiet:
                print(f"[警告] {item['path']}: {exc}", file=sys.stderr)
        if item.get("text"):
            record["reference_text"] = item["text"]
        records.append(record)

        if progress:
            sys.stderr.write(f"\r  推理中 {i}/{total} ...")
            if i == total:
                sys.stderr.write("\n")
            sys.stderr.flush()

    return records


def build_parser():
    p = argparse.ArgumentParser(
        description="技能6：对 wav 做格式化命令识别（终端 / JSON / JSONL / CSV）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python pipeline/s6_infer.py a.wav\n"
            "  python pipeline/s6_infer.py a.wav b.wav --format json --out out.json\n"
            "  python pipeline/s6_infer.py pipeline/build/s1_tts/wav --format csv --out preds.csv\n"
            "  python pipeline/s6_infer.py --csv test_samples.csv --format jsonl --limit 20\n"
        ),
    )
    p.add_argument("inputs", nargs="*", help="wav 文件 / 目录 / 通配符，可多个")
    p.add_argument("--csv", default="",
                   help="批量清单 csv（默认读 audio_path 列，路径相对 csv 所在目录）")
    p.add_argument("--audio-column", default="audio_path")
    p.add_argument("--text-column", default="text",
                   help="清单里的参考文本列；有的话会回填到结果 reference_text")
    p.add_argument("--no-recursive", dest="recursive", action="store_false",
                   help="目录输入不递归子目录（默认递归）")
    p.set_defaults(recursive=True)
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部）")

    p.add_argument("--model-dir", default=config.S3_OUT,
                   help="训练产物目录（默认 pipeline/build/s3_train）")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "ncnn", "torch", "surrogate"])
    p.add_argument("--param", default="", help="ncnn .param 路径")
    p.add_argument("--bin", default="", help="ncnn .bin 路径")
    p.add_argument("--torch-model", default="", help="TorchScript .pt 路径")
    p.add_argument("--input-blob", default="",
                   help="ncnn 输入 blob 名；留空则从 param 反读（默认 in0）")
    p.add_argument("--output-blobs", default="",
                   help="ncnn 三个输出 blob 名，逗号分隔；留空则从 param 反读。"
                        "pnnx 导出的名字通常是 out0/out1/out2，写死 room/action/param 会 extract 失败")
    p.add_argument("--device", default="cpu")
    p.add_argument("--allow-surrogate", action="store_true",
                   help="允许 auto 退化到 surrogate（仅链路自检，结果无意义）")
    p.add_argument("--ignore-meta", action="store_true",
                   help="忽略 model_meta.json 的特征参数校验")

    p.add_argument("--thr-room", type=float, default=config.THRESHOLDS["room"])
    p.add_argument("--thr-action", type=float, default=config.THRESHOLDS["action"])
    p.add_argument("--thr-param", type=float, default=config.THRESHOLDS["param"])
    p.add_argument("--topk", type=int, default=3,
                   help="每个头额外输出前 K 个候选（0/1 关闭，默认 3）")

    p.add_argument("--format", default="auto",
                   choices=["auto", "table", "json", "jsonl", "csv"],
                   help="auto：按 --out 后缀推断，无 --out 时用 table")
    p.add_argument("--out", default="", help="输出文件；留空写 stdout")
    p.add_argument("--quiet", action="store_true", help="不打印进度与完成提示")
    p.add_argument("--require-valid", action="store_true",
                   help="有识别结果被拒绝时退出码 2（便于脚本判断）")
    p.add_argument("--fail-fast", action="store_true",
                   help="遇到第一条坏文件立即退出（默认跳过并继续）")
    p.add_argument("--tta", type=int, default=1, choices=(1, 2, 3),
                   help="测试时增强份数：1=原句；2=原句+慢4%%；3=原句+慢4%%+快4%%，"
                        "三份概率平均（代价是算力 ×N）。真实录音上实测联合准确率"
                        "从 0.58 提到 0.78，代价 3 倍推理开销。")
    p.add_argument("--cmvn", choices=("global", "frame", "band"), default="",
                   help="覆盖 config.FEATURE['cmvn']，必须与训练时一致")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    if getattr(args, "cmvn", ""):
        config.FEATURE["cmvn"] = args.cmvn
    args.output_blobs = [b.strip() for b in args.output_blobs.split(",") if b.strip()]
    if args.output_blobs and len(args.output_blobs) != 3:
        raise SystemExit("--output-blobs 必须是三个 blob 名（或直接留空，从 param 自动反读）")
    if args.csv and args.inputs:
        raise SystemExit("--csv 与位置参数（wav/目录）不能同时使用")

    items = collect_items(args)
    if not items:
        raise SystemExit(
            "没有找到 wav 输入。用法示例：\n"
            "  python pipeline/s6_infer.py path/to/a.wav\n"
            "  python pipeline/s6_infer.py path/to/wav_dir --format csv --out preds.csv"
        )

    thresholds = {
        "room": args.thr_room,
        "action": args.thr_action,
        "param": args.thr_param,
    }
    backend, desc = load_backend(args)
    if backend.name != "surrogate":
        check_model_meta(args)

    records = run_batch(
        backend, items, thresholds, args.topk,
        quiet=args.quiet, fail_fast=args.fail_fast, tta=args.tta,
    )

    fmt = resolve_format(args)
    meta = {
        "backend": backend.name,
        "backend_desc": desc,
        "thresholds": thresholds,
        "surrogate": backend.name == "surrogate",
    }

    if fmt == "table":
        text = format_table(records, meta)
    elif fmt == "json":
        text = json.dumps(
            json_document(records, meta), ensure_ascii=False, indent=2,
        )
    elif fmt == "jsonl":
        text = _jsonl_text(records)
    else:
        rows = csv_rows(records)
        if args.out:
            common.write_csv(args.out, rows, fieldnames=CSV_FIELDS)
            if not args.quiet:
                print(f"[完成] {len(records)} 条 -> {os.path.abspath(args.out)}",
                      file=sys.stderr)
            return _exit_code(records, args)
        text = _csv_text(rows)

    if args.out:
        _write_text(args.out, text + ("\n" if not text.endswith("\n") else ""))
        if not args.quiet:
            print(f"[完成] {len(records)} 条 -> {os.path.abspath(args.out)}",
                  file=sys.stderr)
    else:
        sys.stdout.write(text + ("\n" if not text.endswith("\n") else ""))
        if fmt != "table" and not args.quiet:
            print(f"[完成] {len(records)} 条", file=sys.stderr)

    return _exit_code(records, args)


def _exit_code(records, args):
    errors = sum(1 for r in records if r.get("error"))
    rejected = sum(
        1 for r in records if not r.get("error") and not r["valid"]
    )
    if errors:
        return 1
    if args.require_valid and rejected:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
