# -*- coding: utf-8 -*-
"""技能8：真实域统一评估口径（可复跑，不训练、不改模型）。

为什么单独做一层评估
--------------------
现有 ``eval_pilot.py`` 只报 joint / e2e / 拒识率，缺三样决定上线判断的东西：

1. **误执行率**（三头 argmax 错但仍过阈值、真的下发了指令）——
   这是"静默开错房间"，比拒识危险得多，必须与 e2e 并列；
2. **分组归因**（距离 / 节奏 / 说话人 / 条件）——
   否则只能看到一个总体数字，无法定位到"远场"还是"某个词"；
3. **保留完整概率向量与 margin**——
   用来判断错例是"笃定错"还是"摇摆错"，决定下一步该改数据还是改解码。

输入
----
* ``--pred NAME=PATH``：``s6_infer.py --format json`` 的产物，可重复传多个做并排对比；
* ``--labels``：带真值 id 的 CSV（``audio_path`` + ``room_id/action_id/param_id``），
  其余列（``distance/rhythm/voice/conditions`` 等）自动当分组维度；
* 或 ``--dump-dir``：``mic_dump3`` 这类每条一个 ``utt_*.json``（真值在 ``label`` 文本里），
  文本 -> id 复用 ``s1c_record_real.infer_labels``，推断不出即视为 OOD 负样本。

真值约定
--------
``room_id/action_id/param_id`` 任一等于对应 INVALID 值 -> 该条是负样本（OOD），
执行即计误执行；文本推断失败同样按负样本处理。

用法
----
  python pipeline/s8_eval_report.py \\
      --pred mixed_tta1=pipeline/build/real_quota/probs_mixed_tta1.json \\
      --pred mixed_tta3=pipeline/build/real_quota/probs_mixed_tta3.json \\
      --labels pipeline/build/real_quota/real_eval.csv \\
      --group-by distance,rhythm,voice \\
      --out-md pipeline/build/eval_report/real_eval.md

  python pipeline/s8_eval_report.py \\
      --pred mixed_tta1=pipeline/build/mic_dump3_probs_mixed_tta1.json \\
      --dump-dir pipeline/build/mic_dump3 \\
      --group-by rhythm \\
      --out-json pipeline/build/eval_report/mic_dump3.json
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import common        # noqa: E402
import config        # noqa: E402
import slots         # noqa: E402

HEADS = ("room", "action", "param")
INVALIDS = (slots.INVALID_ROOM, slots.INVALID_ACTION, slots.INVALID_PARAM)
TEXT_BY_ID = (slots.ROOM_TEXT_BY_ID, slots.ACTION_TEXT_BY_ID,
              slots.PARAM_TEXT_BY_ID)


# ==========================================================================
# 输入
# ==========================================================================
def load_pred(path):
    """probs JSON -> {basename: record}，按文件名对齐，避免依赖行序。"""
    data = common.read_json(path)
    out = {}
    for rec in data.get("results", []):
        if rec.get("error"):
            continue
        out[os.path.basename(rec["audio"])] = rec
    return out


def _split_triplet(row):
    try:
        ids = tuple(int(row[k]) for k in
                    ("room_id", "action_id", "param_id"))
    except (KeyError, TypeError, ValueError):
        return None
    if any(ids[i] == INVALIDS[i] for i in range(3)):
        return None          # 负样本 / OOD
    return ids


def load_truth_csv(path):
    """CSV -> ({basename: triplet|None}, {basename: {col: value}})。

    只认 audio_path / room_id / action_id / param_id 四列必填，
    其余列原样透传给分组统计。
    """
    rows = common.read_csv(path)
    base_dir = os.path.dirname(os.path.abspath(path))
    truth, meta = {}, {}
    for row in rows:
        rel = (row.get("audio_path") or "").strip()
        if not rel:
            continue
        fn = os.path.basename(rel)
        truth[fn] = _split_triplet(row)
        meta[fn] = {k: v for k, v in row.items()
                    if k not in ("audio_path", "text")}
        meta[fn]["_audio"] = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
    return truth, meta


def load_truth_dump(path):
    """mic_dump* 目录 -> 同构 {(wav 名): triplet|None}；真值来自 utt.json 的 label。"""
    from s1c_record_real import infer_labels   # 延迟导入：避免依赖录音后端

    truth, meta = {}, {}
    for name in sorted(os.listdir(path)):
        if not (name.startswith("utt_") and name.endswith(".json")):
            continue
        info = common.read_json(os.path.join(path, name))
        label = (info.get("label") or "").strip()
        wav = name[:-len(".json")] + ".wav"
        try:
            truth[wav] = tuple(int(v) for v in infer_labels(label))
        except Exception:          # noqa: BLE001 - 推不出标签即按 OOD
            truth[wav] = None
        meta[wav] = {"_text": label,
                     "_audio": os.path.join(os.path.abspath(path), wav)}
    return truth, meta


# ==========================================================================
# 解码
# ==========================================================================
def decode(rec, thr, structured=True):
    p = rec["probs"]
    return slots.decode_result(
        p[0], p[1], p[2],
        thresholds={"room": thr["room"], "action": thr["action"],
                    "param": thr["param"]},
        structured=structured,
    )


def top2(values):
    order = sorted(range(len(values)), key=lambda i: -float(values[i]))
    return order[0], float(values[order[0]]), order[1], float(values[order[1]])


def triple_text(ids):
    if ids is None:
        return "<OOD>"
    return "/".join(TEXT_BY_ID[i][ids[i]] for i in range(3))


def room_label(idx):
    return (slots.ROOM_TEXT_BY_ID[idx]
            if 0 <= idx < len(slots.ROOM_TEXT_BY_ID) else "<无效>")


# ==========================================================================
# 指标
# ==========================================================================
def evaluate(pred, truth, thr, structured=True):
    """单次评估：返回 dict，所有下游报告都从这里取数。"""
    n = len(pred)
    reason = Counter()
    correct = wrong = rejected = 0
    head_hit = [0, 0, 0]
    head_tot = 0
    joint_hit = 0
    confusion = defaultdict(Counter)
    wrong_rows = []
    margins_ok, margins_bad = [], []

    for fn in sorted(pred):
        rec = pred[fn]
        t = truth.get(fn)
        r = decode(rec, thr, structured=structured)

        # 三头 argmax 指标：不受阈值影响，作为"模型能力"口径
        p = rec["probs"]
        argmax = tuple(int(max(range(len(p[h])), key=lambda i: p[h][i]))
                       for h in range(3))
        if t is not None:
            head_tot += 1
            for h in range(3):
                if argmax[h] == t[h]:
                    head_hit[h] += 1
            if argmax == tuple(t):
                joint_hit += 1
            confusion[t[0]][argmax[0]] += 1

        if not r["valid"]:
            rejected += 1
            reason[r["reason"] or "unknown"] += 1
            continue

        pred_ids = (r["room_id"], r["action_id"], r["param_id"])
        i1, p1, i2, p2 = top2(p[0])
        if t is not None and pred_ids == tuple(t):
            correct += 1
            margins_ok.append(p1 - p2)
        else:
            wrong += 1
            margins_bad.append(p1 - p2)
            wrong_rows.append({
                "audio": fn,
                "truth": triple_text(t),
                "pred": triple_text(pred_ids),
                "confidence": round(float(r["confidence"]), 4),
                "room_top2": [
                    {"text": room_label(i1), "prob": round(p1, 4)},
                    {"text": room_label(i2), "prob": round(p2, 4)},
                ],
                "room_margin": round(p1 - p2, 4),
            })

    def rate(v):
        return round(v / n, 4) if n else 0.0

    return {
        "n": n,
        "thresholds": dict(thr),
        "counts": {
            "exec_correct": correct,
            "mis_exec": wrong,
            "reject": rejected,
            "reject_reasons": dict(reason),
        },
        "rates": {
            "exec_correct": rate(correct),
            "mis_exec": rate(wrong),
            "reject": rate(rejected),
        },
        "acc": {
            "room": round(head_hit[0] / head_tot, 4) if head_tot else 0.0,
            "action": round(head_hit[1] / head_tot, 4) if head_tot else 0.0,
            "param": round(head_hit[2] / head_tot, 4) if head_tot else 0.0,
            "joint": round(joint_hit / head_tot, 4) if head_tot else 0.0,
            "valid_samples": head_tot,
        },
        "margin": {
            "correct_mean": round(sum(margins_ok) / len(margins_ok), 4) if margins_ok else None,
            "wrong_mean": round(sum(margins_bad) / len(margins_bad), 4) if margins_bad else None,
        },
        "room_confusion": {
            "truth_labels": list(slots.ROOM_TEXT_BY_ID) + ["<无效>"],
            "matrix": [[confusion[r].get(c, 0) for c in range(slots.INVALID_ROOM + 1)]
                       for r in range(slots.INVALID_ROOM)],
        },
        "mis_exec_samples": wrong_rows,
    }


def group_report(pred, truth, meta, columns, thr, structured=True):
    """按分组列拆开误执行/拒识，回答"错在哪种条件下"。"""
    out = {}
    for col in columns:
        buckets = defaultdict(lambda: {"n": 0, "exec_correct": 0,
                                       "mis_exec": 0, "reject": 0})
        for fn in sorted(pred):
            value = (meta.get(fn) or {}).get(col)
            if value in (None, ""):
                continue
            b = buckets[value]
            b["n"] += 1
            r = decode(pred[fn], thr, structured=structured)
            if not r["valid"]:
                b["reject"] += 1
                continue
            t = truth.get(fn)
            ids = (r["room_id"], r["action_id"], r["param_id"])
            if t is not None and ids == tuple(t):
                b["exec_correct"] += 1
            else:
                b["mis_exec"] += 1
        out[col] = {k: dict(v) for k, v in sorted(buckets.items())}
    return out


def sweep_room(pred, truth, thresholds, structured=True):
    rows = []
    for t in thresholds:
        thr = {"room": t, "action": 0.55, "param": 0.55}
        res = evaluate(pred, truth, thr, structured=structured)
        rows.append({
            "room_thr": t,
            "exec_correct": res["counts"]["exec_correct"],
            "mis_exec": res["counts"]["mis_exec"],
            "reject": res["counts"]["reject"],
        })
    return rows


# ==========================================================================
# 输出
# ==========================================================================
def fmt_pct(v):
    return f"{v * 100:.1f}%"


def render_md(name, res, groups, sweep):
    c, r = res["counts"], res["rates"]
    lines = [f"# 评估报告 · {name}", ""]
    lines.append(f"- 样本数 {res['n']}，阈值 "
                 f"{res['thresholds']['room']:.2f}/"
                 f"{res['thresholds']['action']:.2f}/"
                 f"{res['thresholds']['param']:.2f}")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 正确执行 | {c['exec_correct']} ({fmt_pct(r['exec_correct'])}) |")
    lines.append(f"| **误执行** | **{c['mis_exec']} ({fmt_pct(r['mis_exec'])})** |")
    lines.append(f"| 拒识 | {c['reject']} ({fmt_pct(r['reject'])}) |")
    if c["reject_reasons"]:
        lines.append("| 拒识原因 | "
                     + "，".join(f"{k}={v}" for k, v in
                                sorted(c["reject_reasons"].items(),
                                       key=lambda kv: -kv[1]))
                     + " |")
    a = res["acc"]
    lines.append(f"| 三头 argmax（room/action/param/joint） | "
                 f"{fmt_pct(a['room'])} / {fmt_pct(a['action'])} / "
                 f"{fmt_pct(a['param'])} / {fmt_pct(a['joint'])} |")
    m = res["margin"]
    if m["wrong_mean"] is not None:
        lines.append(f"| 房间 top1-top2 margin（对/错） | "
                     f"{m['correct_mean']:.3f} / {m['wrong_mean']:.3f} |")
    lines.append("")

    mat = res["room_confusion"]["matrix"]
    labels = res["room_confusion"]["truth_labels"]
    lines.append("## 房间混淆（真值行 × 预测列）")
    lines.append("")
    lines.append("| 真值\\预测 | " + " | ".join(labels) + " |")
    lines.append("| --- |" + " --- |" * len(labels))
    for i, row in enumerate(mat):
        lines.append(f"| {labels[i]} | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")

    if groups:
        lines.append("## 分组")
        for col, buckets in groups.items():
            lines.append("")
            lines.append(f"**{col}**")
            lines.append("")
            lines.append("| 取值 | n | 正确执行 | 误执行 | 拒识 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for k, b in buckets.items():
                lines.append(f"| {k} | {b['n']} | {b['exec_correct']} | "
                             f"{b['mis_exec']} | {b['reject']} |")
    if sweep:
        lines.append("")
        lines.append("## room 阈值扫描（action/param 固定 0.55）")
        lines.append("")
        lines.append("| room 阈值 | 正确执行 | 误执行 | 拒识 |")
        lines.append("| --- | --- | --- | --- |")
        for s in sweep:
            lines.append(f"| {s['room_thr']:.2f} | {s['exec_correct']} | "
                         f"{s['mis_exec']} | {s['reject']} |")
    if res["mis_exec_samples"]:
        lines.append("")
        lines.append("## 误执行样本")
        lines.append("")
        for w in res["mis_exec_samples"]:
            t2 = w["room_top2"]
            lines.append(f"- `{w['audio']}`：{w['truth']} → **{w['pred']}**，"
                         f"置信 {w['confidence']:.3f}，"
                         f"room top2 {t2[0]['text']} {t2[0]['prob']:.3f} / "
                         f"{t2[1]['text']} {t2[1]['prob']:.3f}，"
                         f"margin {w['room_margin']:+.3f}")
    return "\n".join(lines) + "\n"


def parse_pred_args(items):
    out = []
    for item in items:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            path = item
            name = os.path.splitext(os.path.basename(path))[0]
        out.append((name, path))
    return out


def main():
    p = argparse.ArgumentParser(description="真实域统一评估口径")
    p.add_argument("--pred", action="append", required=True,
                   help="NAME=PATH，可重复；PATH 为 s6_infer --format json 的产物")
    p.add_argument("--labels", default="", help="真值 CSV（audio_path + 三列 id）")
    p.add_argument("--dump-dir", default="",
                   help="或 mic_dump* 目录（每条 utt_*.json，真值在 label 文本里）")
    p.add_argument("--group-by", default="",
                   help="逗号分隔的分组列，如 distance,rhythm,voice")
    p.add_argument("--thr-room", type=float, default=config.THRESHOLDS["room"])
    p.add_argument("--thr-action", type=float, default=config.THRESHOLDS["action"])
    p.add_argument("--thr-param", type=float, default=config.THRESHOLDS["param"])
    p.add_argument("--sweep-room", default="0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
                   help="room 阈值扫描点，留空则不扫")
    p.add_argument("--no-structured", action="store_true",
                   help="关闭动作-参数强绑定的结构化解码")
    p.add_argument("--out-json", default="")
    p.add_argument("--out-md", default="")
    args = p.parse_args()

    if bool(args.labels) == bool(args.dump_dir):
        p.error("--labels 与 --dump-dir 二选一")

    if args.labels:
        truth, meta = load_truth_csv(args.labels)
        source = args.labels
    else:
        truth, meta = load_truth_dump(args.dump_dir)
        source = args.dump_dir

    thr = {"room": args.thr_room, "action": args.thr_action,
           "param": args.thr_param}
    structured = not args.no_structured
    cols = [c.strip() for c in args.group_by.split(",") if c.strip()]
    sweep_pts = common.parse_float_list(args.sweep_room)

    report = {"truth_source": source, "thresholds": thr, "runs": {}}
    md_parts = []
    for name, path in parse_pred_args(args.pred):
        pred = load_pred(path)
        missing = sorted(set(pred) - set(truth))
        res = evaluate(pred, truth, thr, structured=structured)
        groups = group_report(pred, truth, meta, cols, thr, structured=structured)
        sweep = sweep_room(pred, truth, sweep_pts, structured=structured) \
            if sweep_pts else []
        report["runs"][name] = {
            "pred": path,
            "missing_truth": missing,
            "summary": res,
            "groups": groups,
            "sweep_room": sweep,
        }
        md = render_md(name, res, groups, sweep)
        md_parts.append(md)
        print(md)
        if missing:
            print(f"[警告] {len(missing)} 条预测找不到真值，已按 OOD 计入")

    if args.out_json:
        common.write_json(args.out_json, report)
        print(f"已写 {args.out_json}")
    if args.out_md:
        common.ensure_dir(os.path.dirname(os.path.abspath(args.out_md)))
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md_parts))
        print(f"已写 {args.out_md}")


if __name__ == "__main__":
    main()
