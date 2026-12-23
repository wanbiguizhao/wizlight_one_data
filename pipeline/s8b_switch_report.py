# -*- coding: utf-8 -*-
"""技能8b：开关类（open/close）命令专项准确度对照。

只统计真值动作属于开(0)/关(1) 的样本，把调亮/调暗/切模式等缺类排除在外，
避免缺类拉低或干扰开关类口径。按 basename 对齐概率产物与真值 CSV。

指标口径（与 s8 一致，阈值默认 0.55）：
* head acc：三头 argmax 是否命中真值（不看阈值）；
* 正确执行：过阈值且三头全对；误执行：过阈值但有错；拒识：未过阈值。

用法
----
    python pipeline/s8b_switch_report.py \
        --labels pipeline/build/real_quota/real_eval.csv \
        --pred base=pipeline/build/.../probs_base_tta3.json \
        --pred ft=.../probs_ft_tta3.json \
        --out-md pipeline/build/eval_report/switch.md
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import config  # noqa: E402

SWITCH_ACTIONS = {"0", "1"}
ACTION_TEXT = {"0": "开灯", "1": "关灯"}


def load_truth(path):
    rows = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        fn = os.path.basename(r["audio_path"])
        rows[fn] = r
    return rows


def load_pred(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for rec in d.get("results", []):
        out[os.path.basename(rec["audio"])] = rec
    return out


def evaluate(truth, pred, thr):
    switch = {fn: t for fn, t in truth.items() if t["action_id"].strip() in SWITCH_ACTIONS}
    n = len(switch)
    head = {"room": 0, "action": 0, "param": 0, "joint": 0}
    exec_stat = {"correct": 0, "false": 0, "reject": 0}
    by_action = defaultdict(lambda: {"correct": 0, "false": 0, "reject": 0, "n": 0})
    missing = []
    for fn, t in switch.items():
        rec = pred.get(fn)
        if rec is None:
            missing.append(fn)
            continue
        tr, ta, tp = t["room_id"].strip(), t["action_id"].strip(), t["param_id"].strip()
        pr = str(rec["room"]["id"])
        pa = str(rec["action"]["id"])
        pp = str(rec["param"]["id"])
        head["room"] += pr == tr
        head["action"] += pa == ta
        head["param"] += pp == tp
        joint_ok = (pr == tr and pa == ta and pp == tp)
        head["joint"] += joint_ok
        a = by_action[ta]
        a["n"] += 1
        if not rec.get("valid", False):
            exec_stat["reject"] += 1
            a["reject"] += 1
        elif joint_ok:
            exec_stat["correct"] += 1
            a["correct"] += 1
        else:
            exec_stat["false"] += 1
            a["false"] += 1
    return {"n": n, "head": head, "exec": exec_stat, "by_action": dict(by_action),
            "missing": missing}


def pct(x, n):
    return f"{(100.0 * x / n):.1f}%" if n else "—"


def main(argv=None):
    p = argparse.ArgumentParser(description="开关类命令专项对照")
    p.add_argument("--labels", required=True)
    p.add_argument("--pred", action="append", default=[], help="NAME=probs.json，可重复")
    p.add_argument("--thr-room", type=float, default=config.THRESHOLDS["room"])
    p.add_argument("--thr-action", type=float, default=config.THRESHOLDS["action"])
    p.add_argument("--thr-param", type=float, default=config.THRESHOLDS["param"])
    p.add_argument("--out-md", default="")
    args = p.parse_args(argv)

    truth = load_truth(args.labels)
    models = []
    for item in args.pred:
        name, path = item.split("=", 1)
        models.append((name, load_pred(path)))

    results = [(name, evaluate(truth, pred, None)) for name, pred in models]

    lines = ["# 开关类（开/关灯）专项准确度对照", ""]
    lines.append(f"真值来源：`{os.path.basename(args.labels)}`，阈值 {args.thr_room}/{args.thr_action}/{args.thr_param}")
    lines.append("")
    head_cols = ["模型", "样本", "房间头", "动作头", "参数头", "联合argmax",
                 "正确执行", "误执行", "拒识"]
    lines.append("| " + " | ".join(head_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(head_cols)) + " |")
    for name, r in results:
        n = r["n"]
        h, e = r["head"], r["exec"]
        row = [name, str(n), pct(h["room"], n), pct(h["action"], n),
               pct(h["param"], n), pct(h["joint"], n),
               f"{e['correct']} ({pct(e['correct'], n)})",
               f"{e['false']} ({pct(e['false'], n)})",
               f"{e['reject']} ({pct(e['reject'], n)})"]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## 按动作拆分（正确 / 误执行 / 拒识）")
    for act_id, act_name in ACTION_TEXT.items():
        lines.append(f"### {act_name}")
        lines.append("| 模型 | 样本 | 正确 | 误执行 | 拒识 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, r in results:
            a = r["by_action"].get(act_id, {"n": 0, "correct": 0, "false": 0, "reject": 0})
            lines.append(f"| {name} | {a['n']} | {a['correct']} | {a['false']} | {a['reject']} |")
        lines.append("")

    if any(r["missing"] for _, r in results):
        lines.append("> 注意：存在未对齐样本 " +
                    ", ".join(sorted({fn for _, r in results for fn in r["missing"]})))

    text = "\n".join(lines)
    print(text)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        open(args.out_md, "w", encoding="utf-8").write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
