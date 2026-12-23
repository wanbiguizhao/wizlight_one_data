# -*- coding: utf-8 -*-
"""技能1h：训练标签类别平衡（重采样，不重新合成 TTS）。

定位
----
现行合成集在房间/动作上先验不均（主卧/次卧/切模式过代表，客厅/餐厅/走廊/开灯偏少），
房间头容易偏向大数类。本脚本在**标签层**对 train 合成行做受控重采样：
  * 只重采样锁定划分里 split=train 的合成行；val/test 行与真实行**原样保留**，
    保证新旧两次训练用同一份验证/测试卷子，指标可比；
  * 不重合成 wav：多数类随机下采样丢弃多余行，少数类按种子循环复制到目标量
    （复制行在 s2 会拿到不同增强副本，基线重复度可控）；
  * 真实后端（esp32_human）不参与重采样，其 ×10 加权仍由 s3 的 --real-weight 负责。

用法
----
  # 先看平衡计划，不写文件
  python pipeline/s1h_balance_labels.py \
      --labels build/mixed_quota/labels.csv \
      --locked-split build/s2_mixed_real/split_texts.csv --dry-run

  # 正式生成平衡标签
  python pipeline/s1h_balance_labels.py \
      --labels build/mixed_quota/labels.csv \
      --locked-split build/s2_mixed_real/split_texts.csv \
      --out build/balanced_quota/labels.csv

参数
  --axis   room_action（默认，按 房间×动作 格子平衡）| room | action
  --target median（各组中位数，默认）| min | max | 整数 N
  --mode   both（默认：多数下采样 + 少数复制）| downsample | upsample
"""

import argparse
import collections
import csv
import json
import os
import statistics
import sys

import common
import config
import slots


def axis_key(row, axis):
    r, a, p = int(row["room_id"]), int(row["action_id"]), int(row["param_id"])
    if axis == "room":
        return (r,)
    if axis == "action":
        return (a,)
    return (r, a)


def group_target(counts, target):
    vals = list(counts.values())
    if target == "median":
        return int(round(statistics.median(vals)))
    if target == "min":
        return min(vals)
    if target == "max":
        return max(vals)
    return int(target)


def dist(rows, key):
    c = collections.Counter(str(k) for k in rows)
    return dict(sorted(c.items()))


def run(args):
    labels_path = os.path.abspath(args.labels)
    locked_path = os.path.abspath(args.locked_split) if args.locked_split else ""
    out_path = os.path.abspath(args.out)

    rows = common.read_csv(labels_path)
    split_map = {}
    if locked_path and os.path.exists(locked_path):
        split_map = {r["text"]: r["split"] for r in common.read_csv(locked_path)}

    real_rows, synth_rows = [], []
    for r in rows:
        if (r.get("backend") or "") == args.real_backend:
            real_rows.append(r)
        else:
            synth_rows.append(r)

    train_synth, kept_synth = [], []
    for r in synth_rows:
        sp = split_map.get(r["text"], "train")
        if sp == "train":
            train_synth.append(r)
        else:
            kept_synth.append(r)   # val / test：原样保留

    groups = collections.defaultdict(list)
    for r in train_synth:
        groups[axis_key(r, args.axis)].append(r)

    target = group_target({k: len(v) for k, v in groups.items()}, args.target)
    rng = __import__("numpy").random.default_rng(args.seed)

    balanced_train = []
    n_dropped = n_dup = 0
    plan = {}
    for key, grp in sorted(groups.items()):
        grp = list(grp)
        rng.shuffle(grp)
        n = len(grp)
        if n > target and args.mode in ("both", "downsample"):
            picked = grp[:target]
            n_dropped += n - target
        elif n < target and args.mode in ("both", "upsample"):
            picked = []
            for i in range(target):
                picked.append(grp[i % n])
            n_dup += target - n
        else:
            picked = grp
        plan[str(key)] = {"before": n, "after": len(picked), "target": target}
        balanced_train.extend(picked)

    rng.shuffle(balanced_train)
    out_rows = balanced_train + kept_synth + real_rows

    def snapshot(rs):
        return {
            "room": dist([r["room_id"] for r in rs], None),
            "action": dist([r["action_id"] for r in rs], None),
            "room_action": dist(
                [(r["room_id"], r["action_id"]) for r in rs], None),
        }

    report = {
        "source_labels": labels_path,
        "locked_split": locked_path,
        "axis": args.axis,
        "target": args.target,
        "target_value": target,
        "mode": args.mode,
        "seed": args.seed,
        "real_backend": args.real_backend,
        "before": {
            "total": len(rows),
            "synth": len(synth_rows),
            "real": len(real_rows),
            "train_synth": len(train_synth),
            "kept_synth_non_train": len(kept_synth),
            "dist": snapshot(rows),
        },
        "after": {
            "total": len(out_rows),
            "synth": len(balanced_train) + len(kept_synth),
            "real": len(real_rows),
            "train_synth": len(balanced_train),
            "dist": snapshot(out_rows),
        },
        "dropped_rows": n_dropped,
        "duplicated_rows": n_dup,
        "group_plan": plan,
        "note": "仅 train 合成行重采样；val/test 与真实行保留。复制行在 s2 走不同增强副本。",
    }

    common.banner("技能1h 标签平衡计划")
    print(f"  轴={args.axis} 目标={args.target}->{target} 模式={args.mode} 种子={args.seed}")
    print(f"  原始 {len(rows)}（合成 {len(synth_rows)} / 真实 {len(real_rows)}）")
    print(f"  train 合成 {len(train_synth)} -> {len(balanced_train)}"
          f"（丢弃 {n_dropped} / 复制 {n_dup}）；非 train 合成保留 {len(kept_synth)}")
    print("  平衡前 train 合成 room×action：")
    for k, v in sorted(plan.items()):
        print(f"    {k}: {v['before']} -> {v['after']}")

    if args.dry_run:
        print("\n[dry-run] 未写文件。")
        return 0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    common.write_csv(out_path, out_rows)
    report_path = os.path.join(os.path.dirname(out_path), "balance_report.json")
    common.write_json(report_path, report)
    print("-" * 78)
    print(f"  已写平衡标签: {out_path}")
    print(f"  平衡报告: {report_path}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="训练标签类别平衡（标签层重采样）")
    p.add_argument("--labels", default=os.path.join(
        config.BUILD_DIR, "mixed_quota", "labels.csv"))
    p.add_argument("--locked-split", default=os.path.join(
        config.BUILD_DIR, "s2_mixed_real", "split_texts.csv"))
    p.add_argument("--out", default=os.path.join(
        config.BUILD_DIR, "balanced_quota", "labels.csv"))
    p.add_argument("--axis", choices=("room_action", "room", "action"),
                   default="room_action")
    p.add_argument("--target", default="median",
                   help="median | min | max | 整数 N")
    p.add_argument("--mode", choices=("both", "downsample", "upsample"),
                   default="both")
    p.add_argument("--real-backend", default="esp32_human")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
