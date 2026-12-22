# -*- coding: utf-8 -*-
"""技能1g：按动作（及可选后端）过滤 labels.csv，产出子集标签表。

用途
----
pilot 探索线：真实录音只有 open/close，想要一个「只认得开灯/关灯」的专用模型时，
从合成 + 真人混合标签表里剔掉 brighten/darken/set_mode 行，保留动作子集。
负样本由 s2 自动生成，不在本表内。

用法
----
  # 只留开灯/关灯（按动作码）
  python pipeline/s1g_filter_labels.py \
      --labels pipeline/build/mixed_quota/labels.csv \
      --action open,close \
      --out pipeline/build/oc_only/labels.csv

  # 同时只保留某个后端（如 esp32_human）
  python pipeline/s1g_filter_labels.py --labels in.csv --action open,close \
      --backend esp32_human --out out.csv
"""

import argparse
import collections
import os
import sys

import common
import slots


def build_parser():
    p = argparse.ArgumentParser(description="按动作/后端过滤 labels.csv")
    p.add_argument("--labels", required=True, help="输入标签表（s1d 合并产物或 s1 产物）")
    p.add_argument("--out", required=True, help="输出子集标签表")
    p.add_argument("--action", default="",
                   help="逗号分隔动作码，对齐 slots.ACTION_ID；留空不过滤动作")
    p.add_argument("--backend", default="",
                   help="逗号分隔 backend 标记；留空不过滤后端")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)

    rows = common.read_csv(os.path.abspath(args.labels))
    wanted_actions = {a.strip() for a in args.action.split(",") if a.strip()}
    wanted_ids = {slots.ACTION_ID[a] for a in wanted_actions} if wanted_actions \
        else None
    wanted_backends = {b.strip() for b in args.backend.split(",") if b.strip()} \
        or None

    kept, dropped = [], collections.Counter()
    for r in rows:
        aid = int(r["action_id"])
        backend = (r.get("backend") or "").strip()
        if wanted_ids is not None and aid not in wanted_ids:
            dropped[f"action={slots.ACTION_TEXT_BY_ID[aid]}"] += 1
            continue
        if wanted_backends is not None and backend not in wanted_backends:
            dropped[f"backend={backend or '?'}"] += 1
            continue
        kept.append(r)

    print(f"输入 {len(rows)} 行 -> 保留 {len(kept)} 行，剔除 {sum(dropped.values())} 行")
    for reason, n in dropped.most_common():
        print(f"    {n:>5}  {reason}")
    by_action = collections.Counter(r["action_id"] for r in kept)
    print("保留动作分布:", {
        slots.ACTION_TEXT_BY_ID[int(k)]: v for k, v in by_action.items()})

    if not args.dry_run:
        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        common.write_csv(out_path, kept)
        print(f"已写: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
