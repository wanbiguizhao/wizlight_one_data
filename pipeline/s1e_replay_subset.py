# -*- coding: utf-8 -*-
"""技能1e：从合成底座语料里按 (房间 × 动作) 均衡抽样「回放子集」。

用途
----
两阶段微调（合成底座 -> 真人微调）时，纯真人续训容易冲掉合成先验、造成类别
塌缩。回放子集就是保留一小部分合成样本随微调一起训，在学真人信道的同时反复
见到原有指令类别，缓解遗忘。

抽样口径
--------
* 按 ``(room_id, action_id)`` 分组，每组打乱后取 ``--per-cell`` 条；
  组内不足则全取，保证小样本房间/动作不被丢；
* 不按文本去重，保留不同 voice / rate / variant_idx 的多样性；
* 输出 CSV 与 ``s1_tts/labels.csv`` 同 schema，可直接作为 ``s1d --synth`` 输入。

用法
----
    python pipeline/s1e_replay_subset.py \
        --synth pipeline/build/s1_tts/labels.csv \
        --per-cell 75 --seed 42 \
        --out pipeline/build/ft_replay/labels.csv
"""

import argparse
import csv
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import common  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="合成回放子集均衡抽样")
    p.add_argument("--synth", required=True, help="合成 labels.csv")
    p.add_argument("--per-cell", type=int, default=75,
                   help="每个 (房间,动作) 单元抽样条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True, help="回放子集 labels.csv 输出路径")
    args = p.parse_args(argv)

    rows = common.read_csv(args.synth)
    synth_dir = os.path.dirname(os.path.abspath(args.synth))
    groups = defaultdict(list)
    for r in rows:
        key = (r["room_id"].strip(), r["action_id"].strip())
        groups[key].append(r)

    rng = random.Random(args.seed)
    picked = []
    for key, items in sorted(groups.items()):
        rng.shuffle(items)
        for r in items[: args.per_cell]:
            new = dict(r)
            # 子集 CSV 与合成原目录不同位，audio_path 先解析成绝对源 wav，
            # 交由 s1d 按合并目录再换算相对路径，避免按子集目录误找 wav。
            rel = new["audio_path"]
            if not os.path.isabs(rel):
                rel = os.path.join(synth_dir, rel)
            rel = os.path.abspath(rel)
            if not os.path.exists(rel):
                continue
            new["audio_path"] = rel
            picked.append(new)

    fieldnames = list(rows[0].keys()) if rows else []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    common.write_csv(args.out, picked, fieldnames)

    print(f"合成原始 {len(rows)} 条，{len(groups)} 个房间×动作单元；"
          f"回放子集 {len(picked)} 条（每单元 ≤{args.per_cell}）")
    print(f"已写: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
