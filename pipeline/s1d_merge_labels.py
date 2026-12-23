# -*- coding: utf-8 -*-
"""技能1d：合并合成 labels 与真人 pilot labels，产出 s2 可直接读取的混合标签表。

背景
----
s2_build_dataset.py 只接受单个 ``--labels.csv``，音频路径相对该 csv 所在目录解析；
本脚本把两路样本合并成一张表，并把 ``audio_path`` 统一解析成**绝对路径**
（``os.path.join(labels_dir, 绝对路径)`` 会直接保留绝对路径，s2 读得到）。

划分一致性（关键）
----------------
s2 按「文本」分组划分 train/val/test，同一文本的所有版本必须落在同一 split。
真人 pilot 有少量文本与合成文本撞车（同一句话两种音色）；合并后这些行会被
当作同一文本组，s2 划分时天然同组，不会出现真人版进 train、合成版进 test 的泄漏。

评测集隔离
----------
``real_pilot/real_eval.csv`` 是预留对照评测集，**默认不并入**混合训练表，
全程不进训练/校准；需要单独做真实域评测时再单独加载。

用法
----
  # 默认：合成(s1_tts) + 真人(real_pilot/labels.csv) -> build/mixed/labels.csv
  python pipeline/s1d_merge_labels.py

  # 自定义输入/输出
  python pipeline/s1d_merge_labels.py \
      --synth build/s1_tts/labels.csv \
      --real  build/real_pilot/labels.csv \
      --out   build/mixed/labels.csv

  # 只看合并计划，不写文件
  python pipeline/s1d_merge_labels.py --dry-run
"""

import argparse
import collections
import os
import sys

import common
import config
import slots


def resolve_row(row, labels_dir, base_dir, mode="abs"):
    """把 audio_path 解析成路径。

    mode="abs"  : 绝对路径（本机 s2 直接用）；
    mode="rel"  : 相对 base_dir（合并 csv 所在目录）的 POSIX 相对路径，
                  s2 按合并 csv 目录拼回；跨平台上传服务器用。
    返回 (新行, 校验用绝对路径)。
    """
    rel = row["audio_path"].replace("/", os.sep)
    abs_path = rel if os.path.isabs(rel) else os.path.join(labels_dir, rel)
    abs_path = os.path.abspath(abs_path)
    new = dict(row)
    if mode == "rel":
        rel_posix = os.path.relpath(abs_path, base_dir).replace(os.sep, "/")
        new["audio_path"] = rel_posix
    else:
        new["audio_path"] = abs_path
    new["src_relpath"] = row.get("src_relpath", rel)
    return new, abs_path


def load_and_check(path, tag, base_dir, mode):
    if not os.path.exists(path):
        raise SystemExit(f"{tag} 标签文件不存在: {path}")
    rows = common.read_csv(path)
    labels_dir = os.path.dirname(os.path.abspath(path))
    out = []
    skipped = []
    for r in rows:
        try:
            room_id, action_id, param_id = (
                int(r["room_id"]), int(r["action_id"]), int(r["param_id"]))
            if not slots.is_binding_valid(action_id, param_id):
                raise ValueError(f"非法绑定 action={action_id} param={param_id}")
            new, abs_path = resolve_row(r, labels_dir, base_dir, mode)
            if not os.path.exists(abs_path):
                raise FileNotFoundError(f"wav 不存在: {abs_path}")
            new["room_id"], new["action_id"], new["param_id"] = room_id, action_id, param_id
            out.append(new)
        except Exception as exc:
            skipped.append((r.get("audio_path", "?"), str(exc)))
    return out, skipped


def run(args):
    out_path = os.path.abspath(args.out)
    base_dir = os.path.dirname(out_path)
    mode = "rel" if args.rel else "abs"
    synth_rows, synth_bad = load_and_check(os.path.abspath(args.synth), "合成", base_dir, mode)
    # 真人可传多路（旧批 esp32 配额 / mic_pc pilot / 新批板端），各路按自身目录解析
    real_rows, real_bad = [], []
    for rp in args.real:
        part_rows, part_bad = load_and_check(os.path.abspath(rp), "真人", base_dir, mode)
        real_rows.extend(part_rows)
        real_bad.extend(part_bad)

    # 文本撞车统计（s2 按文本同组划分，列出便于核对）
    synth_texts = {r["text"] for r in synth_rows}
    overlap = sorted({r["text"] for r in real_rows if r["text"] in synth_texts})

    mixed = synth_rows + real_rows
    # 去重：同一绝对路径只保留一条（防止重复并入）
    seen, dedup = set(), []
    for r in mixed:
        if r["audio_path"] in seen:
            continue
        seen.add(r["audio_path"])
        dedup.append(r)
    mixed = dedup

    by_backend = collections.Counter(r.get("backend", "?") for r in mixed)
    by_class = collections.Counter(
        f"{r['room_id']}_{r['action_id']}_{r['param_id']}" for r in mixed)

    print("=" * 78)
    print(f"合成 {len(synth_rows)} 条（跳过 {len(synth_bad)}） | "
          f"真人 {len(real_rows)} 条（跳过 {len(real_bad)}） | 合并去重后 {len(mixed)} 条")
    print(f"来源后端分布: {dict(by_backend)}")
    print(f"真人/合成文本撞车 {len(overlap)} 句（s2 按文本同组划分，不构成泄漏）:")
    for t in overlap:
        print(f"    · {t}")
    if synth_bad:
        print(f"[警告] 合成跳过 {len(synth_bad)} 条: {synth_bad[:3]}")
    if real_bad:
        print(f"[警告] 真人跳过 {len(real_bad)} 条: {real_bad[:3]}")

    if args.dry_run:
        print("\n[dry-run] 未写文件。")
        return 0

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    common.write_csv(out_path, mixed)
    print("-" * 78)
    print(f"已写混合标签: {out_path}")
    print(f"类别数: {len(by_class)} | 下一步: "
          f"python pipeline/s2_build_dataset.py --labels {out_path} --out <s2 输出目录>")
    print("提示: real_eval.csv 未并入；它只用于固定真实域对照评测。")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="合并合成 + 真人 labels 为混合训练表")
    p.add_argument("--synth", default=os.path.join(config.S1_OUT, "labels.csv"))
    p.add_argument("--real", nargs="+", default=[os.path.join(
        config.BUILD_DIR, "real_pilot", "labels.csv")],
        help="真人 labels.csv 可传多路，按各自目录解析并去重")
    p.add_argument("--out", default=os.path.join(config.BUILD_DIR, "mixed", "labels.csv"))
    p.add_argument("--rel", action="store_true",
                   help="audio_path 写成相对合并 csv 目录的 POSIX 相对路径（上传 Linux 服务器用）")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
