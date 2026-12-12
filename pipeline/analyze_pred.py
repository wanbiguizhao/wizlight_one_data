#!/usr/bin/env python3
"""预测归因分析：把 s6_infer 的输出 CSV 与 s2 的 *_samples.csv 对齐，
输出逐头准确率、三头联合、按文本/房间聚合的错误明细与房间混淆对。
可选按有效帧数做时长分析，用来验证「句子太长被满窗截断」这类假设。

典型用法：
    python pipeline/analyze_pred.py build/synth_test_pred.csv \
        --samples build/s2_dataset/test_samples.csv
    python pipeline/analyze_pred.py build/synth_test_pred.csv \
        --samples build/s2_dataset/test_samples.csv \
        --labels build/s1_tts/labels.csv \
        --lens build/s2_dataset/test_len.npy
"""
import argparse
import collections
import csv
import os

import numpy as np

import config
import slots


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key_of(path):
    return os.path.basename(str(path or "").replace("\\", "/"))


def name_of(table, index, invalid_id):
    index = int(index)
    if index < 0 or index >= invalid_id:
        return "<无效>"
    return table[index]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pred", help="s6_infer 输出的 CSV（--out xxx.csv）")
    p.add_argument("--samples", required=True, help="s2 的 {split}_samples.csv")
    p.add_argument("--top", type=int, default=20, help="错误表最多列几行")
    p.add_argument("--thr", type=float, default=0.0,
                   help="只统计 confidence >= thr 的预测（默认 0，全部）")
    p.add_argument("--labels", default="",
                   help="s1 的 labels.csv，用来补 voice/rate/instruct_tag 等字段做分组")
    p.add_argument("--group", default="",
                   help="按这些列分组统计准确率，逗号分隔（如 rate,instruct_tag）；"
                        "给了 --labels 时默认 rate,instruct_tag")
    p.add_argument("--lens", default="",
                   help="s2 的 {split}_len.npy（每条的有效帧数），用来做时长/截断分析")
    p.add_argument("--cap", type=int, default=int(config.FEATURE["max_frames"]),
                   help="满窗帧数上限，>= cap 视为被截断（默认取 config.FEATURE.max_frames）")
    args = p.parse_args(argv)

    extra = {}
    if args.labels:
        for row in read_rows(args.labels):
            extra[key_of(row.get("audio_path"))] = row
    group_cols = [c.strip() for c in args.group.split(",") if c.strip()]
    if not group_cols and args.labels:
        group_cols = ["rate", "instruct_tag"]

    # 同一批音频可能有多条记录（增强副本/重复录音），按 CSV 顺序逐条配对
    pool = collections.defaultdict(collections.deque)
    n_samples = 0
    for idx, row in enumerate(read_rows(args.samples)):
        pool[key_of(row.get("audio_path"))].append((idx, row))
        n_samples = idx + 1

    pairs = []
    unmatched = 0
    for row in read_rows(args.pred):
        if float(row.get("confidence") or 0.0) < args.thr:
            continue
        if int(row.get("room_id") or -1) < 0:
            continue
        bucket = pool.get(key_of(row.get("audio")))
        if not bucket:
            unmatched += 1
            continue
        idx, sample = bucket.popleft()
        pairs.append((idx, sample, row))

    if not pairs:
        raise SystemExit("没有可对齐的预测行，检查 --samples 与 pred 是否为同一批音频")

    n = len(pairs)
    ok = {"room": 0, "action": 0, "param": 0}
    joint = 0
    by_text = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    by_room = collections.defaultdict(lambda: [0, 0])
    room_conf = collections.Counter()
    by_group = collections.defaultdict(
        lambda: {"n": 0, "joint": 0, "room": 0, "action": 0, "param": 0})
    wrong_triplet = collections.Counter()
    len_rows = []

    for idx, sample, pred in pairs:
        hits = {}
        for head in ok:
            truth = int(sample.get(f"{head}_id") or 0)
            guess = int(pred.get(f"{head}_id") or -1)
            hits[head] = truth == guess
            ok[head] += int(hits[head])
        all_ok = all(hits.values())
        joint += int(all_ok)

        text = (sample.get("text") or "").strip() or "<负样本>"
        slot = by_text[text]
        slot[0] += int(all_ok)
        slot[1] += 1
        if not all_ok:
            slot[2][f"{pred.get('room_text', '?')}/{pred.get('action_text', '?')}"
                    f"/{pred.get('param_text', '?')}"] += 1

        room = name_of(slots.ROOM_TEXT_BY_ID, sample.get("room_id") or 0,
                       slots.INVALID_ROOM)
        group = by_room[room]
        group[0] += int(all_ok)
        group[1] += 1

        truth_room = int(sample.get("room_id") or 0)
        guess_room = int(pred.get("room_id") or -1)
        if truth_room != guess_room:
            room_conf[(room, name_of(slots.ROOM_TEXT_BY_ID, guess_room,
                                     slots.INVALID_ROOM))] += 1

        gval = None
        if group_cols:
            src = extra.get(key_of(sample.get("audio_path"))) or {}
            gval = " | ".join(str(src.get(c, "?")) for c in group_cols)
            group = by_group[gval]
            group["n"] += 1
            group["joint"] += int(all_ok)
            for head, hit in hits.items():
                group[head] += int(hit)
        if not all_ok:
            wrong_triplet[f"{pred.get('room_text', '?')}/{pred.get('action_text', '?')}"
                          f"/{pred.get('param_text', '?')}"] += 1
        len_rows.append((idx, int(all_ok), hits, gval))

    print(f"对齐样本 {n} 条（未匹配预测 {unmatched} 条）")
    if args.labels:
        matched = sum(1 for _, s, _ in pairs if key_of(s.get("audio_path")) in extra)
        print(f"  labels 匹配 {matched}/{n} 条（0 说明 --labels 与这批音频不是同一份语料）")
    print(f"  房间    {ok['room']}/{n} = {ok['room'] / n:.3f}")
    print(f"  操作    {ok['action']}/{n} = {ok['action'] / n:.3f}")
    print(f"  参数    {ok['param']}/{n} = {ok['param'] / n:.3f}")
    print(f"  三头联合 {joint}/{n} = {joint / n:.3f}")

    print("\n按房间分组（三头全对）")
    for room, (good, total) in sorted(by_room.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f"  {room:<6} {good}/{total} = {good / total:.3f}")

    if room_conf:
        print("\n房间混淆（真值 -> 预测）")
        for (truth, guess), count in room_conf.most_common(8):
            print(f"  {truth} -> {guess}  ×{count}")

    bad = [(t, v) for t, v in by_text.items() if v[0] < v[1]]
    bad.sort(key=lambda kv: (-(kv[1][1] - kv[1][0]), kv[0]))
    if bad:
        print(f"\n按文本（只列有错的，错误数降序，最多 {args.top} 行）")
        for text, (good, total, wrong) in bad[:args.top]:
            top = "、".join(f"{k}×{v}" for k, v in wrong.most_common(3))
            print(f"  {text:<26} 全对 {good}/{total}   {top}")

    if wrong_triplet:
        print("\n错误预测最集中的组合（房间/操作/参数）")
        for combo, count in wrong_triplet.most_common(10):
            print(f"  {combo}  ×{count}")

    if group_cols and by_group:
        print(f"\n按 {' + '.join(group_cols)} 分组")
        print(f"  {'取值':<24} {'条数':>5} {'房间':>6} {'操作':>6} {'参数':>6} {'联合':>6}")
        for value, g in sorted(by_group.items(), key=lambda kv: kv[1]["joint"] / kv[1]["n"]):
            print(f"  {value:<24} {g['n']:>5} {g['room'] / g['n']:>6.3f} "
                  f"{g['action'] / g['n']:>6.3f} {g['param'] / g['n']:>6.3f} "
                  f"{g['joint'] / g['n']:>6.3f}")

    if args.lens and len_rows:
        _report_lengths(args, len_rows, n_samples)
    return 0


def _report_lengths(args, len_rows, n_samples):
    """时长/截断分析：回答「某类样本是不是更长、长到被满窗截断」。"""
    lens = np.load(args.lens)
    if lens.size < n_samples:
        print(f"\n[时长分析] {args.lens} 只有 {lens.size} 条，样本表 {n_samples} 条，跳过")
        return
    cap = int(args.cap)
    rec = [(int(lens[idx]), ok, hits, gval) for idx, ok, hits, gval in len_rows]
    frames = np.array([r[0] for r in rec], dtype=np.float32)

    def rate(rows, head=None):
        if not rows:
            return "—"
        if head is None:
            good = sum(r[1] for r in rows)
            return f"{good}/{len(rows)} = {good / len(rows):.3f}"
        return f"{sum(int(r[2][head]) for r in rows) / len(rows):.3f}"

    print(f"\n时长分析（有效帧 × 10 ms，满窗上限 {cap} 帧 = {cap / 100:.2f} s）")
    p10, p50, p90 = np.percentile(frames, [10, 50, 90])
    print(f"  有效帧 P10/P50/P90 = {p10:.0f} / {p50:.0f} / {p90:.0f} 帧"
          f"（{p50 / 100:.2f} s），最长 {int(frames.max())} 帧")
    hit = [r for r in rec if r[0] >= cap - 1]
    far = [r for r in rec if r[0] < cap - 1]
    print(f"  触及上限 {len(hit)} 条（{len(hit) / len(rec):.1%}）："
          f"联合 {rate(hit)} | 房间 {rate(hit, 'room')} "
          f"操作 {rate(hit, 'action')} 参数 {rate(hit, 'param')}")
    print(f"  未触及上限 {len(far)} 条：联合 {rate(far)} | 房间 {rate(far, 'room')} "
          f"操作 {rate(far, 'action')} 参数 {rate(far, 'param')}")

    edges = [0, 64, 128, 192, 256, 320, 384, 1 << 30]
    print("\n按有效帧分桶（帧数少 = 说话快/句子短）")
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = [r for r in rec if lo <= r[0] < hi]
        if not rows:
            continue
        label = f"{lo / 100:.2f}-{hi / 100:.2f}s" if hi < (1 << 30) else f">={lo / 100:.2f}s"
        print(f"  {label:<14} {len(rows):>5} 条  联合 {rate(rows)}  "
              f"房间 {rate(rows, 'room')} 操作 {rate(rows, 'action')} "
              f"参数 {rate(rows, 'param')}")

    if any(r[3] for r in rec):
        by_g = collections.defaultdict(list)
        for r in rec:
            by_g[r[3] or "?"].append(r)
        print("\n各分组时长与截断（帧数中位数 / 触及上限比例）")
        for gval, rows in sorted(by_g.items(),
                                 key=lambda kv: kv[1] and np.median([r[0] for r in kv[1]])):
            med = float(np.median([r[0] for r in rows]))
            hit_n = sum(1 for r in rows if r[0] >= cap - 1)
            print(f"  {gval:<26} {len(rows):>5} 条  {med:>5.0f} 帧 "
                  f"（{med / 100:.2f} s）  触及上限 {hit_n}/{len(rows)}  "
                  f"联合 {rate(rows)}")


if __name__ == "__main__":
    import sys
    sys.exit(main())
