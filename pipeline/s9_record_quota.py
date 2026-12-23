# -*- coding: utf-8 -*-
"""技能9：真实正向语料采集配额（只生成清单，不录音）。

为什么按"会话"切分而不是一条大清单
----------------------------------
同一句"打开主卧的灯"要按「说话人 × 距离 × 底噪」各录一遍，如果写成一条扁平清单：

* 录音者看不出这一遍该站 0.5 m 还是 3 m、该不该开电视；
* ``s1c_record_real.py --resume`` 按文本匹配，重复文本会被当成"已录过"整批跳过。

所以按 **一个会话 = 一个说话人 + 一种距离 + 一种底噪** 切文件，
会话内文本天然唯一（组合 × 句式各不相同），既可直接续录，也便于现场按条件摆放。

配额矩阵
--------
训练（S1–S3）：每个说话人录 3 个会话 —— 近场安静 / 远场安静 / 远场带底噪，
  每种只录句式 0、1（句式 2 整类留出）；
评测：S1–S3 只补「近场安静 + 句式 2」用于测**措辞泛化**；
      S4 整人留出，录近场/远场安静 × 全部句式，用于测**换人泛化**。

远场安静 vs 远场带底噪 才能把「距离」和「噪声」两个因素拆开——
2026-12-23 实测里 4/5 的房间错都落在远场+停顿，距离和噪声不能再混在一起。

产物
----
* ``quota.csv``：一行一句，含 session / split / speaker / distance / conditions / 三列 id / 文本；
* ``sessions/*.txt``：每个会话一个 ``s1c_record_real.py --script`` 可直接读的文件（显式标签）；
* ``summary.json``：按 split / speaker / 会话 / 房间 / 动作 的对账表。

用法
----
  python pipeline/s9_record_quota.py --out-dir pipeline/build/record_quota
  python pipeline/s9_record_quota.py --repeats 2          # 每句录两遍
  python pipeline/s9_record_quota.py --holdout-speaker S4 --speakers 5
"""

import argparse
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import common        # noqa: E402
import slots         # noqa: E402
import textgen       # noqa: E402

ROOM_CODE = {i: code for i, (code, _) in enumerate(slots.ROOMS)}
ACTION_CODE = {i: code for i, (code, _) in enumerate(slots.ACTIONS)}
PARAM_CODE = {i: code for i, (code, _) in enumerate(slots.PARAMS)}

NEAR = "近0.5m"
FAR = "远2-3m"
QUIET = "quiet"
NOISE = "noise"


def build_sessions(args):
    """会话 = 说话人 + 距离 + 底噪 + 句式集合。"""
    train_speakers = [f"S{i + 1}" for i in range(args.speakers)
                      if f"S{i + 1}" != args.holdout_speaker]
    sessions = []
    for spk in train_speakers:
        for distance, cond in ((NEAR, QUIET), (FAR, QUIET), (FAR, NOISE)):
            sessions.append({
                "split": "train", "speaker": spk, "distance": distance,
                "conditions": cond,
                "wordings": list(range(args.wordings - 1)),
            })
    # 措辞留出：只补近场安静，保持与训练同一说话人的可比性
    for spk in train_speakers:
        sessions.append({
            "split": "eval", "speaker": spk, "distance": NEAR,
            "conditions": QUIET, "wordings": [args.holdout_wording],
        })
    # 换人留出：整人、全部句式、近远各一
    for distance in (NEAR, FAR):
        sessions.append({
            "split": "eval", "speaker": args.holdout_speaker,
            "distance": distance, "conditions": QUIET,
            "wordings": list(range(args.wordings)),
        })
    for s in sessions:
        s["session_id"] = (f"{s['split']}_{s['speaker']}_"
                           f"{'near' if s['distance'] == NEAR else 'far'}_"
                           f"{s['conditions']}")
    return sessions


def build_rows(sessions, args):
    rows = []
    for s in sessions:
        for room_id, action_id, param_id in slots.iter_legal_combos():
            variants = textgen.generate_variants(room_id, action_id, param_id,
                                                 with_fillers=False)
            if max(s["wordings"]) >= len(variants):
                raise ValueError(
                    f"组合 {slots.describe(room_id, action_id, param_id)} "
                    f"只有 {len(variants)} 条句式，不足以支持句式下标 "
                    f"{max(s['wordings'])}")
            for w_idx in s["wordings"]:
                for rep in range(args.repeats):
                    rows.append({
                        "session_id": s["session_id"],
                        "split": s["split"],
                        "speaker": s["speaker"],
                        "distance": s["distance"],
                        "conditions": s["conditions"],
                        "wording": w_idx,
                        "repeat": rep,
                        "room_id": room_id,
                        "action_id": action_id,
                        "param_id": param_id,
                        "room": slots.ROOM_TEXT_BY_ID[room_id],
                        "action": slots.ACTION_TEXT_BY_ID[action_id],
                        "param": slots.PARAM_TEXT_BY_ID[param_id],
                        "text": variants[w_idx],
                    })
    for i, row in enumerate(rows):
        row["quota_id"] = f"R{i + 1:04d}"
    return rows


def write_session(path, session_id, rows):
    """s1c_record_real 写法 1：文本 TAB room TAB action TAB param。"""
    common.ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# session {session_id} | {rows[0]['speaker']} | "
                f"{rows[0]['distance']} | {rows[0]['conditions']}\n")
        f.write("# 用法：python pipeline/s1c_record_real.py --script "
                f"{path.replace(os.sep, '/')} --manual-stop\n")
        for row in rows:
            f.write("\t".join([
                row["text"],
                ROOM_CODE[row["room_id"]],
                ACTION_CODE[row["action_id"]],
                PARAM_CODE[row["param_id"]],
            ]) + "\n")
    return path


def main():
    p = argparse.ArgumentParser(description="生成真实正向语料采集配额（按会话切文件）")
    p.add_argument("--out-dir", default=os.path.join(HERE, "build", "record_quota"))
    p.add_argument("--speakers", type=int, default=4, help="说话人个数（S1..Sn）")
    p.add_argument("--holdout-speaker", default="S4",
                   help="整人留出、只做评测的说话人")
    p.add_argument("--wordings", type=int, default=3,
                   help="每个组合启用几条不同句式")
    p.add_argument("--holdout-wording", type=int, default=2,
                   help="整类留出的句式下标（0 起）")
    p.add_argument("--repeats", type=int, default=1, help="每格重复遍数")
    args = p.parse_args()

    if not 1 <= args.holdout_wording < args.wordings:
        p.error("--holdout-wording 必须在 [1, --wordings) 区间内")

    sessions = build_sessions(args)
    rows = build_rows(sessions, args)

    os.makedirs(args.out_dir, exist_ok=True)
    quota_csv = common.write_csv(os.path.join(args.out_dir, "quota.csv"), rows)

    sess_dir = os.path.join(args.out_dir, "sessions")
    by_session = {}
    for row in rows:
        by_session.setdefault(row["session_id"], []).append(row)
    written = []
    for sid, items in sorted(by_session.items()):
        written.append(write_session(os.path.join(sess_dir, f"{sid}.txt"), sid, items))

    def tally(items, key):
        return dict(sorted(Counter(r[key] for r in items).items()))

    summary = {
        "total": len(rows),
        "train": sum(1 for r in rows if r["split"] == "train"),
        "eval": sum(1 for r in rows if r["split"] == "eval"),
        "sessions": {sid: len(v) for sid, v in sorted(by_session.items())},
        "by_split": tally(rows, "split"),
        "by_speaker": tally(rows, "speaker"),
        "by_distance": tally(rows, "distance"),
        "by_conditions": tally(rows, "conditions"),
        "by_room": tally(rows, "room"),
        "by_action": tally(rows, "action"),
        "by_param": tally(rows, "param"),
        "holdout": {"speaker": args.holdout_speaker,
                    "wording": args.holdout_wording},
        "args": vars(args),
    }
    common.write_json(os.path.join(args.out_dir, "summary.json"), summary)

    print(f"配额总数 {len(rows)}｜训练 {summary['train']} / 评测 {summary['eval']}｜"
          f"{len(by_session)} 个会话")
    print(f"  按说话人：{summary['by_speaker']}")
    print(f"  按距离：{summary['by_distance']}")
    print(f"  按底噪：{summary['by_conditions']}")
    print(f"  按房间：{summary['by_room']}")
    print(f"  按动作：{summary['by_action']}")
    print(f"已写：{quota_csv}")
    print(f"已写：{sess_dir}{os.sep}*.txt（{len(written)} 个会话脚本）")


if __name__ == "__main__":
    main()
