# -*- coding: utf-8 -*-
"""把 pipeline/textgen.py 的文本导出成 tts_gen 可读的 CSV。

为什么需要这一步
----------------
`tts_gen/tts_cosyvoice3.py` 默认读 `data/template.csv`（text_gen 的语料），
和 `pipeline/s1_gen_tts.py` 用的 `pipeline/textgen.py` **不是同一套文本**。
直接跑 tts_gen，生成的 wav 文本会与 s1 不同。

本脚本从 `pipeline/textgen.py` 取**完全相同**的文本，并补齐 tts_gen / s1b
需要的 `action`、`room_mask`、`mode_mask`、`room_desc`、`mode_name` 等列。
之后：

    python pipeline/s1a_export_cosyvoice_csv.py
    python tts_gen/tts_cosyvoice3.py --csv pipeline/build/cosyvoice_texts.csv ...
    python pipeline/s1b_import_ttsgen.py --manifest .../manifest.csv ...

s1b 会把这些列映射回和 s1 相同的 room/action/param 三头标签。
"""

import argparse
import os
import sys

import common
import config
import slots
import textgen


# action_id -> tts_gen / s1b 使用的动作代码
ACTION_CODE = {
    0: "open",
    1: "close",
    2: "brighten",      # 参数为调亮/调暗时，下面会改成 brighten/darken
    3: "switch_mode",
}


def _mask(length, hot_index):
    return ";".join("1.0" if i == hot_index else "0.0" for i in range(length))


def _action_code(action_id, param_id):
    if action_id == 2:
        return "brighten" if param_id == 1 else "darken"
    return ACTION_CODE[action_id]


def build_rows(max_variants=0, no_fillers=False):
    rows = []
    seen = {}
    legal = 0

    for item in textgen.iter_text_items(with_fillers=False if no_fillers else None):
        if max_variants > 0 and item["variant_idx"] >= max_variants:
            continue
        legal += 1

        room_id = item["room_id"]
        action_id = item["action_id"]
        param_id = item["param_id"]
        slots.label_triplet(room_id, action_id, param_id)   # 再校验一次

        text = item["text"]
        label = (room_id, action_id, param_id)
        if text in seen:
            if seen[text] != label:
                raise SystemExit(
                    f"同一句文本对应了两个标签，拒绝导出：{text!r} "
                    f"{seen[text]} vs {label}"
                )
            continue
        seen[text] = label

        action_code = _action_code(action_id, param_id)
        room_desc = slots.ROOM_TEXT_BY_ID[room_id]
        mode_name = slots.PARAM_TEXT_BY_ID[param_id] if action_id == 3 else ""
        act_text = slots.ACTION_TEXT_BY_ID[action_id]

        mode_mask = _mask(len(slots.PARAMS) - 3, param_id - 3) if action_id == 3 else "0.0;0.0;0.0"
        required_words = [act_text, room_desc]
        if mode_name:
            required_words.append(mode_name)

        rows.append({
            "text": text,
            "action": action_code,
            "room_mask": _mask(len(slots.ROOMS), room_id),
            "mode_mask": mode_mask,
            "act_text": act_text,
            "room_desc": room_desc,
            "mode_name": mode_name,
            "required_words": "|".join(required_words),
        })

    if not rows:
        raise SystemExit("没有导出任何文本，检查 --variants/--no-fillers 参数")
    return rows, legal


def main(argv=None):
    common.setup_console()
    parser = argparse.ArgumentParser(
        description="导出 s1 文本给 tts_gen/CosyVoice（保证两边文本一致）")
    parser.add_argument("--out", default=os.path.join(config.BUILD_DIR, "cosyvoice_texts.csv"))
    parser.add_argument("--variants", type=int, default=0,
                        help="每个组合最多导出几种句式，0=全部（和 s1 --variants 对应）")
    parser.add_argument("--no-fillers", action="store_true",
                        help="不导出带「呃/那个/吧/哦」的变体（和 s1 --no-fillers 对应）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows, legal = build_rows(args.variants, args.no_fillers)

    print(f"导出文本: {len(rows)} 条（候选 {legal}，去重后 {len(rows)}）")
    print(f"覆盖组合: {len({(r['room_mask'], r['action'], r['mode_mask']) for r in rows})}")
    for r in rows[:5]:
        print(f"  {r['text']}  | action={r['action']} room={r['room_desc']} mode={r['mode_name']}")

    if args.dry_run:
        print("[dry-run] 不写文件")
        return 0

    common.write_csv(args.out, rows)
    print(f"已写入: {args.out}")
    print("下一步：")
    print(f"  python tts_gen/tts_cosyvoice3.py --csv {args.out} "
          f"--out-dir tts_gen/wav_cosyvoice3_clean")
    print("  python pipeline/s1b_import_ttsgen.py "
          "--manifest tts_gen/wav_cosyvoice3_clean/manifest.csv "
          "--out pipeline/build/s1_tts_clean --overwrite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
