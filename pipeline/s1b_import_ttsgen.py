# -*- coding: utf-8 -*-
"""技能1-导入器：把 tts_gen 已经跑完的 CosyVoice3 产物接进 pipeline。

设计前提：**不再推理**。脚本里不 import cosyvoice / torch，不加载任何模型，
只对已有的 wav + manifest.csv 做三件事：

  1) 标签映射  src_action / src_room_mask / src_mode_mask
                -> room_id / action_id / param_id（严格按 slots.py 的类别顺序）
  2) 格式归一  24 kHz -> 16 kHz / 16 bit / 单声道，用 FFT 频域截断重采样（无混叠）
  3) 契约落盘  输出与 s1_gen_tts.py 完全同构的 labels.csv + wav/，s2 直接可读

为什么不能省掉第 2 步：s2_build_dataset.py 在抽特征之前就调 check_canonical_wav()，
采样率不是 16k 会直接抛 ValueError；而且 s2 里那句 resample_linear 是纯线性插值，
24k->16k 会把 8~12 kHz 折叠进 0~4 kHz，喂给命令词模型等于加噪声。

用法（wav 在哪台机器，就在哪台跑）：

    # 1) 先只看映射结果，不动任何 wav
    python pipeline/s1b_import_ttsgen.py --manifest <服务器路径>/manifest.csv --dry-run

    # 2) 真正转换
    python pipeline/s1b_import_ttsgen.py --manifest <服务器路径>/manifest.csv

    # 3) 只导前 200 条试水，然后接技能2 验证
    python pipeline/s1b_import_ttsgen.py --limit 200 --out build/s1_tts_try
    python pipeline/s2_build_dataset.py --labels build/s1_tts_try/labels.csv --out build/s2_try

默认跳过「客厅、餐厅」这类双房间样本（pipeline 的 room 头只有 5 个单房间类），
跳过清单写进 <out>/skipped.csv，不会被静默吞掉。
"""

import argparse
import collections
import os
import sys

import numpy as np

import audio_io
import common
import config
import slots

# ==========================================================================
# 标签映射表（改这里就等于改契约，务必和 slots.py 一起核对）
# ==========================================================================
ACTION_MAP = {
    "open": 0,          # 开灯   -> 无参数
    "close": 1,         # 关灯   -> 无参数
    "brighten": 2,      # 调亮度 -> 调亮
    "darken": 2,        # 调亮度 -> 调暗
    "switch_mode": 3,   # 切模式 -> 夜灯/日灯/暖光
}

PARAM_BY_ACTION_CODE = {
    "brighten": 1,      # slots.PARAMS[1] = brighter 调亮
    "darken": 2,        # slots.PARAMS[2] = dimmer   调暗
}

# mode_mask 的 bit 顺序 -> 参数 id（slots.PARAMS = none, brighter, dimmer, night, day, warm）
MODE_BIT_TO_PARAM = {0: 3, 1: 4, 2: 5}


class SkipRow(Exception):
    """单行不可用：记进 skipped.csv，不中断整批。"""


# ==========================================================================
# 标签解析
# ==========================================================================
def _parse_mask(mask):
    """'1.0;0.0;0.0' -> 单热下标(int)；多热返回 tuple；空/全零返回 None。"""
    text = (mask or "").strip()
    if not text:
        return None
    try:
        values = [float(v) for v in text.split(";") if v.strip() != ""]
    except ValueError:
        raise SkipRow(f"mask 无法解析: {mask!r}")
    hot = [i for i, v in enumerate(values) if v >= 0.5]
    if len(hot) == 0:
        return None
    if len(hot) > 1:
        return tuple(hot)
    return hot[0]


def resolve_labels(row):
    """manifest 一行 -> (room_id, action_id, param_id)；不可用抛 SkipRow。"""
    action_code = (row.get("src_action") or "").strip()
    if action_code not in ACTION_MAP:
        raise SkipRow(f"未知 action: {action_code!r}")
    action_id = ACTION_MAP[action_code]

    room_hot = _parse_mask(row.get("src_room_mask"))
    if room_hot is None:
        raise SkipRow("src_room_mask 全零")
    if isinstance(room_hot, tuple):
        raise SkipRow(f"多房间指令（room_mask 命中 {len(room_hot)} 个房间）："
                      f"{row.get('src_room_desc', '')}")
    room_id = room_hot
    if room_id >= len(slots.ROOMS):
        raise SkipRow(f"room_id {room_id} 超出 slots.ROOMS 数量 {len(slots.ROOMS)}")

    mode_hot = _parse_mask(row.get("src_mode_mask"))
    if action_id == 3:                                   # 切模式：参数来自 mode_mask
        if not isinstance(mode_hot, int):
            raise SkipRow(f"switch_mode 但 mode_mask 不是单热: {row.get('src_mode_mask')!r}")
        param_id = MODE_BIT_TO_PARAM.get(mode_hot)
        if param_id is None:
            raise SkipRow(f"mode_mask 第 {mode_hot} 位没有对应参数类")
    elif action_id == 2:                                 # 调亮度：参数来自动作本身
        param_id = PARAM_BY_ACTION_CODE[action_code]
    else:
        param_id = 0                                     # 开灯/关灯：无参数

    if not slots.is_binding_valid(action_id, param_id):
        raise SkipRow(f"映射出的绑定非法 action={action_id} param={param_id}")

    # ---- 交叉校验：掩码顺序一旦和 slots.py 漂移，这里直接跳过，不写脏标签 ----
    expect_room = slots.ROOM_TEXT_BY_ID[room_id]
    got_room = (row.get("src_room_desc") or "").strip()
    if got_room and got_room != expect_room:
        raise SkipRow(f"房间掩码与描述不一致：mask->{expect_room}，csv->{got_room}")

    if action_id == 3:
        expect_param = slots.PARAM_TEXT_BY_ID[param_id]
        got_mode = (row.get("src_mode_name") or "").strip()
        if got_mode and got_mode != expect_param:
            raise SkipRow(f"模式掩码与描述不一致：mask->{expect_param}，csv->{got_mode}")

    return room_id, action_id, param_id


# ==========================================================================
# 重采样（FFT 频域截断，无混叠）
# ==========================================================================
def resample_antialias(x, sr_in, sr_out):
    """兼容旧调用；实现已移到 ``audio_io.resample_antialias``（推理脚本复用同一份）。"""
    return audio_io.resample_antialias(x, sr_in, sr_out)


# ==========================================================================
# 单条转换
# ==========================================================================
def convert_one(src_wav, dst_wav, target_rate):
    """读 -> 重采样 -> 写 16k/16bit/单声道 -> 自检；返回 (原采样率, 时长秒)。"""
    wav, sr = audio_io.read_wav(src_wav)
    if sr != target_rate:
        wav = resample_antialias(wav, sr, target_rate)
    audio_io.write_wav(dst_wav, wav, target_rate)
    info = audio_io.check_canonical_wav(dst_wav, sample_rate=target_rate)
    return sr, info["duration"]


# ==========================================================================
# 主流程
# ==========================================================================
def rel_for_labels(out_dir, abs_wav):
    return common.relpath(abs_wav, out_dir).replace(os.sep, "/")


def run(args):
    manifest = os.path.abspath(args.manifest)
    if not os.path.exists(manifest):
        raise SystemExit(
            f"找不到 manifest: {manifest}\n"
            f"把 --manifest 指到服务器上 tts_gen 跑完生成的 manifest.csv")
    wav_root = os.path.abspath(args.wav_root or os.path.dirname(manifest))
    out_dir = os.path.abspath(args.out)
    target = int(args.target_rate or config.SAMPLE_RATE)

    rows = common.read_csv(manifest)
    common.banner(
        f"技能1-导入 | manifest {len(rows)} 行 | wav_root {wav_root} | 目标 {target} Hz | "
        f"{'dry-run（不写 wav）' if args.dry_run else '转换中'}"
    )
    if args.limit > 0:
        rows = rows[: args.limit]

    skipped = []
    imported = []
    counters = collections.Counter()
    per_class = collections.Counter()
    per_spk = collections.Counter()
    per_group = collections.Counter()
    source_rates = collections.Counter()
    seen_rel = set()

    os.makedirs(out_dir, exist_ok=True)

    for idx, row in enumerate(rows, 1):
        rel = (row.get("wav_relpath") or "").strip()
        text = (row.get("text") or "").strip()
        try:
            if not rel:
                raise SkipRow("wav_relpath 为空")
            if rel in seen_rel:
                raise SkipRow("manifest 里 wav_relpath 重复")
            seen_rel.add(rel)
            if not text:
                raise SkipRow("text 为空")

            status = (row.get("status") or "").strip().lower()
            if args.only_ok and status and status != "ok":
                raise SkipRow(f"status={status}（--only-ok 生效）")

            room_id, action_id, param_id = resolve_labels(row)

            src_wav = os.path.join(wav_root, rel.replace("/", os.sep))
            if not os.path.exists(src_wav):
                raise SkipRow("wav 不存在")

            dst_wav = os.path.join(out_dir, "wav", rel.replace("/", os.sep))
            reused = False
            src_rate = None
            if os.path.exists(dst_wav) and not args.overwrite:
                try:
                    duration = audio_io.check_canonical_wav(
                        dst_wav, sample_rate=target)["duration"]
                    reused = True
                except Exception:
                    # 旧产物是 0 字节 / 被截断（文件系统或中断写入留下的空壳）：
                    # 直接重新转换，不能当成「已存在就复用」，否则这批文件会被
                    # 逐条判为 failed 而永远不会被修复。
                    pass
            if not reused:
                src_rate, duration = convert_one(src_wav, dst_wav, target)
                source_rates[src_rate] += 1

            counters["ok"] += 1
            if args.dry_run:
                counters["dry_run_ok"] += 1
            else:
                counters["reused" if reused else "converted"] += 1
                imported.append({
                    "audio_path": rel_for_labels(out_dir, dst_wav),
                    "text": text,
                    "room_id": room_id,
                    "action_id": action_id,
                    "param_id": param_id,
                    "voice": row.get("spk_id", ""),
                    "rate": row.get("speed", ""),
                    "variant_idx": row.get("variant_idx", ""),
                    "backend": "cosyvoice3",
                    "duration_sec": f"{duration:.3f}",
                    "instruct_tag": row.get("instruct_tag", ""),
                    "instruct_group": row.get("instruct_group", ""),
                    "status": row.get("status", ""),
                    "src_relpath": rel,
                })
                per_class[f"{room_id}_{action_id}_{param_id}"] += 1
                per_spk[row.get("spk_id", "")] += 1
                per_group[row.get("instruct_group", "")] += 1

        except SkipRow as exc:
            counters["skipped"] += 1
            skipped.append({"wav_relpath": rel, "text": text,
                            "status": row.get("status", ""), "reason": str(exc)})
        except Exception as exc:      # 解码/写盘等硬错误也只跳过这一条
            counters["failed"] += 1
            skipped.append({"wav_relpath": rel, "text": text,
                            "status": row.get("status", ""),
                            "reason": f"{type(exc).__name__}: {exc}"})

        if idx % max(1, len(rows) // 10) == 0 or idx == len(rows):
            print(f"  进度 {idx}/{len(rows)}  可用 {counters['ok']}  "
                  f"跳过 {counters['skipped']}  失败 {counters['failed']}")

    if skipped:
        common.write_csv(os.path.join(out_dir, "skipped.csv"), skipped)

    if args.dry_run:
        reasons = collections.Counter()
        for s in skipped:
            head = s["reason"].split("：")[0].split("（")[0].split(":")[0]
            reasons[head] += 1
        report = {
            "mode": "dry-run",
            "manifest": manifest,
            "wav_root": wav_root,
            "rows": len(rows),
            "mapped_ok": counters["dry_run_ok"],
            "skipped": counters["skipped"],
            "failed": counters["failed"],
            "skip_reasons": dict(reasons),
            "target_rate": target,
        }
        common.write_json(os.path.join(out_dir, "import_report.json"), report)
        common.banner(f"dry-run：可导入 {counters['dry_run_ok']} 条，"
                      f"跳过 {counters['skipped']}，失败 {counters['failed']}（未写任何 wav）")
        for reason, count in reasons.most_common():
            print(f"    {count:>6}  {reason}")
        print(f"  跳过清单: {os.path.join(out_dir, 'skipped.csv')}")
        return 0

    if not imported:
        common.banner("没有任何可用样本，看看 skipped.csv 里的原因")
        return 1

    labels_path = os.path.join(out_dir, "labels.csv")
    merged_note = ""
    conflicts = []
    if args.append and os.path.exists(labels_path):
        # 只给新一批产物传 manifest 时，直接覆盖 labels.csv 会把老数据的标签整批
        # 丢掉（wav 还在磁盘上，但训练再也读不到）。--append 以 audio_path 为键
        # 合并：老行保留，同路径以新标签为准，并报出标签漂移的行供人工核对。
        old_rows = common.read_csv(labels_path)
        merged = {r["audio_path"]: r for r in old_rows}
        added = 0
        for row in imported:
            prev = merged.get(row["audio_path"])
            if prev is None:
                added += 1
            elif (prev.get("text") != row["text"] or
                  (prev.get("room_id"), prev.get("action_id"), prev.get("param_id")) !=
                  (row["room_id"], row["action_id"], row["param_id"])):
                conflicts.append({"audio_path": row["audio_path"],
                                  "old": f"{prev.get('text')} / {prev.get('room_id')}",
                                  "new": f"{row['text']} / {row['room_id']}"})
            merged[row["audio_path"]] = row
        merged_note = (f"，合并旧标签：原有 {len(old_rows)} 条，新增 {added} 条，"
                       f"合计 {len(merged)} 条")
        imported = list(merged.values())
    common.write_csv(labels_path, imported)
    if conflicts:
        common.write_csv(os.path.join(out_dir, "label_conflicts.csv"), conflicts)
        print(f"  [注意] {len(conflicts)} 条同名文件的标签与旧记录不一致，"
              f"已按新标签写入，明细见 label_conflicts.csv")

    total_dur = sum(float(r["duration_sec"]) for r in imported if r["duration_sec"])
    report = {
        "mode": "import",
        "manifest": manifest,
        "wav_root": wav_root,
        "out_dir": out_dir,
        "target_rate": target,
        "rows": len(rows),
        "imported": len(imported),
        "converted": counters["converted"],
        "reused": counters["reused"],
        "skipped": counters["skipped"],
        "failed": counters["failed"],
        "source_sample_rate": {str(k): v for k, v in source_rates.items()},
        "total_duration_sec": round(total_dur, 2),
        "per_class": dict(per_class),
        "per_spk": dict(per_spk),
        "per_instruct_group": dict(per_group),
        "num_texts": len({r["text"] for r in imported}),
        "merged": bool(args.append),
        "label_conflicts": len(conflicts),
    }
    common.write_json(os.path.join(out_dir, "import_report.json"), report)

    common.banner(
        f"完成：{len(imported)} 条可用（转换 {counters['converted']} / 复用 {counters['reused']}），"
        f"{report['total_duration_sec']} 秒音频，跳过 {counters['skipped']}，"
        f"失败 {counters['failed']}{merged_note}")
    print(f"  labels : {labels_path}")
    print(f"  文本数  : {report['num_texts']}")
    print(f"  下一步  : python pipeline/s2_build_dataset.py --labels {labels_path}")
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="把 tts_gen 的 CosyVoice3 产物导入 pipeline（不重新推理）")
    p.add_argument("--manifest", default=os.path.join(
        config.PROJECT_ROOT, "tts_gen", "wav_cosyvoice3", "manifest.csv"),
        help="tts_gen 跑完生成的 manifest.csv")
    p.add_argument("--wav-root", default="",
                   help="wav_relpath 的根目录，默认取 manifest 所在目录")
    p.add_argument("--out", default=config.S1_OUT, help="输出目录（labels.csv 与 wav/）")
    p.add_argument("--target-rate", type=int, default=config.SAMPLE_RATE)
    p.add_argument("--only-ok", action="store_true", help="只导 status=ok，丢掉 warn")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="重写已存在的输出 wav")
    p.add_argument("--append", action="store_true",
                   help="把这一批并入已有的 labels.csv（多批 TTS 产物时必须加）")
    p.add_argument("--dry-run", action="store_true", help="只做映射与体检，不写 wav")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
