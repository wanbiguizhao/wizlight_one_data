# -*- coding: utf-8 -*-
"""技能1f：把 wizlight_one 配额录音（台账 + ESP32 录回 wav/json）导入 pipeline。

定位
----
与 s1b（导入 CosyVoice 合成产物）平行的**真实录音导入器**：
  * 标签真值来自配额台账（``recording_quota_v2.csv``），**绝不读 json 的 pre_label**
    （那是固件模型输出，本批错误率很高，只用于错误分析）；
  * 台账行 -> room_id / action_id / param_id，过 slots 强绑定校验；
  * 按 ``conditions`` 分流：
      - ``AC``  -> labels.csv（训练行）
      - ``ABC`` -> real_eval.csv（固定真实评测集，永不进训练/校准）
      - ``C``   -> child_obs.csv（童声观察，主统计不使用）
  * 选中的 wav 拷贝到本产物目录 ``wav/`` 下，标签表用相对路径，产物目录自包含，
    可整体打包上传训练机，不依赖源仓库的绝对路径。

口径确认（2026-12-22）
----------------------
本批 60 段经采集者确认为**真人照读**，默认 backend 标 ``esp32_human``；
台账里 S1/S2/S3 是采集设计占位列，实际只有一名朗读者，报告里会注明该局限。
若后续混入音箱回放段，用 ``--backend auto`` 按 b/c 列自动打标。

用法
----
  # 先只做映射与体检，不拷贝 wav、不写标签表
  python pipeline/s1f_import_wizlight_clips.py --dry-run

  # 正式导入（pilot：只收 open/close）
  python pipeline/s1f_import_wizlight_clips.py \
      --quota  ../wizlight_one/data/recording_quota_v2.csv \
      --clips  ../wizlight_one/data/clips \
      --out    pipeline/build/real_quota

  # 全动作导入（后续扩录后用）
  python pipeline/s1f_import_wizlight_clips.py --actions open,close,brighten,darken,switch_mode
"""

import argparse
import collections
import csv
import json
import os
import shutil
import sys

import audio_io
import common
import config
import slots


# ==========================================================================
# 标签映射（与 slots.py 类别顺序严格对齐）
# ==========================================================================
ACTION_MAP = {
    "open": 0,          # 开灯 -> 无参数
    "close": 1,         # 关灯 -> 无参数
    "brighten": 2,      # 调亮度 -> 调亮
    "darken": 2,        # 调亮度 -> 调暗
    "switch_mode": 3,   # 切模式 -> 夜灯/日灯/暖光
}

PARAM_BY_ACTION = {
    "brighten": 1,      # brighter 调亮
    "darken": 2,        # dimmer   调暗
}

MODE_NAME_TO_PARAM = {"夜灯": 3, "日灯": 4, "暖光": 5}

ROOM_TEXT_TO_ID = {text: i for i, (_, text) in enumerate(slots.ROOMS)}

# 分流：conditions -> 产物表
SPLIT_BY_COND = {"AC": "train", "ABC": "eval", "C": "child"}

# 标签表列结构（与 s1c/s1d 同构，s1d 硬依赖前 14 列）
LABEL_FIELDS = [
    "audio_path", "text", "room_id", "action_id", "param_id",
    "voice", "rate", "variant_idx", "backend", "duration_sec",
    "instruct_tag", "instruct_group", "status", "src_relpath",
    # 透传分析列
    "quota_id", "clip_id", "clip_col", "distance", "rhythm",
    "conditions", "trigger", "fw",
]


class SkipRow(Exception):
    """单行不可用：记进 skipped.csv，不中断整批。"""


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
    if not hot:
        return None
    return tuple(hot) if len(hot) > 1 else hot[0]


def resolve_labels(row):
    """台账一行 -> (room_id, action_id, param_id)；不可用抛 SkipRow。"""
    action_code = (row.get("action") or "").strip()
    if action_code not in ACTION_MAP:
        raise SkipRow(f"未知 action: {action_code!r}")
    action_id = ACTION_MAP[action_code]

    room_text = (row.get("room_desc") or "").strip()
    if room_text not in ROOM_TEXT_TO_ID:
        raise SkipRow(f"未知房间描述: {room_text!r}")
    room_id = ROOM_TEXT_TO_ID[room_text]

    # 房间掩码交叉校验：掩码与描述漂移时整条跳过，不写脏标签
    room_hot = _parse_mask(row.get("room_mask"))
    if room_hot is not None:
        if isinstance(room_hot, tuple):
            raise SkipRow(f"多房间样本（room_mask 命中 {len(room_hot)} 个房间）")
        if room_hot != room_id:
            raise SkipRow(
                f"房间掩码与描述不一致: mask->{slots.ROOM_TEXT_BY_ID[room_hot]}，"
                f"台账->{room_text}")

    if action_id == 3:
        mode_name = (row.get("mode_name") or "").strip()
        param_id = MODE_NAME_TO_PARAM.get(mode_name)
        if param_id is None:
            raise SkipRow(f"switch_mode 但 mode_name 非法: {mode_name!r}")
    elif action_id == 2:
        param_id = PARAM_BY_ACTION[action_code]
    else:
        param_id = 0

    if not slots.is_binding_valid(action_id, param_id):
        raise SkipRow(f"映射出的绑定非法 action={action_id} param={param_id}")
    return room_id, action_id, param_id


def pick_clip_id(row):
    """优先 c 列（真人照读），否则 b 列（回放录回）。返回 (clip_id, 列名)。"""
    cid_c = (row.get("clip_id_c") or "").strip()
    if cid_c:
        return cid_c, "c"
    cid_b = (row.get("clip_id_b") or "").strip()
    if cid_b:
        return cid_b, "b"
    return "", ""


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def run(args):
    quota_path = os.path.abspath(args.quota)
    clips_root = os.path.abspath(args.clips)
    out_dir = os.path.abspath(args.out)
    wav_out_dir = os.path.join(out_dir, "wav")
    actions = {a.strip() for a in args.actions.split(",") if a.strip()}

    if not os.path.exists(quota_path):
        raise SystemExit(f"台账不存在: {quota_path}")
    rows = common.read_csv(quota_path)

    common.banner(
        f"技能1f 配额录音导入 | 台账 {len(rows)} 行 | clips {clips_root} | "
        f"动作过滤 {sorted(actions)} | {'dry-run' if args.dry_run else '正式导入'}")

    # 先建索引：clip_id -> 台账行（规则：同一 clip_id 多行 = 台账对齐错误，硬停止）
    ledger_by_clip = {}
    duplicates = []
    for row in rows:
        cid, col = pick_clip_id(row)
        if not cid:
            continue
        if cid in ledger_by_clip:
            duplicates.append(cid)
        ledger_by_clip[cid] = (row, col)
    if duplicates:
        raise SystemExit(
            f"台账对齐错误：以下 clip_id 出现在多行 {duplicates}，请先人工解决")

    # 磁盘游离段扫描：wav 存在但台账未登记，进跳过清单，不静默吞掉
    ledger_files = set(ledger_by_clip.keys())
    disk_clips = {}
    for dirpath, _, names in os.walk(clips_root):
        for name in names:
            if name.lower().endswith(".wav"):
                stem = os.path.splitext(name)[0]
                disk_clips[stem] = os.path.join(dirpath, name)

    skipped = []
    imported = {"train": [], "eval": [], "child": []}
    counters = collections.Counter()
    per_class = collections.Counter()
    per_split_action = collections.Counter()
    source_runs = collections.Counter()
    fw_versions = collections.Counter()
    total_duration = 0.0

    for idx, row in enumerate(rows):
        quota_id = (row.get("quota_id") or "").strip()
        cid, col = pick_clip_id(row)
        action_code = (row.get("action") or "").strip()
        conditions = (row.get("conditions") or "").strip()
        text = (row.get("text") or "").strip()

        def skip(reason, clip_id=cid):
            counters["skipped"] += 1
            skipped.append({
                "quota_id": quota_id, "clip_id": clip_id,
                "clip_col": col, "reason": reason,
            })

        if not cid:
            skip("未录（clip_id 为空）")
            continue
        if action_code not in actions:
            skip(f"action {action_code} 不在 pilot 范围")
            continue
        if conditions not in SPLIT_BY_COND:
            skip(f"未知 conditions: {conditions!r}")
            continue
        if not text:
            skip("text 为空")

        wav_path = disk_clips.get(cid)
        json_path = os.path.join(os.path.dirname(wav_path or ""), cid + ".json") \
            if wav_path else ""
        if not wav_path:
            skip("wav 缺失")
            continue
        if not os.path.exists(json_path):
            skip("json 缺失")
            continue

        meta = load_json(json_path)
        if meta is None:
            skip("json 解析失败")
            continue

        # 格式硬校验（16k/16bit/mono）
        try:
            info = audio_io.check_canonical_wav(wav_path, config.SAMPLE_RATE)
        except Exception as exc:
            skip(f"格式不合格: {type(exc).__name__}: {exc}")
            continue

        audio = meta.get("audio") or {}
        ms = audio.get("ms")
        truncated = bool(audio.get("truncated", False))
        if ms is not None and int(ms) > 5760:
            skip(f"超长 {ms}ms > 5760ms")
            continue
        if truncated:
            skip("音频被截断（truncated=true）")
            continue

        label = meta.get("label") or {}
        quality = meta.get("quality") or {}
        if (label.get("status") or "").strip().lower() == "discarded":
            skip("人工标注 discarded")
            continue
        if quality.get("false_wake") is True:
            skip("false_wake=true")
            continue

        try:
            room_id, action_id, param_id = resolve_labels(row)
        except SkipRow as exc:
            skip(str(exc))
            continue

        # backend 口径：默认真人；auto 按 b/c 列
        if args.backend == "auto":
            backend = "esp32_human" if col == "c" else "esp32_replay"
        else:
            backend = args.backend
        source_runs[backend] += 1

        trigger = (meta.get("trigger") or "").strip()
        fw = (meta.get("device") or {}).get("fw") or ""
        if fw:
            fw_versions[fw] += 1

        duration = (float(ms) / 1000.0) if ms is not None else info["duration"]
        total_duration += duration

        split = SPLIT_BY_COND[conditions]
        rel_wav = f"wav/{cid}.wav"
        row_out = {
            "audio_path": rel_wav,
            "text": text,
            "room_id": room_id,
            "action_id": action_id,
            "param_id": param_id,
            "voice": (row.get("speaker") or "").strip(),
            "rate": "1.0",
            "variant_idx": idx,
            "backend": backend,
            "duration_sec": f"{duration:.3f}",
            "instruct_tag": split,
            "instruct_group": "real_quota",
            "status": "ok",
            "src_relpath": rel_wav,
            "quota_id": quota_id,
            "clip_id": cid,
            "clip_col": col,
            "distance": (row.get("distance") or "").strip(),
            "rhythm": (row.get("rhythm") or "").strip(),
            "conditions": conditions,
            "trigger": trigger,
            "fw": fw,
        }
        imported[split].append(row_out)
        counters[split] += 1
        per_class[f"{room_id}_{action_id}_{param_id}"] += 1
        per_split_action[f"{split}/{action_code}"] += 1

    # 磁盘游离段（台账未登记）
    orphan = sorted(set(disk_clips.keys()) - ledger_files)
    for stem in orphan:
        counters["orphan"] += 1
        skipped.append({
            "quota_id": "", "clip_id": stem, "clip_col": "",
            "reason": "台账未登记的游离段",
        })

    report = {
        "mode": "dry-run" if args.dry_run else "import",
        "quota": quota_path,
        "clips_root": clips_root,
        "out_dir": out_dir,
        "actions": sorted(actions),
        "backend_policy": args.backend,
        "rows_in_ledger": len(rows),
        "imported": {k: len(v) for k, v in imported.items()},
        "skipped": len(skipped),
        "orphan": len(orphan),
        "per_split_action": dict(per_split_action),
        "per_class": dict(per_class),
        "backend": dict(source_runs),
        "fw_versions": dict(fw_versions),
        "total_duration_sec": round(total_duration, 2),
        "num_texts": len({r["text"] for v in imported.values() for r in v}),
        "note": "本批为单人朗读者；训练/评测同说话人，换说话人泛化不在本批验证范围内。",
    }

    if args.dry_run:
        common.write_json(os.path.join(out_dir, "import_report.json"), report)
        _print_summary(report, skipped)
        print("\n[dry-run] 未拷贝 wav、未写标签表。")
        return 0

    os.makedirs(wav_out_dir, exist_ok=True)
    # 拷贝选中 wav（源已是 16k/16bit/mono，原样拷贝；拷贝后复检）
    for split, rows_out in imported.items():
        for r in rows_out:
            src = disk_clips[r["clip_id"]]
            dst = os.path.join(wav_out_dir, r["clip_id"] + ".wav")
            if not os.path.exists(dst) or args.overwrite:
                shutil.copy2(src, dst)
            try:
                audio_io.check_canonical_wav(dst, config.SAMPLE_RATE)
            except Exception as exc:
                raise SystemExit(f"拷贝后复检失败 {dst}: {exc}")

    common.write_csv(os.path.join(out_dir, "labels.csv"),
                     imported["train"], LABEL_FIELDS)
    # 本批可能无评测(ABC)行：空表跳过写入，避免 write_csv 拒空报错
    if imported["eval"]:
        common.write_csv(os.path.join(out_dir, "real_eval.csv"),
                         imported["eval"], LABEL_FIELDS)
    if imported["child"]:
        common.write_csv(os.path.join(out_dir, "child_obs.csv"),
                         imported["child"], LABEL_FIELDS)
    if skipped:
        common.write_csv(os.path.join(out_dir, "skipped.csv"), skipped)
    common.write_json(os.path.join(out_dir, "import_report.json"), report)

    _print_summary(report, skipped)
    print("-" * 78)
    print(f"标签表: {os.path.join(out_dir, 'labels.csv')}（训练）")
    print(f"评测集: {os.path.join(out_dir, 'real_eval.csv')}（不进训练/校准）")
    if imported["child"]:
        print(f"童声观察: {os.path.join(out_dir, 'child_obs.csv')}")
    print(f"跳过清单: {os.path.join(out_dir, 'skipped.csv')}")
    print("下一步: s1d 合并合成 labels -> s2 -> s3")
    return 0


def _print_summary(report, skipped):
    print("-" * 78)
    print(f"训练(AC) {report['imported']['train']} | 评测(ABC) {report['imported']['eval']} "
          f"| 童声(C) {report['imported']['child']} | 跳过 {report['skipped']} "
          f"| 游离 {report['orphan']}")
    print(f"后端分布: {report['backend']} | 总时长 {report['total_duration_sec']}s | "
          f"文本数 {report['num_texts']}")
    print(f"分动作: {report['per_split_action']}")
    if skipped:
        reasons = collections.Counter(s["reason"].split("：")[0].split(":")[0]
                                      for s in skipped)
        print("跳过原因:")
        for reason, n in reasons.most_common():
            print(f"    {n:>4}  {reason}")


def build_parser():
    p = argparse.ArgumentParser(
        description="导入 wizlight_one 配额录音到 pipeline（不重新推理）")
    p.add_argument("--quota", default=os.path.join(
        config.PROJECT_ROOT, "..", "wizlight_one", "data",
        "recording_quota_v2.csv"))
    p.add_argument("--clips", default=os.path.join(
        config.PROJECT_ROOT, "..", "wizlight_one", "data", "clips"))
    p.add_argument("--out", default=os.path.join(config.BUILD_DIR, "real_quota"))
    p.add_argument("--actions", default="open,close",
                   help="逗号分隔；pilot 默认只收 open/close")
    p.add_argument("--backend", choices=("esp32_human", "esp32_replay", "auto"),
                   default="esp32_human",
                   help="默认 esp32_human（本批已确认真人照读）；auto 按 b/c 列判定")
    p.add_argument("--overwrite", action="store_true", help="重写已拷贝的 wav")
    p.add_argument("--dry-run", action="store_true",
                   help="只做映射与体检，不拷贝 wav、不写标签表")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
