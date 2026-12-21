# -*- coding: utf-8 -*-
"""技能1c：真人语音直采（PC 麦克风），产出可被 s2_build_dataset.py 直接读取的
同构 labels.csv + 16 kHz / 16bit / 单声道 wav。

定位
----
这是 sim2real 可行性验证（pilot）的采集端：
  * 复用 s7_mic_infer 的采集后端（sounddevice 优先，winmm 兜底）与切句逻辑；
  * 复用 audio_io 的抗混叠重采样、16k 落盘与 canonical 格式校验；
  * 标签由「脚本行」解析成 room_id / action_id / param_id，并用 slots 强绑定校验；
  * 不加载模型、不推理，只录音落盘（与 s7 --no-infer 同一口径）。

边界（务必知悉）
----------------
PC 近距离麦克风只覆盖「真人说话人 + 真人韵律」两维；板载麦频响 / 房间混响这一
维补不上，最终部署前仍需在 ESP32（或同型号麦）上补录。本脚本产物用于验证
「真人语音进混合训练能否把真实集拉起来」，不代表端侧最终效果。

脚本格式（--script 指向的 txt，UTF-8）
------------------------------------
每行一条，空行与 # 开头的行忽略；两种写法：

  1) 带显式标签（推荐，最不易错）：
       文本 <TAB> room <TAB> action <TAB> param
     例：
       把客厅的灯调亮一下	living	brighten	brighter
       主卧的灯调成暖光模式	master_bed	set_mode	warm

  2) 只写文本：房间/动作/参数用关键词从句子里推断（推断不出会报错，退回写法 1）。

房间/动作/参数代码与 slots.py 一一对应：
  room   : master_bed living dining corridor second_bed
  action : open close brighten set_mode
  param  : none brighter dimmer night day warm

用法
----
  # 先列设备，确认麦克风序号
  python pipeline/s1c_record_real.py --list-devices

  # 试录 2 秒看电平（不落盘）
  python pipeline/s1c_record_real.py --probe 2

  # 按脚本批量录，默认 VAD 自动判停；产物落到 build/real_pilot/
  python pipeline/s1c_record_real.py --script pipeline/real_script.txt

  # 手动起止：回车开始、说完按 0 结束（句中停顿不会被误切）
  python pipeline/s1c_record_real.py --script pipeline/real_script.txt --manual-stop

  # 每句录 3 遍；预留 eval 比例（这部分不进训练 labels.csv，单列 real_eval.csv）
  python pipeline/s1c_record_real.py --script pipeline/real_script.txt --repeat 3 --eval-ratio 0.2

  # 续录：已有 wav/labels 保留，只补录缺失句（按文本匹配）
  python pipeline/s1c_record_real.py --script pipeline/real_script.txt --resume
"""

import argparse
import collections
import os
import sys
import time

import numpy as np

import audio_io
import common
import config
import slots
import s7_mic_infer as s7
from _s7_script_session import capture_once, capture_manual


# ==========================================================================
# 代码 <-> slots id 映射（与 slots.py 的顺序严格对齐）
# ==========================================================================
ROOM_BY_CODE = {code: i for i, (code, _) in enumerate(slots.ROOMS)}
ACTION_BY_CODE = {code: i for i, (code, _) in enumerate(slots.ACTIONS)}
PARAM_BY_CODE = {code: i for i, (code, _) in enumerate(slots.PARAMS)}

# 关键词推断（写法 2 兜底；显式标签优先）
ROOM_KEYWORDS = {
    "主卧": "master_bed", "客厅": "living", "餐厅": "dining",
    "走廊": "corridor", "次卧": "second_bed",
}
# 动作关键词（slots 里调亮度统一为 brighten，亮/暗落在参数 param）
ACTION_KEYWORDS = [
    ("set_mode", ["调成", "切换到", "切换为", "设置成", "变成", "模式"]),
    ("brighten", ["调亮", "调暗", "亮一点", "暗一点", "亮些", "暗些"]),
    ("close", ["关掉", "关闭", "关上"]),
    ("open", ["打开", "开一下", "开"]),
]
PARAM_KEYWORDS = {
    "night": "夜灯", "day": "日灯", "warm": "暖光",
    "brighter": "调亮", "dimmer": "调暗",
}


def infer_labels(text):
    """从纯文本推断 (room_id, action_id, param_id)；推断不确定抛 ValueError。"""
    room_code = next((c for kw, c in ROOM_KEYWORDS.items() if kw in text), None)
    if room_code is None:
        raise ValueError(f"句子里找不到房间词: {text!r}")

    action_code = None
    for code, kws in ACTION_KEYWORDS:
        if any(kw in text for kw in kws):
            action_code = code
            break
    if action_code is None:
        raise ValueError(f"句子里找不到动作词: {text!r}")

    # 参数：模式词优先；否则调亮度句按「亮/暗」判 brighter/dimmer
    param_code = "none"
    for code, kw in PARAM_KEYWORDS.items():
        if kw in text:
            param_code = code
            break
    if action_code == "brighten" and param_code == "none":
        if "暗" in text:
            param_code = "dimmer"
        else:
            param_code = "brighter"

    room_id = ROOM_BY_CODE[room_code]
    action_id = ACTION_BY_CODE[action_code]
    param_id = PARAM_BY_CODE[param_code]

    # 动作-参数强绑定校验：非法组合直接拒绝，不写脏标签
    slots.label_triplet(room_id, action_id, param_id)
    return room_id, action_id, param_id


def parse_script_line(line):
    """解析一行 -> dict(text, room_id, action_id, param_id, room_code, action_code, param_code)。"""
    parts = [p.strip() for p in line.split("\t")]
    text = parts[0]
    if len(parts) >= 4 and parts[1]:
        room_code, action_code, param_code = parts[1], parts[2], parts[3]
        if room_code not in ROOM_BY_CODE:
            raise ValueError(f"未知 room 代码 {room_code!r}（可选 {list(ROOM_BY_CODE)}）")
        if action_code not in ACTION_BY_CODE:
            raise ValueError(f"未知 action 代码 {action_code!r}（可选 {list(ACTION_BY_CODE)}）")
        if param_code not in PARAM_BY_CODE:
            raise ValueError(f"未知 param 代码 {param_code!r}（可选 {list(PARAM_BY_CODE)}）")
        room_id = ROOM_BY_CODE[room_code]
        action_id = ACTION_BY_CODE[action_code]
        param_id = PARAM_BY_CODE[param_code]
        slots.label_triplet(room_id, action_id, param_id)
    else:
        room_id, action_id, param_id = infer_labels(text)
        room_code = slots.ROOMS[room_id][0]
        action_code = slots.ACTIONS[action_id][0]
        param_code = slots.PARAMS[param_id][0]

    return {
        "text": text,
        "room_id": room_id,
        "action_id": action_id,
        "param_id": param_id,
        "room_code": room_code,
        "action_code": action_code,
        "param_code": param_code,
    }


def load_script(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n").strip()
            if not ln or ln.startswith("#"):
                continue
            try:
                items.append(parse_script_line(ln))
            except (ValueError, KeyError) as exc:
                raise SystemExit(f"脚本行解析失败: {exc}\n  行: {ln!r}")
    if not items:
        raise SystemExit("脚本为空: " + path)
    return items


# ==========================================================================
# 落盘与标签表
# ==========================================================================
LABEL_FIELDS = [
    "audio_path", "text", "room_id", "action_id", "param_id",
    "voice", "rate", "variant_idx", "backend", "duration_sec",
    "instruct_tag", "instruct_group", "status", "src_relpath",
]


def build_row(rel_wav, item, voice, variant_idx, duration_sec, tag, group):
    return {
        "audio_path": rel_wav,
        "text": item["text"],
        "room_id": item["room_id"],
        "action_id": item["action_id"],
        "param_id": item["param_id"],
        "voice": voice,
        "rate": "1.0",
        "variant_idx": variant_idx,
        "backend": "mic_pc",
        "duration_sec": f"{duration_sec:.3f}",
        "instruct_tag": tag,
        "instruct_group": group,
        "status": "ok",
        "src_relpath": rel_wav,
    }


def existing_texts(labels_path):
    """续录：读出已有 labels.csv 里的文本集合。"""
    if not os.path.exists(labels_path):
        return set()
    return {r["text"] for r in common.read_csv(labels_path)}


def list_devices():
    return s7.list_devices()


# ==========================================================================
# 主流程
# ==========================================================================
def run(args):
    script = load_script(args.script)
    out_dir = os.path.abspath(args.out)
    wav_dir = os.path.join(out_dir, "wav")
    labels_path = os.path.join(out_dir, "labels.csv")
    eval_path = os.path.join(out_dir, "real_eval.csv")
    os.makedirs(wav_dir, exist_ok=True)

    # 续录：只录脚本里还没有的文本（同一文本多遍由 repeat 控制）
    done = existing_texts(labels_path) if args.resume else set()
    todo = [it for it in script if it["text"] not in done]
    if args.resume and len(todo) < len(script):
        print(f"[续录] 已有 {len(script) - len(todo)} 条文本，待录 {len(todo)} 条")

    repeat = max(1, args.repeat)
    eval_ratio = float(args.eval_ratio)
    # 确定性地把一部分句子整句划入 eval（同一文本的所有遍不进训练）
    rng = np.random.default_rng(args.seed)
    eval_items = set()
    if eval_ratio > 0:
        order = list(range(len(todo)))
        rng.shuffle(order)
        n_eval = int(round(len(todo) * eval_ratio))
        eval_items = {todo[i]["text"] for i in order[:n_eval]}

    source = s7.open_source(args)
    print("=" * 78)
    print(f"真人直采（PC 麦） | 设备 {source.name}: {source.label} | "
          f"{source.sr} Hz -> {config.SAMPLE_RATE} Hz")
    print(f"待录 {len(todo)} 句 × {repeat} 遍 = {len(todo) * repeat} 条 | "
          f"eval 预留 {len(eval_items)} 句")
    print(f"产物目录: {out_dir}")
    if args.manual_stop:
        print("模式 手动起止：回车开始，说完按 0 结束（0 不用回车）")
    else:
        print("模式 VAD：回车开始，说完停顿自动结束；句中短停顿一般不会误切")
    print("=" * 78, flush=True)

    train_rows, eval_rows = [], []
    if args.resume and os.path.exists(labels_path):
        train_rows = common.read_csv(labels_path)
    if os.path.exists(eval_path):
        eval_rows = common.read_csv(eval_path)

    idx = len(train_rows) + len(eval_rows)
    skipped = 0
    started = time.monotonic()

    try:
        for si, item in enumerate(todo, 1):
            is_eval = item["text"] in eval_items
            for take in range(1, repeat + 1):
                idx += 1
                tag = "eval" if is_eval else "train"
                print(f"\n▶ [{si}/{len(todo)}] 第 {take}/{repeat} 遍 "
                      f"({'评测集' if is_eval else '训练集'}) 请说：「{item['text']}」",
                      flush=True)
                try:
                    input("  回车开始录音...")
                except EOFError:
                    break

                if args.manual_stop:
                    audio, cap = capture_manual(
                        source, max_sec=min(15.0,
                            config.FEATURE["max_frames"] *
                            config.FEATURE["hop_length"] / config.SAMPLE_RATE + 10.0),
                    )
                else:
                    audio = capture_once(
                        source, args.vad_db if args.vad_db is not None else -50.0,
                        max_sec=min(4.0,
                            config.FEATURE["max_frames"] *
                            config.FEATURE["hop_length"] / config.SAMPLE_RATE + 0.3),
                        end_silence_ms=args.end_silence_ms,
                    )
                    cap = None

                dur = len(audio) / float(source.sr)
                if dur < 0.3:
                    skipped += 1
                    print(f"  [跳过] 仅 {dur:.2f}s，作废（可稍后重录此句）", flush=True)
                    continue

                # 与 s7 同口径：切出整句后按峰值归一到 -6 dBFS（纯缩放，不削波）
                audio = s7.normalize_utterance(audio, args.normalize_peak)

                # 抗混叠重采样到 16k 并落盘（复用 s1b 同一链路）
                if int(source.sr) != int(config.SAMPLE_RATE):
                    audio = audio_io.resample_antialias(
                        audio, source.sr, config.SAMPLE_RATE)
                stem = f"real_{idx:05d}"
                rel_wav = f"wav/{stem}.wav"
                abs_wav = os.path.join(wav_dir, stem + ".wav")
                audio_io.write_wav(abs_wav, audio, config.SAMPLE_RATE)
                info = audio_io.check_canonical_wav(abs_wav, config.SAMPLE_RATE)

                row = build_row(
                    rel_wav, item, args.voice, take - 1,
                    info["duration"], tag, "real_pilot",
                )
                if is_eval:
                    eval_rows.append(row)
                else:
                    train_rows.append(row)
                print(f"  [已存] {rel_wav} | {info['duration']:.2f}s | "
                      f"{slots.describe(item['room_id'], item['action_id'], item['param_id'])}",
                      flush=True)
    except KeyboardInterrupt:
        print("\n[中断] 用户停止，已保存的条目保留。", flush=True)
    finally:
        source.close()

    # 落标签表（训练 / 评测分开）
    if train_rows:
        common.write_csv(labels_path, train_rows, LABEL_FIELDS)
    if eval_rows:
        common.write_csv(eval_path, eval_rows, LABEL_FIELDS)

    # 统计：按三头组合分布
    def count_by(rows):
        c = collections.Counter(
            f"{r['room_id']}_{r['action_id']}_{r['param_id']}" for r in rows)
        return dict(sorted(c.items()))

    print("-" * 78)
    print(f"完成：训练 {len(train_rows)} 条 | 评测 {len(eval_rows)} 条 | 作废 {skipped} 条 | "
          f"用时 {time.monotonic() - started:.0f}s")
    if train_rows:
        print(f"训练标签: {labels_path}")
        print("训练类别分布:", count_by(train_rows))
    if eval_rows:
        print(f"评测标签: {eval_path}")
        print("评测类别分布:", count_by(eval_rows))
    print("\n下一步（混合训练时）：把本目录 labels.csv 与现有 s1_tts/labels.csv 合并，")
    print("再跑 s2_build_dataset.py；real_eval.csv 全程不进训练/校准，只做对照评测。")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        description="真人语音直采（PC 麦），产出同构 labels.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--script", default="", help="录制脚本 txt（格式见模块 docstring）")
    p.add_argument("--out", default=os.path.join(config.BUILD_DIR, "real_pilot"),
                   help="产物目录（默认 build/real_pilot）")
    p.add_argument("--voice", default="spk_self", help="说话人标识（单人 pilot 固定即可）")
    p.add_argument("--repeat", type=int, default=1, help="每句录几遍（默认 1）")
    p.add_argument("--eval-ratio", type=float, default=0.2,
                   help="整句划入评测集的比例（默认 0.2，同一文本所有遍不进训练）")
    p.add_argument("--seed", type=int, default=config.TRAIN["seed"])
    p.add_argument("--resume", action="store_true",
                   help="续录：跳过 labels.csv 里已有的文本")

    # 采集（与 s7 同名同义，直接复用 open_source）
    p.add_argument("--list-devices", action="store_true", help="列出输入设备后退出")
    p.add_argument("--source", default="auto", choices=["auto", "sounddevice", "winmm"])
    p.add_argument("--mic-device", "--device", dest="mic_device", default=None)
    p.add_argument("--sr", type=int, default=0)
    p.add_argument("--block-ms", type=float, default=100.0)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--probe", type=float, default=0.0, help="试录 N 秒看电平后退出")
    p.add_argument("--manual-stop", action="store_true", help="手动起止（回车开始 / 0 结束）")
    p.add_argument("--vad-db", type=float, default=None, help="固定 VAD 阈值 dBFS")
    p.add_argument("--end-silence-ms", type=float, default=450.0)
    p.add_argument("--normalize-peak", type=float, default=0.5)
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    if args.list_devices:
        return list_devices()
    if args.probe > 0:
        return s7.probe_one(args)
    if not args.script:
        raise SystemExit("录音前必须用 --script 指定录制脚本（格式见模块 docstring）")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
