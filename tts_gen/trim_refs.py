#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""trim_refs.py —— 把 refs/ 下的参考音统一成 24 kHz 单声道，并裁到 N 秒（默认 4s）。

为什么要裁：CosyVoice3 的 flow 会把**参考音整段**和生成 token 拼在一起，跑满
10 步 CFG 去噪，最后才把参考那截切掉丢掉（cosyvoice/flow/flow.py:386 拼接、
:396-411 整段过 DiT、:412 才切）。所以参考音每多 1 秒，每条推理就白算 50 帧
DiT（≈50 ms）+ 18 ms 的 CPU/ONNX 前置提取，合计约 68 ms。一段 15 s 的参考音，
一条合成就要白烧 0.75 s——比它自己生成的语音还长。

代价：参考音变短会略微影响音色/韵律稳定性，官方建议区间是 3~10 s，本脚本
默认裁到 4 s 并保留语音段（不是硬切开头）。裁完必须听几条确认没走音。

不覆盖原文件：默认写到 refs_trim/，文件名 <stem>_<N>s.wav，并把该贴回
tts_config.SPK_POOL 的行直接打印出来。

用法：

    python tts_gen/trim_refs.py --dry-run          # 只看会裁成什么样，不写文件
    python tts_gen/trim_refs.py                    # 4s，写 refs_trim/
    python tts_gen/trim_refs.py --seconds 3.5 --out refs_trim
    python tts_gen/trim_refs.py --seconds 4 --force # 覆盖上次的结果（不动原始 refs/）
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import tts_config as cfg

# 参考音每长 1 秒，单条合成要多付：flow 50 ms（50 帧 × 1 ms）+ prep 18 ms。
# 两个系数都来自 bench.py 的实测回归（见 README「性能基准与调优」）。
COST_PER_SEC = 0.068

AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def find_audio(paths):
    """给定目录或文件列表，返回按名排序的音频文件绝对路径。"""
    found = []
    for p in paths:
        if os.path.isfile(p):
            found.append(p)
            continue
        for name in sorted(os.listdir(p)):
            if name.lower().endswith(AUDIO_EXT):
                found.append(os.path.join(p, name))
    return found


def speech_span(wav, sr, frame_sec=0.02, rel_threshold=0.02, pad_sec=0.05):
    """用 20 ms 能量找出语音起止帧，去掉首尾静音（返回秒）。

    阈值取整段峰值能量的 2%（约 -34 dB），对安静录音也够用；
    全静音（返回 (0, 全长)）交给调用方按原长度处理，不在这里报错。
    """
    hop = max(1, int(sr * frame_sec))
    n = wav.shape[-1]
    if n <= hop:
        return 0.0, n / sr
    # 逐帧 RMS：用 reshape 取整帧，余数丢掉（最多 20 ms，不影响判据）
    frames = n // hop
    x = wav[0, :frames * hop].reshape(frames, hop)
    rms = x.pow(2).mean(dim=1).sqrt()
    peak = float(rms.max())
    if peak <= 1e-6:
        return 0.0, n / sr
    above = (rms > peak * rel_threshold).nonzero().flatten()
    if above.numel() == 0:
        return 0.0, n / sr
    start = max(0.0, float(above[0]) * frame_sec - pad_sec)
    end = min(n / sr, float(above[-1] + 1) * frame_sec + pad_sec)
    return start, end


def pick_window(start, end, seconds):
    """在语音段里取长度为 seconds 的窗口；语音段不够长就整段保留。

    默认居中对齐（不从头硬切）：参考音的作用是音色/韵律，取中段不容易带上
    句首的气口或句尾的拖音。
    """
    span = end - start
    if span <= seconds:
        return start, end, False
    mid = start + span / 2.0
    s = max(start, min(mid - seconds / 2.0, end - seconds))
    return s, s + seconds, True


def process(paths, out_dir, seconds, target_sr, force, dry_run):
    try:
        import torch
        import torchaudio
    except ImportError as e:
        raise SystemExit(f"需要 torch + torchaudio：{e}")

    files = find_audio(paths)
    if not files:
        raise SystemExit("没找到任何音频文件，检查 --refs 指向的目录")

    os.makedirs(out_dir, exist_ok=True) if not dry_run else None
    rows = []
    for src in files:
        try:
            wav, sr = torchaudio.load(src)
        except Exception as e:
            print(f"[skip] {os.path.basename(src)} 读不了：{type(e).__name__}: {e}")
            continue

        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        # 先重采样再切：切点按秒算，重采样后能量帧更细（20 ms 对应更少样本）
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        start, end = speech_span(wav, target_sr)
        s, e, cut = pick_window(start, end, seconds)
        seg = wav[:, int(s * target_sr):int(e * target_sr)]

        stem = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(out_dir, f"{stem}_{int(seconds)}s.wav" if float(seconds).is_integer()
                           else f"{stem}_{seconds}s.wav")
        orig_sec = wav.shape[-1] / target_sr
        new_sec = seg.shape[-1] / target_sr
        saving = max(orig_sec - new_sec, 0) * COST_PER_SEC

        if not dry_run:
            if os.path.exists(dst) and not force:
                print(f"[skip] 已存在：{os.path.relpath(dst, cfg.PROJECT_ROOT)}（要覆盖加 --force）")
            else:
                torchaudio.save(dst, seg, target_sr, bits_per_sample=16)
                print(f"[save] {os.path.relpath(dst, cfg.PROJECT_ROOT)}  {new_sec:.2f}s")
        rows.append({"stem": stem, "src": src, "dst": dst,
                     "orig": orig_sec, "new": new_sec, "saving": saving,
                     "sr": sr, "cut": cut, "ok": new_sec >= 2.5})

    print("\n" + "=" * 76)
    print(f"{'音色':<14}{'原时长':>9}{'新时长':>9}{'省/条':>9}   说明")
    print("-" * 76)
    for r in rows:
        note = ""
        if not r["cut"]:
            note = "语音段不足，整段保留"
        if not r["ok"]:
            note = (note + "；" if note else "") + "不足 2.5s，音色可能不稳，建议换更长的录音"
        print(f"{r['stem']:<14}{r['orig']:>8.2f}s{r['new']:>8.2f}s"
              f"{r['saving']:>8.2f}s   {note}")
    total_save = sum(r["saving"] for r in rows) / max(len(rows), 1)
    print("-" * 76)
    print(f"按音色均摊，单条合成约省 {total_save:.2f}s（系数 {COST_PER_SEC * 1000:.0f} ms/秒）")

    print("\n贴回 tts_config.SPK_POOL（prompt_wav 换成裁剪后的相对路径）：")
    for r in rows:
        rel = os.path.relpath(r["dst"], cfg.BASE_DIR).replace(os.sep, "/")
        print(f'    {{"id": "{r["stem"]}", "gender": "", "weight": 1.0, "prompt_wav": "{rel}"}}')
    print("\n裁完先各听 1~2 条确认音色没走、没截掉气口，再跑 bench.py 对比。")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="参考音裁剪 + 统一重采样（24 kHz 单声道）")
    ap.add_argument("--refs", nargs="*", default=[os.path.join(cfg.BASE_DIR, "refs")],
                    help="参考音目录或文件列表，默认 tts_gen/refs")
    ap.add_argument("--out", default=os.path.join(cfg.BASE_DIR, "refs_trim"),
                    help="输出目录（默认 tts_gen/refs_trim，不会覆盖原始 refs/）")
    ap.add_argument("--seconds", type=float, default=4.0,
                    help="裁到多少秒（默认 4.0，官方建议区间 3~10）")
    ap.add_argument("--sr", type=int, default=24000, help="输出采样率（默认 24 kHz，与 CosyVoice3 一致）")
    ap.add_argument("--force", action="store_true", help="覆盖输出目录里同名文件")
    ap.add_argument("--dry-run", action="store_true", help="只打印结果，不写文件")
    args = ap.parse_args(argv)

    if args.seconds < 2.5:
        print(f"[warn] --seconds {args.seconds} 偏短，参考音不足 2.5s 时音色/韵律容易不稳")
    return process(args.refs, args.out, args.seconds, args.sr, args.force, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
