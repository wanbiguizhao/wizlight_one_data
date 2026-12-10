# -*- coding: utf-8 -*-
"""sim-to-real 声学诊断：对比真实录音与 TTS 合成数据的分布差异。

只读 wav/json，不写盘、不画图、不依赖 torch。输出：
  A 模型视角   json 汇总：label 命中、reason 分布、时长对照
  B 波形视角   逐条：电平 / VAD 首尾静音 / 频谱质心带宽 / 数字静音帧占比
  C 组间对比   CMVN 域标量 + 逐维均值漂移 top8
  D 洗白实验   真实数据 VAD 重裁 + RMS 归一后重算，看漂移是否收敛

用法（在 pipeline 目录下）:
    python diag_sim2real.py build/mic_dump2 build/mic_dump_smoke
"""

import json
import math
import os
import sys
from collections import Counter

import numpy as np

import audio_io
import config
import features

CFG = config.FEATURE
SR = int(CFG["sample_rate"])
WIN = int(CFG["win_length"])
HOP = int(CFG["hop_length"])

def list_items(d):
    out = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".wav"):
            continue
        js = os.path.join(d, name[:-4] + ".json")
        meta = None
        if os.path.exists(js):
            try:
                with open(js, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                meta = None
        out.append((name, os.path.join(d, name), meta))
    return out

def frame_energy_db(x):
    n = 1 + (len(x) - WIN) // HOP
    if n <= 0:
        return np.full(1, -120.0)
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n].astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1)) + 1e-10
    return 20.0 * np.log10(rms)

def vad_stats(x):
    db = frame_energy_db(x)
    floor = float(np.percentile(db, 10))
    peak = float(np.percentile(db, 95))
    thr = floor + max(6.0, 0.15 * (peak - floor))
    mask = db > thr
    if not mask.any():
        return dict(mask=mask, speech_ratio=0.0, head_sil=float("nan"), tail_sil=float("nan"))
    first = int(np.argmax(mask))
    last = len(mask) - 1 - int(np.argmax(mask[::-1]))
    return dict(mask=mask, speech_ratio=float(mask.mean()),
                head_sil=first * HOP / SR, tail_sil=last * HOP / SR)

def spectral_stats(x, mask):
    n = 1 + (len(x) - WIN) // HOP
    if n <= 0:
        return float("nan"), float("nan")
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
    if mask.shape[0] == n and mask.any():
        frames = frames[mask]
    spec = np.abs(np.fft.rfft(frames * features.hamming_window(WIN), axis=1)) ** 2
    freqs = np.fft.rfftfreq(WIN, 1.0 / SR)
    tot = spec.sum(axis=1) + 1e-12
    centroid = float(np.mean((spec * freqs).sum(axis=1) / tot))
    bw = float(np.mean(np.sqrt((spec * (freqs - centroid) ** 2).sum(axis=1) / tot)))
    return centroid, bw

def feat_stats(x):
    f = features.fbank(x, CFG)
    mean, std = float(f.mean()), float(f.std())
    normed = features.utterance_cmvn(f, CFG)
    snv = features.silence_norm_value(CFG, mean=mean, std=std)
    # 数字静音帧：整帧 40 维都贴着静音值。TTS 的干净空隙贴得住；
    # 真实麦克风的底噪贴不住，这正是 utterance_cmvn 整体漂移的源头。
    sil = float(np.mean(np.max(np.abs(normed - snv), axis=1) < 0.1))
    return dict(raw_mean=mean, raw_std=std, snv=snv, min_mel=float(f.min()),
                sil_ratio=sil, n_frames=int(f.shape[0]),
                bucket=int(features.bucket_frames(min(int(f.shape[0]), int(CFG["max_frames"])), CFG)),
                pdm=normed.mean(axis=0))

def clean_wav(x, vs):
    """洗白：VAD 重裁（前留 0.1 s、后留 0.2 s）+ RMS 归一到 -20 dBFS。"""
    mask = vs["mask"]
    if not mask.any():
        return x
    a = max(0, int(np.argmax(mask)) * HOP - int(0.10 * SR))
    b = min(len(x), (len(mask) - 1 - int(np.argmax(mask[::-1]))) * HOP + WIN + int(0.20 * SR))
    y = x[a:b].astype(np.float64)
    r = float(np.sqrt(np.mean(y * y))) + 1e-9
    return np.clip(y * 0.1 / r, -1.0, 1.0).astype(np.float32)

def analyze_group(title, d):
    rows = []
    for name, wav, meta in list_items(d):
        x, sr = audio_io.read_wav(wav)
        if sr != SR:
            x = audio_io.resample_linear(x, sr, SR)
        vs = vad_stats(x)
        cen, bw = spectral_stats(x, vs["mask"])
        dbfs = 20.0 * math.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-10)
        rows.append(dict(name=name, meta=meta, dur=len(x) / SR, dbfs=dbfs, vs=vs,
                         centroid=cen, bw=bw,
                         fs=feat_stats(x), cfs=feat_stats(clean_wav(x, vs))))

    print(f"\n===== {title}  ({d}, {len(rows)} 条) =====")

    print("-- A 模型视角 --")
    print(f"{'文件':<22}{'label→intent':<26}{'V':<3}{'conf':<7}{'reason':<18}{'json_s':>6}{'wav_s':>7}{'T':>4}")
    reasons, hit = Counter(), 0
    for r in rows:
        m = r["meta"] or {}
        label, intent = str(m.get("label", "")), str(m.get("intent", "")) or "<无效>"
        hit += int(intent == label)
        reasons[str(m.get("reason", "")) or "-"] += 1
        print(f"{r['name']:<22}{(label + '→' + intent)[:24]:<26}"
              f"{'T' if m.get('valid') else 'F':<3}{float(m.get('confidence', 0)):<7.3f}"
              f"{(str(m.get('reason', '')) or '-')[:16]:<18}"
              f"{float(m.get('duration_sec', 0)):>6.2f}{r['dur']:>7.2f}{r['fs']['bucket']:>4d}")
    print(f"label 命中 {hit}/{len(rows)}   reasons: {dict(reasons)}")

    print("-- B 波形视角（逐条）--")
    print(f"{'文件':<22}{'dBFS':>7}{'head_s':>7}{'tail_s':>7}{'spch%':>7}{'centroid':>9}{'bw':>6}{'min_mel':>9}{'sil帧%':>7}")
    for r in rows:
        print(f"{r['name']:<22}{r['dbfs']:>7.1f}{r['vs']['head_sil']:>7.2f}{r['vs']['tail_sil']:>7.2f}"
              f"{r['vs']['speech_ratio'] * 100:>7.1f}{r['centroid']:>9.0f}{r['bw']:>6.0f}"
              f"{r['fs']['min_mel']:>9.2f}{r['fs']['sil_ratio'] * 100:>7.1f}")

    def col(fn):
        return [fn(r) for r in rows]

    g = dict(
        dur=float(np.mean(col(lambda r: r["dur"]))),
        dbfs=float(np.mean(col(lambda r: r["dbfs"]))),
        speech=float(np.mean(col(lambda r: r["vs"]["speech_ratio"]))),
        centroid=float(np.mean(col(lambda r: r["centroid"]))),
        raw_mean=float(np.mean(col(lambda r: r["fs"]["raw_mean"]))),
        raw_std=float(np.mean(col(lambda r: r["fs"]["raw_std"]))),
        snv=float(np.mean(col(lambda r: r["fs"]["snv"]))),
        min_mel=float(np.mean(col(lambda r: r["fs"]["min_mel"]))),
        sil=float(np.mean(col(lambda r: r["fs"]["sil_ratio"]))),
        bucket=float(np.mean(col(lambda r: r["fs"]["bucket"]))),
        pdm=np.mean(col(lambda r: r["fs"]["pdm"]), axis=0),
        c_raw_mean=float(np.mean(col(lambda r: r["cfs"]["raw_mean"]))),
        c_raw_std=float(np.mean(col(lambda r: r["cfs"]["raw_std"]))),
        c_snv=float(np.mean(col(lambda r: r["cfs"]["snv"]))),
        c_min_mel=float(np.mean(col(lambda r: r["cfs"]["min_mel"]))),
        c_sil=float(np.mean(col(lambda r: r["cfs"]["sil_ratio"]))),
        c_bucket=float(np.mean(col(lambda r: r["cfs"]["bucket"]))),
    )
    return dict(rows=rows, g=g)

def cross_report(R, S):
    gr, gs = R["g"], S["g"]
    print("\n===== C/D 组间对比（cleaned = 真实数据洗白后）=====")
    print(f"{'指标':<14}{'real':>10}{'cleaned':>10}{'smoke':>10}")

    def line(name, a, b, c):
        f = lambda v: f"{v:>10.2f}" if isinstance(v, float) else f"{str(v):>10}"
        print(f"{name:<14}{f(a)}{f(b)}{f(c)}")

    line("cmvn_mean", gr["raw_mean"], gr["c_raw_mean"], gs["raw_mean"])
    line("cmvn_std", gr["raw_std"], gr["c_raw_std"], gs["raw_std"])
    line("sil_norm_val", gr["snv"], gr["c_snv"], gs["snv"])
    line("min_mel", gr["min_mel"], gr["c_min_mel"], gs["min_mel"])
    line("sil帧%", gr["sil"] * 100, gr["c_sil"] * 100, gs["sil"] * 100)
    line("bucket_T", gr["bucket"], gr["c_bucket"], gs["bucket"])
    line("时长s", gr["dur"], "-", gs["dur"])
    line("dBFS", gr["dbfs"], -20.0, gs["dbfs"])
    line("speech%", gr["speech"] * 100, "-", gs["speech"] * 100)
    line("centroid", gr["centroid"], "-", gs["centroid"])

    diff = gr["pdm"] - gs["pdm"]
    order = np.argsort(-np.abs(diff))[:8]
    print("\nCMVN 后逐维均值漂移 top8（Δ>0 真实侧更响/更吵，Δ<0 更静）:")
    for i in order:
        print(f"  mel{i:02d}: real {gr['pdm'][i]:+.2f}  smoke {gs['pdm'][i]:+.2f}  Δ {diff[i]:+.2f}")

def main():
    real_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("pipeline","build", "mic_dump2")
    smoke_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("pipeline","build", "mic_dump_smoke")
    R = analyze_group("真实 real", real_dir)
    S = analyze_group("合成 smoke", smoke_dir)
    cross_report(R, S)

if __name__ == "__main__":
    main()