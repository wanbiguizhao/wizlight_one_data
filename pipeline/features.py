# -*- coding: utf-8 -*-
"""40 维 Fbank 特征提取（numpy 实现，与端侧 C 严格同参）。

参数固定为 16 kHz / 25 ms 窗 / 10 ms 帧移 / 512 点 FFT / 40 Mel / 整句 CMVN。
``export_c_tables()`` 会把窗函数和 Mel 三角滤波器（以 FFT bin 边界表示）
导出成 C 头文件，ESP32 侧直接 include，杜绝两边手抄参数导致漂移。
"""

import math
import os

import numpy as np

import config

# 提前算好，避免每帧重复构造
_MEL_CACHE = {}


# ==========================================================================
# Mel 滤波器
# ==========================================================================
def hz_to_mel(freq):
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_bin_table(cfg=None):
    """返回 (left, center, right) 三个 int 数组，长度均为 n_mels。

    三角滤波器定义在 FFT bin 域：
        w[b] = (b-left)/(center-left)      left  <= b <= center
        w[b] = (right-b)/(right-center)    center < b <= right
    """
    cfg = cfg or config.FEATURE
    key = (cfg["sample_rate"], cfg["n_fft"], cfg["n_mels"], cfg["fmin"], cfg["fmax"])
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]

    sr = float(cfg["sample_rate"])
    n_fft = int(cfg["n_fft"])
    n_bins = n_fft // 2 + 1

    mel_lo = float(hz_to_mel(cfg["fmin"]))
    mel_hi = float(hz_to_mel(cfg["fmax"]))
    mel_points = np.linspace(mel_lo, mel_hi, cfg["n_mels"] + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(np.int32)
    bins = np.clip(bins, 0, n_bins - 1)
    bins = np.maximum.accumulate(bins)

    # 极端参数下可能出现连续相等，手工撑开，保证三角形非退化
    for i in range(1, len(bins)):
        if bins[i] <= bins[i - 1]:
            bins[i] = min(bins[i - 1] + 1, n_bins - 1)
    bins = np.maximum.accumulate(bins)
    if bins[-1] <= bins[-2]:
        bins[-1] = min(bins[-2] + 1, n_bins - 1)

    left, center, right = bins[:-2], bins[1:-1], bins[2:]
    _MEL_CACHE[key] = (left, center, right)
    return left, center, right


def mel_filterbank(cfg=None):
    """稠密 Mel 矩阵，形状 [n_mels, n_fft//2+1]，float32。"""
    cfg = cfg or config.FEATURE
    key = ("dense", cfg["n_fft"], cfg["n_mels"], cfg["fmin"], cfg["fmax"],
           cfg["sample_rate"])
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]

    left, center, right = mel_bin_table(cfg)
    n_bins = cfg["n_fft"] // 2 + 1
    mat = np.zeros((cfg["n_mels"], n_bins), dtype=np.float32)
    for i in range(cfg["n_mels"]):
        l, c, r = int(left[i]), int(center[i]), int(right[i])
        for b in range(l, c + 1):
            mat[i, b] = (b - l) / float(max(c - l, 1))
        for b in range(c + 1, r + 1):
            mat[i, b] = (r - b) / float(max(r - c, 1))
    _MEL_CACHE[key] = mat
    return mat


def hamming_window(length):
    """与 C 侧导出的窗完全一致：0.54 - 0.46*cos(2*pi*n/(N-1))。"""
    n = np.arange(length, dtype=np.float64)
    return (0.54 - 0.46 * np.cos(2.0 * np.pi * n / max(length - 1, 1))).astype(np.float32)


# ==========================================================================
# 特征提取
# ==========================================================================
def fbank(wav, cfg=None):
    """波形 -> [T, 40] log-Mel 特征（未归一化）。"""
    cfg = cfg or config.FEATURE
    sr = int(cfg["sample_rate"])
    win = int(cfg["win_length"])
    hop = int(cfg["hop_length"])
    n_fft = int(cfg["n_fft"])

    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    if x.size == 0:
        raise ValueError("空音频")

    # 预加重
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - cfg["preemphasis"] * x[:-1]

    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    frames = frames[: 1 + (y.size - win) // hop]
    if frames.shape[0] == 0:
        frames = frames.reshape(1, win)

    windowed = frames * hamming_window(win)[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2) / float(n_fft)
    mel = power @ mel_filterbank(cfg).T
    return np.log(np.maximum(mel, cfg["log_eps"])).astype(np.float32)


def utterance_cmvn(feat, cfg=None):
    """整句 CMVN：所有有效帧、所有 Mel 维共享一组均值/标准差。"""
    cfg = cfg or config.FEATURE
    feat = np.asarray(feat, dtype=np.float32)
    mean = float(feat.mean())
    std = float(feat.std())
    return ((feat - mean) / (std + cfg["cmvn_eps"])).astype(np.float32)


def silence_norm_value(cfg=None, mean=0.0, std=1.0):
    """归一化之后的「静音」数值：(log_eps - mean) / (std + eps)。

    为什么不用 0：CMVN 之后 0 代表「本句平均能量帧」，是实打实的声音，
    补 0 等于往句尾塞了一段均值能量的噪声；补静音值才和「先补静音再做 CMVN」
    严格等价，模型学到的句尾语义也才是「没声音了」。
    """
    cfg = cfg or config.FEATURE
    return float((math.log(float(cfg["log_eps"])) - mean) / (std + float(cfg["cmvn_eps"])))


def pad_to(feat, max_frames=None, cfg=None, pad_value=0.0):
    """截断或补齐到固定帧数；pad_value 默认 0 仅为兼容老调用。"""
    cfg = cfg or config.FEATURE
    max_frames = int(max_frames or cfg["max_frames"])
    feat = np.asarray(feat, dtype=np.float32)
    t = feat.shape[0]
    if t == max_frames:
        return feat
    if t > max_frames:
        return feat[:max_frames]
    pad = np.full((max_frames - t, feat.shape[1]), float(pad_value), dtype=np.float32)
    return np.vstack([feat, pad])


def bucket_frames(frames, cfg=None):
    """把有效帧数向上取整到 length_bucket 的整数倍（封顶 max_frames）。

    为什么必须取整：池化（mean+energy）对 T 敏感，训练时 batch 补到最长、
    推理时不补，会让同一句话拿到两套池化特征（实测掉 9 个百分点）。
    统一按桶对齐后，训练/PC 验证/端侧看到的是同一个 T，
    代价只是最多 length_bucket-1 帧静音（默认 31 帧 ≈ 0.31 s）。
    """
    cfg = cfg or config.FEATURE
    frames = max(1, int(frames))
    bucket = int(cfg.get("length_bucket", 1) or 1)
    max_frames = int(cfg["max_frames"])
    if bucket <= 1:
        return min(frames, max_frames)
    return min(max_frames, int(math.ceil(frames / float(bucket))) * bucket)


def _extract_normed(wav, cfg):
    """内部实现：返回 (归一化特征, 有效帧数, 该句的静音填充值)。"""
    feat = fbank(wav, cfg)
    n_frames = int(feat.shape[0])
    mean = float(feat.mean())
    std = float(feat.std())
    normed = ((feat - mean) / (std + float(cfg["cmvn_eps"]))).astype(np.float32)
    return normed, n_frames, silence_norm_value(cfg, mean, std)


def extract(wav, cfg=None):
    """波形 -> (归一化后的 [T,40], 有效帧数)，不补帧。"""
    cfg = cfg or config.FEATURE
    normed, n_frames, _ = _extract_normed(wav, cfg)
    return normed, n_frames


def extract_input(wav, cfg=None):
    """波形 -> 模型输入用的 [bucket(T), 40]：只含有效帧 + 按桶补齐的静音。

    训练、PC 验证、端侧都走这条语义：T = bucket_frames(有效帧数)，
    补齐段是归一化静音值（不是 0）。ESP32 前端也应该补到同一个桶再调用推理。
    """
    cfg = cfg or config.FEATURE
    max_frames = int(cfg["max_frames"])
    normed, n_frames, pad_value = _extract_normed(wav, cfg)
    t = bucket_frames(min(n_frames, max_frames), cfg)
    return pad_to(normed[:max_frames], t, cfg, pad_value=pad_value)


def extract_fixed(wav, cfg=None):
    """波形 -> [max_frames, 40] 定长特征（补的是归一化静音值）。

    训练集落盘和 verify_all/ref 特征形状校验仍走这条定长路径；
    模型本身不要求定长，训练时按样本有效帧裁剪。
    """
    cfg = cfg or config.FEATURE
    normed, _, pad_value = _extract_normed(wav, cfg)
    return pad_to(normed, cfg["max_frames"], cfg, pad_value=pad_value)


def extract_fixed_with_len(wav, cfg=None):
    """波形 -> (定长 [max_frames,40], 有效帧数, 静音填充值)，给技能2 落盘用。"""
    cfg = cfg or config.FEATURE
    normed, n_frames, pad_value = _extract_normed(wav, cfg)
    max_frames = int(cfg["max_frames"])
    return pad_to(normed, max_frames, cfg, pad_value=pad_value), min(n_frames, max_frames), pad_value


def extract_file(path, cfg=None):
    import audio_io

    wav, sr = audio_io.read_wav(path)
    if sr != int(cfg["sample_rate"] if cfg else config.SAMPLE_RATE):
        wav = audio_io.resample_linear(wav, sr, cfg["sample_rate"] if cfg else config.SAMPLE_RATE)
    return extract_fixed(wav, cfg)


# ==========================================================================
# 导出 C 侧查找表
# ==========================================================================
def export_c_tables(path, cfg=None):
    """把窗函数 + Mel bin 边界写成 C 头文件，供 ESP32 使用。"""
    cfg = cfg or config.FEATURE
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    win = hamming_window(int(cfg["win_length"]))
    left, center, right = mel_bin_table(cfg)

    def fmt_int_array(name, values):
        lines = [f"static const int16_t {name}[{len(values)}] = {{"]
        for i in range(0, len(values), 20):
            chunk = ", ".join(str(int(v)) for v in values[i:i + 20])
            lines.append("    " + chunk + ",")
        lines.append("};")
        return "\n".join(lines)

    def fmt_float_array(name, values):
        lines = [f"static const float {name}[{len(values)}] = {{"]
        for i in range(0, len(values), 8):
            chunk = ", ".join(f"{float(v):.9f}f" for v in values[i:i + 8])
            lines.append("    " + chunk + ",")
        lines.append("};")
        return "\n".join(lines)

    text = f"""/* 自动生成：pipeline/features.py::export_c_tables()
 * 请勿手改。Python 与 ESP32 必须使用完全相同的特征参数。
 *
 * 长度语义：VC_FBANK_MAX_FRAMES 是窗口上限，不是每句必须凑满的帧数。
 *   推理时只算有效帧（vc_model_infer 的 frames 参数），短句不补帧；
 *   需要补帧时（训练 batch 对齐）补的是归一化之后的静音值
 *   s = (log(VC_FBANK_LOG_EPS) - mean) / (std + VC_FBANK_CMVN_EPS)，
 *   不是 0 —— 0 在 CMVN 域等于“本句平均能量帧”，语义是错的。
 */
#ifndef VC_FBANK_TABLES_H
#define VC_FBANK_TABLES_H

#include <stdint.h>

#define VC_FBANK_SAMPLE_RATE   {int(cfg['sample_rate'])}
#define VC_FBANK_WIN_LENGTH    {int(cfg['win_length'])}
#define VC_FBANK_HOP_LENGTH    {int(cfg['hop_length'])}
#define VC_FBANK_FFT_SIZE      {int(cfg['n_fft'])}
#define VC_FBANK_NUM_MELS      {int(cfg['n_mels'])}
#define VC_FBANK_NUM_BINS      {int(cfg['n_fft']) // 2 + 1}
#define VC_FBANK_MAX_FRAMES    {int(cfg['max_frames'])}
#define VC_FBANK_PREEMPH       {float(cfg['preemphasis']):.9f}f
#define VC_FBANK_LOG_EPS       {float(cfg['log_eps']):.9e}f
#define VC_FBANK_CMVN_EPS      {float(cfg['cmvn_eps']):.9e}f

/* Hamming 窗：w[n] = 0.54 - 0.46*cos(2*pi*n/(N-1)) */
{fmt_float_array('vc_fbank_window', win)}

/* 每个 Mel 滤波器的 FFT bin 边界（左闭右闭） */
{fmt_int_array('vc_mel_left', left)}
{fmt_int_array('vc_mel_center', center)}
{fmt_int_array('vc_mel_right', right)}

#endif /* VC_FBANK_TABLES_H */
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path
