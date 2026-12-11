# -*- coding: utf-8 -*-
"""WAV 读写、重采样、离线伪语音合成与信号级增强。

只依赖 numpy + 标准库，不依赖 soundfile / librosa / torchaudio，
这样在只装了 numpy 的机器上也能把整条链路跑通。
"""

import math
import os
import struct

import numpy as np

import config


# ==========================================================================
# WAV 读写
# ==========================================================================
def _decode_pcm(raw, fmt_tag, channels, bits):
    if fmt_tag == 3:  # IEEE float
        if bits == 32:
            data = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        elif bits == 64:
            data = np.frombuffer(raw, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"不支持的浮点位宽: {bits}")
    elif fmt_tag == 1:  # PCM
        if bits == 8:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits == 16:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 24:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v & 0x800000, v - 0x1000000, v)
            data = v.astype(np.float32) / 8388608.0
        elif bits == 32:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"不支持的 PCM 位宽: {bits}")
    else:
        raise ValueError(f"不支持的 WAV 编码: fmt_tag={fmt_tag}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32)


def read_wav(path):
    """读 WAV，返回 (float32 单声道 [-1,1], sample_rate)。

    支持 PCM 8/16/24/32 与 IEEE float 32/64，兼容 WAVE_FORMAT_EXTENSIBLE。
    多声道自动混成单声道。
    """
    with open(path, "rb") as f:
        blob = f.read()

    if len(blob) < 44 or blob[0:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"不是合法 WAV 文件: {path}")

    fmt_tag = channels = sample_rate = bits = None
    data_raw = None
    pos = 12
    while pos + 8 <= len(blob):
        chunk_id = blob[pos:pos + 4]
        chunk_size = struct.unpack("<I", blob[pos + 4:pos + 8])[0]
        body = blob[pos + 8:pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            if len(body) < 16:
                raise ValueError(f"fmt 块损坏: {path}")
            fmt_tag, channels, sample_rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if fmt_tag == 0xFFFE and len(body) >= 26:
                # WAVE_FORMAT_EXTENSIBLE: 真正的编码在前 2 字节 GUID
                fmt_tag = struct.unpack("<H", body[24:26])[0]
        elif chunk_id == b"data":
            # 有些流式写入器把 data 长度写成 0xFFFFFFFF，无法校验；其余情况
            # 声明长度和实际字节数不一致，说明文件被截断/损坏。
            if chunk_size != 0xFFFFFFFF and len(body) != chunk_size:
                raise ValueError(
                    f"data 块不完整: 声明 {chunk_size} 字节，实际 {len(body)} 字节"
                )
            data_raw = body
        pos += 8 + chunk_size + (chunk_size & 1)   # RIFF 块按偶数字节对齐

    if fmt_tag is None or data_raw is None or channels is None:
        raise ValueError(f"WAV 缺少 fmt/data 块: {path}")

    samples = _decode_pcm(data_raw, fmt_tag, channels, bits)
    return samples, int(sample_rate)


def write_wav(path, samples, sample_rate=None):
    """写 16 kHz / 16 bit / 单声道 PCM WAV。"""
    import wave

    sample_rate = int(sample_rate or config.SAMPLE_RATE)
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    x = np.clip(x, -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(config.CHANNELS)
        w.setsampwidth(config.SAMPLE_WIDTH_BYTES)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def inspect_wav(path):
    """只读文件头，返回格式信息，用于批量校验而不必解码全部采样。

    额外返回 ``data_bytes`` / ``data_offset`` / ``data_complete``，
    批量统计时长时可以据此发现被截断的 data 块，而不是把文件长度硬当成音频。
    """
    with open(path, "rb") as f:
        head = f.read(65536)
    if len(head) < 44 or head[0:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError(f"不是合法 WAV: {path}")
    pos = 12
    info = {}
    data_bytes = None
    data_offset = None
    while pos + 8 <= len(head):
        chunk_id = head[pos:pos + 4]
        size = struct.unpack("<I", head[pos + 4:pos + 8])[0]
        if chunk_id == b"fmt ":
            fmt_tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", head[pos + 8:pos + 24])
            info = {"format": fmt_tag, "channels": ch, "sample_rate": sr, "bits": bits}
        elif chunk_id == b"data":
            data_bytes = size
            data_offset = pos + 8
        pos += 8 + size + (size & 1)

    total = os.path.getsize(path)
    block = max(1, info.get("channels", 1) * info.get("bits", 16) // 8)
    if data_offset is None:
        data_offset = 44
    if data_bytes == 0xFFFFFFFF:
        data_bytes = max(0, total - data_offset)
    complete = data_bytes is not None and data_offset + data_bytes <= total
    if data_bytes is None:
        data_bytes = max(0, total - 44)

    info["bytes"] = total
    info["data_bytes"] = int(data_bytes)
    info["data_offset"] = int(data_offset)
    info["data_complete"] = bool(complete)
    info["frames"] = max(0, int(data_bytes) // block)
    info["duration"] = info["frames"] / float(info.get("sample_rate", config.SAMPLE_RATE))
    return info


def check_canonical_wav(path, sample_rate=None, channels=None, bits=16):
    """断言 wav 符合训练格式；不符合直接抛错，避免脏数据静默进数据集。"""
    info = inspect_wav(path)
    sample_rate = int(sample_rate or config.SAMPLE_RATE)
    channels = int(channels or config.CHANNELS)
    if info["sample_rate"] != sample_rate:
        raise ValueError(f"采样率不是 {sample_rate}: {path} -> {info['sample_rate']}")
    if info["channels"] != channels:
        raise ValueError(f"不是单声道: {path} -> {info['channels']}")
    if info["bits"] != bits:
        raise ValueError(f"位深不是 {bits}bit: {path} -> {info['bits']}")
    return info


# ==========================================================================
# 基础信号处理
# ==========================================================================
def resample_linear(x, sr_in, sr_out):
    """线性插值重采样。数据生成阶段够用；生产环境可换 sox/ffmpeg。"""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    sr_in, sr_out = int(sr_in), int(sr_out)
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    n_out = max(1, int(round(len(x) * sr_out / float(sr_in))))
    src_t = np.arange(len(x), dtype=np.float64) / sr_in
    dst_t = np.arange(n_out, dtype=np.float64) / sr_out
    return np.interp(dst_t, src_t, x).astype(np.float32)


def resample_antialias(x, sr_in, sr_out):
    """任意比例重采样；降采样时只保留目标 Nyquist 内的频点，不产生折叠。

    与 ``resample_linear`` 的区别：线性插值在 24k -> 16k 时会把 8~12 kHz
    折进 0~4 kHz，命令词的辅音频段会被污染。这里在频域截断，训练/推理都该用它。
    首尾做 1% 长度的镜像填充，避免 FFT 循环卷积把两端接回一起。
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    sr_in, sr_out = int(sr_in), int(sr_out)
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)

    n = x.size
    n_out = int(round(n * sr_out / float(sr_in)))
    pad = max(8, n // 100)
    pad = min(pad, n - 1) if n > 2 else 0
    padded = np.pad(x, (pad, pad), mode="reflect") if pad > 0 else x

    n_pad = padded.size
    m = n_pad * sr_out / float(sr_in)
    m_int = int(round(m))
    m_bins = m_int // 2 + 1

    spec = np.fft.rfft(padded)
    kept = np.zeros(m_bins, dtype=complex)
    k = min(spec.size, m_bins)
    kept[:k] = spec[:k]
    y = np.fft.irfft(kept, m_int) * (m_int / float(n_pad))

    trim = int(round(pad * sr_out / float(sr_in)))
    y = y[trim:trim + n_out] if trim > 0 else y[:n_out]
    if y.size < n_out:
        y = np.pad(y, (0, n_out - y.size), mode="edge")
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def peak_normalize(x, peak=0.9):
    x = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m < 1e-8:
        return x
    return (x * (peak / m)).astype(np.float32)


def rms(x):
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def fft_convolve(x, ir):
    """FFT 卷积（比 np.convolve 快很多，混响增强用）。"""
    x = np.asarray(x, dtype=np.float32)
    ir = np.asarray(ir, dtype=np.float32)
    n = 1 << int(math.ceil(math.log2(len(x) + len(ir) - 1)))
    X = np.fft.rfft(x, n)
    H = np.fft.rfft(ir, n)
    y = np.fft.irfft(X * H, n)[: len(x) + len(ir) - 1]
    return y.astype(np.float32)


def add_room_reverb(x, rng, sr=None, rt60=0.30, drr_db=12.0):
    """按 DRR 参数化的房间混响：直达声幅度保持 1，拖尾能量由 drr_db 决定。

    不用「干湿比例」混合：那种写法会把直达声压低、再对湿信号做峰值归一化，
    等于把能量变化又抵消一次，表达不了「麦克风离说话人有多远」。
    这里把 IR 写成
        h[0] = 1                                  （直达声）
        h[t>0] = 指数衰减噪声，总能量 = 10^(-DRR/10)
    卷积后直达声不变，混响能量严格等于 DRR，rt60 控制拖尾长度。
    """
    sr = int(sr or config.SAMPLE_RATE)
    x = np.asarray(x, dtype=np.float32)
    n_ir = max(1, int(rt60 * 1.2 * sr))
    t = np.arange(n_ir, dtype=np.float32) / sr
    ir = rng.standard_normal(n_ir).astype(np.float32) * np.exp(
        -6.9 * t / max(rt60, 1e-3))
    ir[: max(1, int(0.002 * sr))] = 0.0        # 直达声后 2 ms 内不叠混响
    e_tail = float(np.sum(ir.astype(np.float64) ** 2))
    if e_tail > 0:
        ir *= math.sqrt(10.0 ** (-float(drr_db) / 10.0) / e_tail)
    ir[0] += 1.0
    return fft_convolve(x, ir)[: len(x)].astype(np.float32)


def apply_spectral_eq(x, freqs_hz, gains_db, sr=None):
    """零相位频响增益：按 (freqs_hz, gains_db) 曲线改幅度谱，相位不动。

    用来复现真实麦克风/房间的 LTAS 倾斜（实测曲线见 ``config.CHANNEL``）。
    曲线之外的频点按端点值保持平坦；首尾做镜像填充，避免 FFT 循环卷积
    把两端接回一起。
    """
    x = np.asarray(x, dtype=np.float32)
    n = int(x.size)
    if n < 8:
        return x
    sr = int(sr or config.SAMPLE_RATE)
    pad = min(max(64, n // 20), 4096)
    y = np.pad(x, (pad, pad), mode="reflect")
    nfft = 1 << int(math.ceil(math.log2(y.size)))
    gain = np.interp(
        np.fft.rfftfreq(nfft, 1.0 / sr),
        np.asarray(freqs_hz, dtype=np.float64),
        10.0 ** (np.asarray(gains_db, dtype=np.float64) / 20.0),
    )
    out = np.fft.irfft(np.fft.rfft(y, nfft) * gain, nfft)[pad: pad + n]
    return out.astype(np.float32)


def _frame_db(x, win, hop):
    n = 1 + (len(x) - win) // hop
    if n <= 0:
        return np.full(1, -120.0)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.asarray(x, dtype=np.float64), win)[::hop][:n]
    return 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12)


def trim_edge_silence(x, sr=None, keep_head=0.02, keep_tail=0.03, thresh_db=32.0):
    """裁掉首尾静音段（各留几十毫秒边），为「按真实采集窗口重新补边」做准备。

    TTS 输出的首尾静音带着 -34 dB 左右的底噪，而真实录音的预录段几乎是
    数字零；这段差异跟着整句 CMVN 一起进模型，是 sim-real 偏移的来源之一。
    """
    sr = int(sr or config.SAMPLE_RATE)
    x = np.asarray(x, dtype=np.float32)
    win, hop = max(8, int(0.025 * sr)), max(1, int(0.010 * sr))
    db = _frame_db(x, win, hop)
    active = np.where(db > float(np.max(db)) - float(thresh_db))[0]
    if active.size == 0:
        return x
    a = max(0, int(active[0]) * hop - int(keep_head * sr))
    b = min(len(x), int(active[-1]) * hop + win + int(keep_tail * sr))
    return x[a:b]


def add_capture_padding(x, rng, sr=None, pre_roll=(0.16, 0.26), tail=(0.0, 0.18),
                        floor_db=-74.0):
    """按真实采集窗口补「预录 + 尾窗」静音，静音里带极低电平底噪。

    实测真实数据：前静音 0.20 s（p10 0.19 / p90 0.24，来自采集脚本的 250 ms
    预录），静音段电平比语音帧中位低约 70 dB；TTS 数据前静音只有 0.01 s，
    底噪只低 34 dB。这段预录会同时改变有效帧数和整句 CMVN，是 sim-real
    差异里最稳定的一个。底噪电平以「语音帧典型电平」为基准，而不是整句 RMS
    （RMS 里混了大量静音，会算低 ~10 dB）。
    """
    sr = int(sr or config.SAMPLE_RATE)
    x = np.asarray(x, dtype=np.float32)
    win, hop = max(8, int(0.025 * sr)), max(1, int(0.010 * sr))
    speech_db = float(np.percentile(_frame_db(x, win, hop), 50))
    ref = max(10.0 ** ((speech_db + float(floor_db)) / 20.0), 1e-6)

    def quiet(n):
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return (rng.standard_normal(n) * ref).astype(np.float32)

    head = int(rng.uniform(*pre_roll) * sr)
    return np.concatenate([quiet(head), x, quiet(int(rng.uniform(*tail) * sr))])


def insert_pauses(x, rng, sr=None, count=(1, 2), dur=(0.06, 0.30), floor_db=-74.0):
    """在人声内部随机插入 1~2 段短静音，模拟真实说话时的换气/断句。

    实测真实录音：「打开餐厅的灯」中间有 0.58 s 停顿、有声占比只有 75%，
    而 TTS 数据是连贯一口气念完。整句 CMVN + mean/energy 池化对这段静音
    很敏感，模型会把「带停顿」当成本句能量分布发生了变化。
    """
    sr = int(sr or config.SAMPLE_RATE)
    x = np.asarray(x, dtype=np.float32)
    win, hop = max(8, int(0.025 * sr)), max(1, int(0.010 * sr))
    db = _frame_db(x, win, hop)
    active = np.where(db > float(np.percentile(db, 95)) - 25.0)[0]
    if active.size < 4:
        return x
    ref = max(10.0 ** ((float(np.percentile(db, 50)) + float(floor_db)) / 20.0), 1e-6)
    out = x
    for _ in range(int(rng.integers(int(count[0]), int(count[1]) + 1))):
        pos = int(rng.integers(int(active[0]) + 1, int(active[-1]))) * hop
        pos = max(1, min(len(out) - 1, pos))
        n = max(1, int(rng.uniform(*dur) * sr))
        gap = (rng.standard_normal(n) * ref).astype(np.float32)
        out = np.concatenate([out[:pos], gap, out[pos:]])
    return out


def time_stretch(x, factor):
    """变速（会同时变调）。factor>1 变快、时长变短。"""
    factor = float(factor)
    if factor <= 0 or abs(factor - 1.0) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    sr = int(config.SAMPLE_RATE)
    return resample_linear(x, int(round(sr * factor)), sr)


def time_stretch_pitch(x, factor, sr=None, frame_ms=32.0, search_ms=12.0):
    """保音高变速（WSOLA）：只拉长/压缩语速，音高与共振峰不动。

    为什么必须和 ``time_stretch`` 分开：后者是重采样，加速时把基频和共振峰
    一起抬高，等于换了个音色。真实「说得慢」是音高不变、音节被拉长；用重采样
    去模拟慢速，模型学到的其实是「换音色」，所以 spd_slow 一直治不好
    （实测 0.726，操作头只有 0.707）。

    做法：合成帧 50% 重叠相加；每帧在名义分析位置 ±search_ms 内挑一段波形，
    使它和上一帧的自然延续最相似，拼接处相位连续，既不变调也不出现 OLA 的
    周期断裂。TTA 仍然用 ``time_stretch``，保持历史指标可比。

    factor>1 变快、时长变短；输出长度为 ``len(x)/factor``。
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    factor = float(factor)
    if factor <= 0 or abs(factor - 1.0) < 1e-6 or x.size == 0:
        return x.astype(np.float32, copy=True)
    sr = int(sr or config.SAMPLE_RATE)
    n = max(64, int(round(frame_ms * sr / 1000.0)))
    n -= n % 2                          # 偶数帧长，50% 重叠的 Hann 窗和恒为 1
    hs = n // 2                         # 合成帧移
    ha = hs * factor                    # 分析帧移（可为小数）
    if x.size < 2 * n:                  # 太短只剩一两帧，退回重采样
        return resample_linear(x, int(round(sr * factor)), sr)

    n_out = int(round(x.size / factor))
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)
    y = np.zeros(n_out + n, dtype=np.float32)
    wsum = np.zeros(n_out + n, dtype=np.float32)
    search = max(1, int(round(search_ms * sr / 1000.0)))
    last = x.size - n
    heads = np.lib.stride_tricks.sliding_window_view(x, hs)

    start = 0
    m = 0
    while m * hs < n_out:
        if m > 0:
            nominal = int(round(m * ha))
            target = x[start + hs:start + 2 * hs]      # 上一帧之后的自然延续
            lo = max(0, min(nominal - search, last))
            hi = max(lo, min(nominal + search, last))
            if target.size == hs and hi > lo:
                cand = heads[lo:hi + 1]                # 每个候选位置的前半帧
                num = cand @ target
                den = np.sqrt(np.einsum("ij,ij->i", cand, cand)) + 1e-8
                start = lo + int(np.argmax(num / den))
            else:
                start = min(max(nominal, 0), last)
        pos = m * hs
        chunk = x[start:start + n]
        y[pos:pos + chunk.size] += chunk * win[:chunk.size]
        wsum[pos:pos + chunk.size] += win[:chunk.size]
        m += 1

    y = y[:n_out]
    return (y / np.maximum(wsum[:n_out], 1e-6)).astype(np.float32)


def mix_at_snr(speech, noise, snr_db):
    """按指定 SNR 把噪声混进语音，返回等长信号。"""
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if noise.size == 0:
        return speech
    if noise.size < speech.size:
        reps = int(math.ceil(speech.size / float(noise.size)))
        noise = np.tile(noise, reps)
    noise = noise[: speech.size]

    p_speech = float(np.mean(speech ** 2) + 1e-12)
    p_noise = float(np.mean(noise ** 2) + 1e-12)
    target = p_speech / (10.0 ** (snr_db / 10.0))
    noise = noise * math.sqrt(target / p_noise)
    return np.clip(speech + noise, -1.0, 1.0).astype(np.float32)


# ==========================================================================
# 离线伪语音（synthetic 后端）
# --------------------------------------------------------------------------
# 不是用来训练的语音，只保证：
#   1) 是合法的 16 kHz 单声道 wav；
#   2) 不同文本的频谱确实不同（由字符哈希决定共振峰），
#      这样特征提取、数据增强、推理链路都能被真实地走一遍。
# ==========================================================================
def synth_speech(text, pitch=1.0, rate=1.0, seed=0, sr=None):
    sr = int(sr or config.SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    chars = [c for c in str(text) if not c.isspace()]
    if not chars:
        chars = ["嗯"]

    char_dur = 0.13 / max(rate, 0.5)
    gap_dur = 0.025
    total = max(0.45, len(chars) * (char_dur + gap_dur) + 0.12)
    n = int(total * sr)
    out = np.zeros(n, dtype=np.float32)

    cursor = int(0.04 * sr)
    for ch in chars:
        seg_n = max(1, int(char_dur * sr * rng.uniform(0.85, 1.15)))
        if cursor + seg_n >= n:
            break
        t = np.arange(seg_n, dtype=np.float32) / sr
        h = (ord(ch) * 2654435761) & 0xFFFFFFFF
        f0 = float(pitch) * (95.0 + (h % 70))
        f1 = 280.0 + (h >> 3) % 520
        f2 = 900.0 + (h >> 9) % 1300
        f3 = 2400.0 + (h >> 15) % 800

        wave_out = np.zeros(seg_n, dtype=np.float32)
        for freq, amp in ((f0, 0.30), (f1, 0.35), (f2, 0.22), (f3, 0.12)):
            wave_out += amp * np.sin(2 * np.pi * freq * t + (h % 17) * 0.1)
        # 用基频做振幅调制，听起来更像有音节起伏
        wave_out *= 0.65 + 0.35 * np.sin(2 * np.pi * f0 * 0.5 * t)

        env = np.ones(seg_n, dtype=np.float32)
        attack = min(int(0.012 * sr), seg_n // 4 + 1)
        release = min(int(0.03 * sr), seg_n // 3 + 1)
        env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
        env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
        out[cursor:cursor + seg_n] += wave_out * env * rng.uniform(0.75, 1.0)
        cursor += seg_n + int(gap_dur * sr * rng.uniform(0.6, 1.4))

    # 轻微底噪 + 淡入淡出，避免纯音过于干净
    out += rng.standard_normal(n).astype(np.float32) * 1e-4
    fade = min(int(0.01 * sr), n // 2)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return peak_normalize(out, 0.75)


def synth_noise(kind, duration, seed=0, sr=None):
    """生成负样本用噪声：white / pink / silence。"""
    sr = int(sr or config.SAMPLE_RATE)
    n = max(1, int(duration * sr))
    rng = np.random.default_rng(seed)
    if kind == "silence":
        return (rng.standard_normal(n).astype(np.float32) * 1e-4)
    if kind == "white":
        return (rng.standard_normal(n).astype(np.float32) * 0.3)
    if kind == "pink":
        white = rng.standard_normal(n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 1.0))
        y = np.fft.irfft(spec * scale, n).astype(np.float32)
        return peak_normalize(y, 0.5)
    raise ValueError(f"未知噪声类型: {kind}")
