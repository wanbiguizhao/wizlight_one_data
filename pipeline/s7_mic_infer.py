# -*- coding: utf-8 -*-
"""技能7：麦克风实时推理（麦克风 -> 指令结果，不读 wav 文件）。

与技能6（``s6_infer.py``）的关系
--------------------------------
技能6 是「wav 文件 -> 结果」的离线批处理；本脚本只把输入换成实时麦克风，
其余完全复用同一套产物：40 维 Fbank + 整句 CMVN -> 补到 32 帧桶 -> 三头模型
-> room / action / param 解码 -> 统一结果结构（与技能6 逐字段一致）。

为什么必须先切句再推理
----------------------
模型对「整句」做 CMVN（全部有效帧共享一组均值 / 标准差）。拿不到完整句子，
归一化统计量就是错的，概率会明显失真。所以实时链路是

    采集 -> 10 ms 帧能量 VAD -> 段级整句 -> 重采样 16 kHz -> 推理

而不是逐帧滑窗分类。停顿判定（默认 300 ms）决定出结果的延迟。

两种模式
--------
* ``--mode vad``（默认）：检测一句话的起止，说完立刻出结果，一条指令一个结果。
* ``--mode window``：滚动 3.9 s 窗口，每 0.6 s 推理一次，边说边出结果；
  句首句尾不完整时结果会抖，适合调参和观察，不适合当业务输出。

采集后端
--------
* ``sounddevice``（优先，需 ``pip install sounddevice``，跨平台）
* ``winmm``（Windows 自带 waveIn API，ctypes 直连，零第三方依赖）
``--source auto`` 按上面的顺序自动选。

用法
----
    python pipeline/s7_mic_infer.py                      # 默认麦克风 + VAD
    python pipeline/s7_mic_infer.py --list-devices       # 列出输入设备
    python pipeline/s7_mic_infer.py --device 1 --single  # 指定设备，跑一句就退
    python pipeline/s7_mic_infer.py --mode window --window-hop 0.6
    python pipeline/s7_mic_infer.py --jsonl build/mic_results.jsonl
"""

import argparse
import collections
import ctypes
import json
import math
import os
import queue
import sys
import time

import numpy as np

import audio_io
import common
import config
import features
import s6_infer

# 每帧 10 ms，与特征帧移一致，便于把时长与帧数对齐
FRAME_MS = 10.0

STATUS_OK = "✓"
STATUS_REJ = "✗"


# ==========================================================================
# 小工具
# ==========================================================================
def db_fs(x):
    """波形 RMS 的 dBFS 电平（0 dBFS = 满量程）。"""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-12))


def clock():
    return time.strftime("%H:%M:%S")


def _ms_to_frames(ms):
    return max(1, int(round(float(ms) / FRAME_MS)))


# ==========================================================================
# 端点检测：10 ms 帧能量 + 自适应噪声底
# ==========================================================================
class Endpointer:
    """把连续音频流切成一条条完整语句（原采样率，float32）。

    状态机：SILENCE（攒前置预录）-> SPEECH（累计语音）-> 判停出段 -> SILENCE。

    * 起句：连续 3 帧超过阈值（30 ms），前置预录保证不吞字头。
    * 判停：连续 ``end_silence_ms`` 帧低于阈值，出段并去掉尾部静音。
    * 上限：段长到 ``max_utterance_ms`` 强制出段，后续仍讲话则另起一段，
      与训练侧「超长截断」保持同一口径。
    """

    SILENCE = 0
    SPEECH = 1

    def __init__(self, sr, *, vad_db=None, margin_db=10.0, floor_db=-80.0,
                 min_speech_ms=250.0, end_silence_ms=300.0,
                 pre_roll_ms=200.0, max_utterance_ms=None,
                 calibrate_ms=500.0, remove_dc=True):
        self.sr = int(sr)
        self.frame_len = max(1, int(round(self.sr * FRAME_MS / 1000.0)))
        self.fixed_db = vad_db
        self.margin_db = float(margin_db)
        self.floor_db = float(floor_db)
        self.min_frames = _ms_to_frames(min_speech_ms)
        self.end_frames = _ms_to_frames(end_silence_ms)
        self.calib_frames = _ms_to_frames(calibrate_ms)
        self.max_frames = (
            _ms_to_frames(max_utterance_ms) if max_utterance_ms else 0
        )
        self.remove_dc = bool(remove_dc)

        self.pre_roll = collections.deque(
            maxlen=_ms_to_frames(pre_roll_ms)
        )
        self.state = self.SILENCE
        self.seg = []
        self.hot = 0
        self.sil = 0
        self.active = 0          # 段内真正超过阈值的帧数（不含预录）
        self.noise_db = None
        self._calib_left = self.calib_frames
        self._calib_db = []
        self._buf = np.zeros(0, dtype=np.float32)

        self.dropped_short = 0
        self.forced_long = 0
        self._overflow = False

    # ---- 阈值 ----------------------------------------------------------
    def threshold(self):
        """口语阈值（dBFS）。给了 --vad-db 就固定，否则跟随噪声底。"""
        if self.fixed_db is not None:
            return float(self.fixed_db)
        if self.noise_db is None:
            return self.floor_db
        return max(self.noise_db + self.margin_db, self.floor_db)

    def _update_noise(self, db):
        """只在静音期更新噪声底：下降快、上升慢，避免被一句话带跑。"""
        if self.noise_db is None:
            self.noise_db = db
            return
        alpha = 0.05 if db < self.noise_db else 0.005
        self.noise_db = (1.0 - alpha) * self.noise_db + alpha * db

    # ---- 主入口 --------------------------------------------------------
    def feed(self, block):
        """喂一段任意长度音频，返回本次切出的 0..n 条语句（可能为空列表）。"""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return []
        self._buf = (
            np.concatenate((self._buf, block)) if self._buf.size
            else block.copy()
        )

        out = []
        while self._buf.size >= self.frame_len:
            frame = self._buf[: self.frame_len]
            self._buf = self._buf[self.frame_len:]
            seg = self._step(frame)
            if seg is not None:
                out.append(seg)
        return out

    def _step(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        db = db_fs(frame)

        # 校准期：只统计电平，不做检测
        if self._calib_left > 0:
            self._calib_left -= 1
            self._calib_db.append(db)
            self.pre_roll.append(frame)
            if self._calib_left == 0:
                # 20 分位比中位数更抗「一上来就说话」
                self.noise_db = float(np.percentile(self._calib_db, 20))
            return None

        thr = self.threshold()

        if self.state == self.SILENCE:
            self.pre_roll.append(frame)
            if db > thr:
                self.hot += 1
            else:
                self.hot = 0
                self._update_noise(db)

            if self.hot >= 3:
                # 触发帧已经在前置预录里，直接整体作为段头
                self.state = self.SPEECH
                self.seg = list(self.pre_roll)
                self.pre_roll.clear()
                self.active = self.hot
                self.hot = 0
                self.sil = 0
            return None

        # SPEECH
        self.seg.append(frame)
        if db < thr:
            self.sil += 1
        else:
            self.sil = 0
            self.active += 1

        if self.sil >= self.end_frames:
            return self._finish(trim=self.sil, forced=self._overflow)
        if self.max_frames and len(self.seg) >= self.max_frames:
            # 超长不立刻出段，改成「滚窗」只保留最后 max_frames 帧：
            # 灯控指令的关键词（夜灯/模式/调暗）通常在句尾，砍开头保结尾更有用。
            if not self._overflow:
                self.forced_long += 1
                self._overflow = True
            del self.seg[: len(self.seg) - self.max_frames]
        return None

    def _finish(self, trim, forced):
        frames = self.seg[: len(self.seg) - trim] if trim > 0 else list(self.seg)
        active = self.active

        # 出段后回到静音态；把段尾 100 ms 留在预录里，防止紧跟的后半句丢字头
        tail = list(self.seg[-min(len(self.seg), _ms_to_frames(100)):])
        self.seg = []
        self.state = self.SILENCE
        self.sil = 0
        self.hot = 0
        self.active = 0
        self._overflow = False
        self.pre_roll.clear()
        self.pre_roll.extend(tail)

        # 预录里的静音不算语音长度，否则一次短促敲击也会凑够 250 ms
        if active < self.min_frames:
            self.dropped_short += 1
            return None

        audio = np.concatenate(frames).astype(np.float32, copy=False)
        if self.remove_dc:
            audio = (audio - float(audio.mean())).astype(np.float32)
        return audio

    def flush_stats(self):
        return {
            "noise_db": None if self.noise_db is None else round(self.noise_db, 1),
            "threshold_db": round(self.threshold(), 1),
            "dropped_short": self.dropped_short,
            "forced_long": self.forced_long,
        }


# ==========================================================================
# 滚动窗口（--mode window）
# ==========================================================================
class RollingWindow:
    """维护最近 ``window_sec`` 秒音频，每 ``hop_sec`` 秒触发一次推理。"""

    def __init__(self, sr, window_sec, hop_sec, *, vad_db=None,
                 margin_db=10.0, floor_db=-80.0, calibrate_sec=0.5,
                 min_rms_ms=200.0):
        self.sr = int(sr)
        self.keep = int(round(window_sec * sr))
        self.hop = max(1, int(round(hop_sec * sr)))
        self.fixed_db = vad_db
        self.margin_db = float(margin_db)
        self.floor_db = float(floor_db)
        self.min_rms = max(1, int(round(min_rms_ms * sr / 1000.0)))

        self.buf = np.zeros(0, dtype=np.float32)
        self.since = 0
        self.noise_db = None
        self._calib_left = int(round(calibrate_sec * sr))
        self._calib = np.zeros(0, dtype=np.float32)

    def threshold(self):
        if self.fixed_db is not None:
            return float(self.fixed_db)
        if self.noise_db is None:
            return self.floor_db
        return max(self.noise_db + self.margin_db, self.floor_db)

    def _estimate_noise(self):
        n = max(1, int(round(0.01 * self.sr)))
        m = self._calib.size // n
        if m <= 0:
            return
        frames = self._calib[: m * n].reshape(m, n)
        dbs = 20.0 * np.log10(
            np.maximum(np.sqrt(np.mean(frames * frames, axis=1)), 1e-8)
        )
        self.noise_db = float(np.percentile(dbs, 20))

    def feed(self, block):
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return []
        self.buf = (
            np.concatenate((self.buf, block)) if self.buf.size
            else block.copy()
        )
        if self.buf.size > self.keep:
            self.buf = self.buf[-self.keep:]

        if self._calib_left > 0:
            take = min(self._calib_left, block.size)
            self._calib = np.concatenate((self._calib, block[:take]))
            self._calib_left -= take
            if self._calib_left <= 0:
                self._estimate_noise()
            return []

        out = []
        self.since += block.size
        while self.since >= self.hop:
            self.since -= self.hop
            if self.buf.size < int(0.3 * self.sr):
                continue
            if db_fs(self.buf[-self.min_rms:]) > self.threshold():
                out.append(self.buf.copy())
        return out


# ==========================================================================
# 采集后端 1：sounddevice
# ==========================================================================
class SoundDeviceSource:
    name = "sounddevice"

    def __init__(self, device=None, samplerate=None, block_sec=0.1,
                 label=None, channels=1):
        import sounddevice as sd

        self.sd = sd
        self.device = resolve_device(device, sd)
        info = (
            sd.query_devices(self.device) if self.device is not None
            else sd.query_devices(kind="input")
        )
        if int(info["max_input_channels"]) < 1:
            raise RuntimeError(f"设备不是输入设备: {info['name']}")

        # 阵列麦克风可以开 2 通道取平均，通常比单通道信噪比好
        self.channels = min(max(1, int(channels)), int(info["max_input_channels"]))
        self.sr = self._usable_rate(samplerate, info)
        self.block = max(1, int(round(self.sr * block_sec)))
        self.label = label or info["name"]

        self.q = queue.Queue(maxsize=64)
        self.overflows = 0

        def callback(indata, frames, time_info, status):
            if status:
                self.overflows += 1
            mono = (
                indata[:, 0] if indata.shape[1] == 1
                else indata.mean(axis=1)
            ).astype(np.float32, copy=True)
            try:
                self.q.put_nowait(mono)
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.q.put_nowait(mono)
                except (queue.Empty, queue.Full):
                    pass

        self.stream = sd.InputStream(
            device=self.device,
            channels=self.channels,
            samplerate=self.sr,
            blocksize=self.block,
            dtype="float32",
            latency="low",
            callback=callback,
        )
        self.stream.start()
        self._closed = False

    def _usable_rate(self, sr, info):
        """选一个能开目标通道数的 float32 采样率。

        未指定采样率时优先 48/32/16 kHz 这类 16 kHz 的整数倍：设备原生 48 kHz、
        PortAudio 默认给 44100 的话，会先在驱动里做一次 48k->44.1k，再被我们
        重采样到 16k，是两次滤波。直接开 48 kHz 只需一步 3:1 抽取。
        """
        default = int(round(info["default_samplerate"]))
        rates = []
        if sr:                      # 用户显式指定
            rates.append(int(sr))
            rates.append(default)
        else:
            rates.extend([48000, 32000, 16000])
            rates.append(default)
        chans = [c for c in (self.channels, 1) if c >= 1]
        for ch in dict.fromkeys(chans):
            for rate in dict.fromkeys(rates):
                if rate <= 0:
                    continue
                try:
                    self.sd.check_input_settings(
                        device=self.device, samplerate=rate, channels=ch,
                        dtype="float32",
                    )
                except Exception:
                    continue
                self.channels = ch
                return int(rate)
        raise RuntimeError("设备不支持该通道数 / float32 采集")

    def read(self, timeout=0.5):
        return self.q.get(timeout=timeout)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.stream.stop()
        finally:
            self.stream.close()


def resolve_device(spec, sd):
    """``--device`` 支持序号或名字片段；空值走系统默认输入。"""
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return None
    if isinstance(spec, int):
        return spec
    text = str(spec).strip()
    if text.isdigit():
        return int(text)
    best = None
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev["max_input_channels"]) >= 1 and text.lower() in dev["name"].lower():
            best = idx
            break
    if best is None:
        raise RuntimeError(f"找不到名称包含「{text}」的输入设备")
    return best


# ==========================================================================
# 采集后端 2：Windows winmm（零依赖兜底）
# ==========================================================================
_WINMM = {}


def _winmm_api():
    """惰性加载 winmm 的 ctypes 绑定（只初始化一次）。"""
    if _WINMM:
        return _WINMM
    if os.name != "nt":
        raise RuntimeError("winmm 采集仅在 Windows 可用")

    import ctypes
    from ctypes import wintypes as wt

    winmm = ctypes.WinDLL("winmm", use_last_error=True)

    class WAVEFORMATEX(ctypes.Structure):
        _fields_ = [
            ("wFormatTag", wt.WORD),
            ("nChannels", wt.WORD),
            ("nSamplesPerSec", wt.DWORD),
            ("nAvgBytesPerSec", wt.DWORD),
            ("nBlockAlign", wt.WORD),
            ("wBitsPerSample", wt.WORD),
            ("cbSize", wt.WORD),
        ]

    class WAVEHDR(ctypes.Structure):
        _fields_ = [
            ("lpData", ctypes.c_void_p),
            ("dwBufferLength", wt.DWORD),
            ("dwBytesRecorded", wt.DWORD),
            ("dwUser", ctypes.c_size_t),
            ("dwFlags", wt.DWORD),
            ("dwLoops", wt.DWORD),
            ("lpNext", ctypes.c_void_p),
            ("reserved", ctypes.c_size_t),
        ]

    class WAVEINCAPSW(ctypes.Structure):
        _fields_ = [
            ("wMid", wt.WORD),
            ("wPid", wt.WORD),
            ("vDriverVersion", wt.DWORD),
            ("szPname", wt.WCHAR * 32),
            ("dwFormats", wt.DWORD),
            ("wChannels", wt.WORD),
            ("wReserved1", wt.WORD),
        ]

    WAVECALLBACK = ctypes.WINFUNCTYPE(
        None, ctypes.c_void_p, wt.UINT, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t,
    )

    winmm.waveInGetNumDevs.argtypes = []
    winmm.waveInGetNumDevs.restype = wt.UINT
    winmm.waveInGetDevCapsW.argtypes = [
        ctypes.c_size_t, ctypes.POINTER(WAVEINCAPSW), wt.UINT,
    ]
    winmm.waveInGetDevCapsW.restype = wt.UINT

    winmm.waveInOpen.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), wt.UINT, ctypes.POINTER(WAVEFORMATEX),
        WAVECALLBACK, ctypes.c_size_t, wt.DWORD,
    ]
    winmm.waveInOpen.restype = wt.UINT
    winmm.waveInPrepareHeader.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wt.UINT,
    ]
    winmm.waveInAddBuffer.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wt.UINT,
    ]
    winmm.waveInStart.argtypes = [ctypes.c_void_p]
    winmm.waveInStop.argtypes = [ctypes.c_void_p]
    winmm.waveInReset.argtypes = [ctypes.c_void_p]
    winmm.waveInUnprepareHeader.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wt.UINT,
    ]
    winmm.waveInClose.argtypes = [ctypes.c_void_p]

    _WINMM.update({
        "winmm": winmm,
        "WAVEFORMATEX": WAVEFORMATEX,
        "WAVEHDR": WAVEHDR,
        "WAVEINCAPSW": WAVEINCAPSW,
        "WAVECALLBACK": WAVECALLBACK,
        "WIM_DATA": 0x03C0,
        "WHDR_DONE": 0x00000001,
        "WAVE_FORMAT_PCM": 1,
        "WAVE_MAPPER": 0xFFFFFFFF,
        "CALLBACK_FUNCTION": 0x00030000,
        "MMSYSERR_NOERROR": 0,
    })
    return _WINMM


def winmm_devices():
    """枚举 waveIn 输入设备，返回 [(序号, 名称, 通道数)]。"""
    try:
        api = _winmm_api()
    except Exception:
        return []
    winmm = api["winmm"]
    out = []
    for idx in range(int(winmm.waveInGetNumDevs())):
        caps = api["WAVEINCAPSW"]()
        ret = winmm.waveInGetDevCapsW(
            idx, ctypes.byref(caps), ctypes.sizeof(caps),
        )
        if ret != api["MMSYSERR_NOERROR"]:
            out.append((idx, f"<读取失败 {ret}>", 0))
            continue
        out.append((idx, str(caps.szPname), int(caps.wChannels)))
    return out


class WinMMSource:
    """Windows waveIn 采集：16 bit PCM，多缓冲区回调，无第三方依赖。"""

    name = "winmm"

    # 优先 16 kHz；驱动不支持时退到常见设备格式，整句推理时再重采样
    FORMATS = ((16000, 1), (48000, 1), (44100, 1), (32000, 1),
               (48000, 2), (44100, 2))

    def __init__(self, device=None, samplerate=None, block_sec=0.1,
                 label=None):
        api = _winmm_api()
        self.api = api
        winmm = api["winmm"]

        self.sr = 0
        self.channels = 1
        self.handle = None
        self.q = queue.Queue(maxsize=64)
        self.overflows = 0
        self.errors = 0
        self._closed = False
        self._bufs = []
        self._hdrs = []
        self._hdr_by_addr = {}

        want = int(samplerate) if samplerate else None
        formats = [(want, 1), (want, 2)] if want else self.FORMATS
        if device is None:
            dev_id = api["WAVE_MAPPER"]
        elif isinstance(device, int) or str(device).isdigit():
            dev_id = int(device)
        else:
            raise RuntimeError(
                f"winmm 后端只接受设备序号，收到「{device}」；"
                "请用 --list-devices 查序号，或改用 --source sounddevice"
            )

        last_err = 0
        for rate, ch in formats:
            wfx = api["WAVEFORMATEX"](
                wFormatTag=api["WAVE_FORMAT_PCM"],
                nChannels=ch,
                nSamplesPerSec=int(rate),
                nAvgBytesPerSec=int(rate) * ch * 2,
                nBlockAlign=ch * 2,
                wBitsPerSample=16,
                cbSize=0,
            )
            handle = ctypes.c_void_p()
            # 回调对象必须一直被引用，否则会被 GC 掉
            self._callback = api["WAVECALLBACK"](self._on_data)
            ret = winmm.waveInOpen(
                ctypes.byref(handle), dev_id, ctypes.byref(wfx),
                self._callback, 0, api["CALLBACK_FUNCTION"],
            )
            last_err = ret
            if ret != api["MMSYSERR_NOERROR"]:
                continue
            self.handle = handle
            self.sr = int(rate)
            self.channels = int(ch)
            break

        if self.handle is None:
            raise RuntimeError(
                f"waveInOpen 失败（错误码 {last_err}），"
                "设备不支持 16 bit PCM 采集"
            )

        self.block = max(1, int(round(self.sr * block_sec)))
        self.label = label or (
            f"waveIn #{dev_id}" if dev_id != api["WAVE_MAPPER"] else "系统默认输入 (waveIn)"
        )
        self._nbytes = self.block * self.channels * 2
        hdr_size = ctypes.sizeof(api["WAVEHDR"])

        for _ in range(6):
            buf = ctypes.create_string_buffer(self._nbytes)
            hdr = api["WAVEHDR"]()
            hdr.lpData = ctypes.cast(buf, ctypes.c_void_p)
            hdr.dwBufferLength = self._nbytes
            hdr.dwFlags = 0
            winmm.waveInPrepareHeader(self.handle, ctypes.byref(hdr), hdr_size)
            winmm.waveInAddBuffer(self.handle, ctypes.byref(hdr), hdr_size)
            self._bufs.append(buf)
            self._hdrs.append(hdr)
            self._hdr_by_addr[int(ctypes.addressof(hdr))] = (buf, hdr)

        winmm.waveInStart(self.handle)

    def _on_data(self, handle, msg, instance, param1, param2):
        api = self.api
        if msg != api["WIM_DATA"]:
            return
        item = self._hdr_by_addr.get(int(param1))
        if item is None:
            return
        _, hdr = item
        n = int(hdr.dwBytesRecorded)
        if n > 0:
            try:
                raw = ctypes.string_at(hdr.lpData, n)
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if self.channels > 1:
                    pcm = pcm.reshape(-1, self.channels).mean(axis=1)
                try:
                    self.q.put_nowait(pcm)
                except queue.Full:
                    try:
                        self.q.get_nowait()
                        self.q.put_nowait(pcm)
                    except (queue.Empty, queue.Full):
                        self.overflows += 1
            except Exception:
                self.errors += 1

        # 只能清 WHDR_DONE，不能把 dwFlags 整体置 0：
        # WHDR_PREPARED(0x2) 也在同一字段里，清零后 waveInAddBuffer 会返回
        # 34(WAVERR_UNPREPARED)，6 个缓冲区各填一次后整条流就断死。
        hdr.dwBytesRecorded = 0
        hdr.dwFlags = int(hdr.dwFlags) & ~api["WHDR_DONE"]
        ret = api["winmm"].waveInAddBuffer(
            self.handle, ctypes.byref(hdr), ctypes.sizeof(api["WAVEHDR"]),
        )
        if ret != api["MMSYSERR_NOERROR"]:
            self.errors += 1

    def read(self, timeout=0.5):
        return self.q.get(timeout=timeout)

    def close(self):
        if self._closed:
            return
        self._closed = True
        api = self.api
        winmm = api["winmm"]
        hdr_size = ctypes.sizeof(api["WAVEHDR"])
        try:
            winmm.waveInStop(self.handle)
            winmm.waveInReset(self.handle)
            time.sleep(0.05)
            for hdr in self._hdrs:
                winmm.waveInUnprepareHeader(
                    self.handle, ctypes.byref(hdr), hdr_size,
                )
        finally:
            winmm.waveInClose(self.handle)


# ==========================================================================
# 打开采集
# ==========================================================================
def open_source(args):
    order = {
        "auto": ("sounddevice", "winmm"),
        "sounddevice": ("sounddevice",),
        "winmm": ("winmm",),
    }[args.source]

    errors = []
    for name in order:
        try:
            if name == "sounddevice":
                return SoundDeviceSource(
                    args.mic_device, args.sr, args.block_ms / 1000.0,
                    channels=args.channels,
                )
            return WinMMSource(
                args.mic_device, args.sr, args.block_ms / 1000.0,
            )
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    detail = "\n  ".join(errors)
    raise SystemExit(
        "没有可用的麦克风采集后端：\n  " + detail + "\n"
        "处理建议：\n"
        "  1) pip install sounddevice ，再运行本脚本；\n"
        "  2) 或加 --source winmm 使用 Windows 自带 waveIn；\n"
        "  3) 用 --list-devices 确认设备序号/名称。"
    )


def list_devices():
    rc = 0
    try:
        import sounddevice as sd
        print("sounddevice 输入设备：")
        default_in = sd.query_devices(kind="input")
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev["max_input_channels"]) < 1:
                continue
            mark = " (默认)" if dev["name"] == default_in["name"] else ""
            print(
                f"  [{idx}] {dev['name']}{mark} | "
                f"{int(dev['max_input_channels'])} ch | "
                f"{int(round(dev['default_samplerate']))} Hz"
            )
    except Exception as exc:
        print(f"sounddevice 不可用：{exc}")
        rc = 1

    devices = winmm_devices()
    print("\nwinmm（Windows 自带）输入设备，--source winmm 用这个序号：")
    if not devices:
        print("  （没有可用输入设备）")
    for idx, name, ch in devices:
        print(f"  [{idx}] {name} | {ch} ch")
    return rc


def record_levels(source, seconds):
    """试录一段，返回 (RMS dBFS, 峰值 dBFS, 是否全零)。"""
    chunks = []
    peak = 0.0
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            block = source.read(timeout=0.3)
        except queue.Empty:
            continue
        if block.size == 0:
            continue
        chunks.append(block)
        peak = max(peak, float(np.max(np.abs(block))))
        db = db_fs(block)
        bar = int(max(0.0, min(1.0, (db + 90.0) / 90.0)) * 20)
        sys.stderr.write(f"\r  电平 {db:7.1f} dBFS [{'#' * bar}{'.' * (20 - bar)}] ")
        sys.stderr.flush()
    sys.stderr.write("\r" + " " * 52 + "\r")
    sys.stderr.flush()

    total = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    rms_db = db_fs(total) if total.size else -120.0
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    return rms_db, peak_db, peak <= 0.0


def measure_gain(source, seconds=0.6, target_db=-55.0, max_gain_db=30.0):
    """启动时量底噪，把输入抬到 target_db 附近。

    为什么要抬：fbank 对 log 有 1e-10 的下限，极小信号会让频谱压成平底，
    CMVN 也救不回来（-55 dBFS 输入置信度会从 0.89 掉到 0.36）。
    """
    dbs = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            block = source.read(timeout=0.2)
        except queue.Empty:
            continue
        if block.size:
            dbs.append(db_fs(block))
    if not dbs:
        return 1.0, -120.0
    level = float(np.percentile(dbs, 20))
    gain_db = min(max_gain_db, max(0.0, target_db - level))
    return 10.0 ** (gain_db / 20.0), level


def probe_one(args):
    source = open_source(args)
    print(f"试录 {args.probe:.1f} s：{source.name} / {source.label} / {source.sr} Hz")
    try:
        rms, peak, zero = record_levels(source, args.probe)
    finally:
        source.close()
    print(
        f"结果: RMS {rms:.1f} dBFS | 峰值 {peak:.1f} dBFS | "
        f"{'全零，设备没在采集' if zero else '有信号'}"
    )
    if zero:
        print(
            "排查: 1) --list-devices 换序号；2) 系统声音设置里确认麦克风未静音；"
            "3) 隐私设置允许桌面应用访问麦克风"
        )
        return 2
    return 0


def probe_all(args):
    """逐个枚举 winmm 设备试录：真麦克风即使不说话也有底噪，虚拟端点通常是全零。"""
    devices = winmm_devices()
    if not devices:
        print("winmm 没有输入设备")
        return 1
    seconds = args.probe if args.probe > 0 else 1.5
    for idx, name, ch in devices:
        print(f"[{idx}] {name} ({ch} ch)")
        try:
            source = WinMMSource(idx, args.sr, 0.1)
        except Exception as exc:
            print(f"    打不开：{exc}")
            continue
        try:
            rms, peak, zero = record_levels(source, seconds)
        finally:
            source.close()
        print(
            f"    RMS {rms:6.1f} dBFS | 峰值 {peak:6.1f} dBFS | "
            f"{'全零' if zero else '有信号'}"
        )
    return 0


# ==========================================================================
# 推理
# ==========================================================================
def infer_utterance(backend, samples, sr, thresholds, topk):
    """一段原采样率音频 -> 与技能6 完全一致的结果结构。"""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size * 1000.0 / float(sr) < 50.0:
        raise ValueError(f"音频过短: {x.size} 采样 @ {sr} Hz")

    resampled = int(sr) != int(config.SAMPLE_RATE)
    if resampled:
        # 与训练/技能6 用同一条抗混叠重采样路径，避免 48k->16k 折叠辅音
        x = audio_io.resample_antialias(x, sr, config.SAMPLE_RATE)
    x = np.clip(x, -1.0, 1.0).astype(np.float32)

    feat = features.extract_input(x)
    x_in = feat[None, None, :, :]

    probs = s6_infer._first_probs(backend.predict_proba(x_in))
    truncated = s6_infer.num_frames(x.size) > int(config.FEATURE["max_frames"])

    return s6_infer.make_result(
        "<mic>",
        probs,
        thresholds,
        topk=topk,
        duration_sec=round(x.size / float(config.SAMPLE_RATE), 3),
        source_sample_rate=int(sr),
        resampled=resampled,
        truncated=truncated,
        backend=backend.name,
        head_probs=[[float(v) for v in p] for p in probs],
    )


# ==========================================================================
# 输出
# ==========================================================================
def format_result(res, index, latency_ms, *, show_topk=False):
    slots = (
        f"房间 {res['room']['text']} | 操作 {res['action']['text']} | "
        f"参数 {res['param']['text']}"
    )
    head = f"[{clock()}] #{index:<2d} {res['duration_sec']:.2f}s"

    if res["valid"]:
        line = (
            f"{head} {slots} -> {STATUS_OK} \"{res['intent']}\" | "
            f"conf {res['confidence']:.3f} | {latency_ms:.0f} ms"
        )
        if res.get("binding_fixed"):
            line += " | 参数已纠正"
    else:
        reason = s6_infer.REASON_TEXT.get(res["reason"], res["reason"])
        line = (
            f"{head} {slots} -> {STATUS_REJ} {reason} | "
            f"conf {res['confidence']:.3f} | {latency_ms:.0f} ms"
        )
        show_topk = True

    if show_topk:
        topk = res.get("topk") or {}
        parts = []
        for key, label in (("room", "房间"), ("action", "动作"), ("param", "参数")):
            entries = topk.get(key, [])
            if len(entries) >= 2:
                parts.append(
                    f"{label} " + " ".join(
                        f"{e['text']}{e['conf']:.2f}" for e in entries[:3]
                    )
                )
        if parts:
            line += "\n" + " " * 18 + "  ".join(parts)
    return line


def normalize_utterance(x, target_peak=0.5, min_rms_db=-60.0):
    """把整句按峰值归一到 target_peak（默认 -6 dBFS），纯缩放、不削波。

    为什么不在采集侧放大：块级固定增益不知道后面会说到多响，一旦麦克风峰值
    已经有 -25 dBFS，30 dB 增益必然撞满刻度（实测 11% 样本被削平），
    频谱谐波被打成方波，模型就认不出。切出整句后才知道峰值，这时归一安全；
    模型本身用整句 CMVN，绝对电平不影响特征。
    """
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    peak = float(np.abs(x).max())
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-12)
    if peak < 1e-6 or rms_db < min_rms_db:
        return x          # 近静音段不放大，免得把噪声抬成信号
    return (x * (target_peak / peak)).astype(np.float32)


def prompt_next(script, idx):
    """脚本模式：提示下一句该说什么，保证录音与文本一一对应。"""
    if not script:
        return
    if idx < len(script):
        print(f"▶ 第 {idx + 1}/{len(script)} 句，请说：「{script[idx]}」",
              flush=True)
    else:
        print(f"[脚本] {len(script)} 句已全部录完。", flush=True)


def load_script(path):
    """读脚本：每行可写成 `句子` 或 `句子<TAB>房间<TAB>操作<TAB>参数`，只取第一列提示。"""
    with open(path, encoding="utf-8") as f:
        lines = [
            ln.rstrip("\n") for ln in f
            if ln.strip() and not ln.strip().startswith("#")
        ]
    return [ln.split("\t")[0].strip() for ln in lines]


def dump_utterance(dirpath, samples, sr, res, index, label=None):
    """把切出的句子存成 16 kHz wav + json（含完整三头概率），用于核对与标定。"""
    os.makedirs(dirpath, exist_ok=True)
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if int(sr) != int(config.SAMPLE_RATE):
        x = audio_io.resample_antialias(x, sr, config.SAMPLE_RATE)
    stem = f"utt_{index:04d}_{time.strftime('%H%M%S')}"
    audio_io.write_wav(
        os.path.join(dirpath, stem + ".wav"), x, config.SAMPLE_RATE,
    )
    payload = {
        k: res.get(k) for k in (
            "valid", "reason", "intent", "confidence", "duration_sec",
        )
    }
    for head in ("room", "action", "param"):
        slot = res.get(head) or {}
        payload[head] = slot.get("text")
        payload[head + "_conf"] = slot.get("conf")
    payload["topk"] = res.get("topk")
    payload["probs"] = res.get("head_probs")
    payload["label"] = label
    with open(os.path.join(dirpath, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return stem


def jsonl_record(res, index, latency_ms, mode, extra=None):
    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "index": index,
        "mode": mode,
        "latency_ms": round(latency_ms, 2),
    }
    rec.update(res)
    if extra:
        rec.update(extra)
    return rec


# ==========================================================================
# 主流程
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="技能7：麦克风实时命令识别（不需要 wav 文件）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python pipeline/s7_mic_infer.py\n"
            "  python pipeline/s7_mic_infer.py --list-devices\n"
            "  python pipeline/s7_mic_infer.py --device 1 --single\n"
            "  python pipeline/s7_mic_infer.py --mode window --window-hop 0.6\n"
            "  python pipeline/s7_mic_infer.py --jsonl pipeline/build/mic_results.jsonl\n"
        ),
    )

    # ---- 采集 ---------------------------------------------------------
    p.add_argument("--list-devices", action="store_true",
                   help="列出输入设备后退出")
    p.add_argument("--source", default="auto",
                   choices=["auto", "sounddevice", "winmm"],
                   help="采集后端（auto: sounddevice -> winmm）")
    p.add_argument("--mic-device", "--device", dest="mic_device", default=None,
                   help="麦克风序号或名字片段；留空用系统默认输入")
    p.add_argument("--sr", type=int, default=0,
                   help="采集采样率；0=设备默认（推理前统一重采样到 16 kHz）")
    p.add_argument("--block-ms", type=float, default=100.0,
                   help="采集块长度（毫秒），默认 100")
    p.add_argument("--probe", type=float, default=0.0,
                   help="只试录 N 秒并打印电平后退出（不加载模型）")
    p.add_argument("--probe-all", action="store_true",
                   help="逐个 winmm 设备试录，定位真正有信号的那个")
    p.add_argument("--gain", type=float, default=1.0,
                   help="采集侧固定增益（默认 1，不建议放大：会削波；"
                        "电平偏低时靠逐句归一化解决）")
    p.add_argument("--no-normalize", dest="normalize", action="store_false",
                   default=True,
                   help="关闭逐句峰值归一化（默认归一到 -6 dBFS）")
    p.add_argument("--normalize-peak", type=float, default=0.5,
                   help="归一化目标峰值，0.5 = -6 dBFS（默认）")
    p.add_argument("--no-auto-gain", dest="auto_gain", action="store_false",
                   default=True,
                   help="兼容旧参数：现在启动只测底噪，不再自动放大")
    p.add_argument("--channels", type=int, default=1,
                   help="输入通道数；阵列麦可用 2 取平均提高信噪比（默认 1）")
    p.add_argument("--dump-dir", default="",
                   help="把每句切出的音频存成 16 kHz wav + json，便于核对/做域适配")
    p.add_argument("--script", default="",
                   help="按文本脚本逐句录音（每行一句），自动打标签并落盘，"
                        "用于真实域标定")
    p.add_argument("--no-infer", action="store_true",
                   help="只录音落盘、不加载模型也不推理（需配合 --script 使用）")
    p.add_argument("--manual-stop", action="store_true",
                   help="手动结束录音：按回车开始，说完按 0 结束（0 不用回车）")
    p.add_argument("--repeat", type=int, default=1,
                   help="每句脚本重复录几遍（做真实域统计时建议 3，别名会写成 utt_序号）")

    # ---- 模型（与技能6 同名同义）----------------------------------------
    p.add_argument("--model-dir", default=config.S3_OUT,
                   help="训练产物目录（默认 pipeline/build/s3_train）")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "ncnn", "torch", "surrogate"])
    p.add_argument("--param", default="", help="ncnn .param 路径")
    p.add_argument("--bin", default="", help="ncnn .bin 路径")
    p.add_argument("--torch-model", default="", help="TorchScript .pt 路径")
    p.add_argument("--input-blob", default="in0")
    p.add_argument("--output-blobs", default="",
                   help="ncnn 三个输出 blob 名，逗号分隔；留空从 param 自动识别")
    p.add_argument("--torch-device", dest="device", default="cpu",
                   help="torch 后端计算设备（默认 cpu）")
    p.add_argument("--allow-surrogate", action="store_true",
                   help="允许退化为 surrogate（仅链路自检，结果无意义）")
    p.add_argument("--ignore-meta", action="store_true",
                   help="忽略 model_meta.json 特征参数校验")
    p.add_argument("--cmvn", choices=("global", "frame", "band"), default="",
                   help="覆盖 config.FEATURE['cmvn']，必须与训练时一致")
    p.add_argument("--thr-room", type=float, default=config.THRESHOLDS["room"])
    p.add_argument("--thr-action", type=float, default=config.THRESHOLDS["action"])
    p.add_argument("--thr-param", type=float, default=config.THRESHOLDS["param"])
    p.add_argument("--topk", type=int, default=3,
                   help="每个头输出的候选数（0/1 关闭）")

    # ---- 切句 ---------------------------------------------------------
    p.add_argument("--mode", default="vad", choices=["vad", "window"],
                   help="vad=整句端点检测（推荐）；window=滚动窗口连续推理")
    p.add_argument("--vad-db", type=float, default=None,
                   help="固定语音阈值 dBFS；不给则按噪声底自适应")
    p.add_argument("--vad-margin", type=float, default=10.0,
                   help="自适应阈值比噪声底高多少 dB")
    p.add_argument("--vad-floor", type=float, default=-80.0,
                   help="自适应阈值下限 dBFS（设备增益很低时别再抬到 -55）")
    p.add_argument("--min-speech-ms", type=float, default=250.0,
                   help="最短语音时长，短于此丢弃（防误触发）")
    p.add_argument("--end-silence-ms", type=float, default=450.0,
                   help="尾部静音多久判定一句话结束（决定延迟）")
    p.add_argument("--pre-roll-ms", type=float, default=200.0,
                   help="起句前预录长度，防止吞字头")
    p.add_argument("--max-utterance-ms", type=float, default=0.0,
                   help=f"单段最长；0=按模型 {config.FEATURE['max_frames']} 帧"
                        f"（{config.FEATURE['max_frames'] / 100:.2f} s）")
    p.add_argument("--calibrate-ms", type=float, default=500.0,
                   help="启动时噪声底校准时长")
    p.add_argument("--no-dc", action="store_true",
                   help="不做去直流（默认会减掉整句均值）")

    p.add_argument("--window-hop", type=float, default=0.6,
                   help="window 模式推理间隔（秒）")

    # ---- 运行控制 -----------------------------------------------------
    p.add_argument("--single", action="store_true", help="出一句结果就退出")
    p.add_argument("--max-utterances", type=int, default=0,
                   help="累计 N 句结果后退出（0=一直跑）")
    p.add_argument("--duration-sec", type=float, default=0.0,
                   help="运行 N 秒后自动退出（0=不限）")
    p.add_argument("--jsonl", default="",
                   help="把每条结果追加写入 JSONL 日志")
    p.add_argument("--show-topk", action="store_true",
                   help="被拒绝的结果之外也打印候选")
    p.add_argument("--level", action="store_true",
                   help="实时显示输入电平（确认麦克风在工作）")
    p.add_argument("--quiet", action="store_true",
                   help="不打印启动横幅与统计")
    return p


def main(argv=None):
    try:
        common.setup_console()
    except Exception:
        pass

    args = build_parser().parse_args(argv)
    if getattr(args, "cmvn", ""):
        config.FEATURE["cmvn"] = args.cmvn

    if args.list_devices:
        return list_devices()

    if args.probe_all:
        return probe_all(args)

    if args.probe > 0:
        return probe_one(args)

    if args.single:
        args.max_utterances = 1

    if args.no_infer and not args.script:
        raise SystemExit(
            "--no-infer 只支持脚本模式：请同时用 --script 指定录制内容"
        )

    args.output_blobs = [
        b.strip() for b in args.output_blobs.split(",") if b.strip()
    ]

    thresholds = {
        "room": args.thr_room,
        "action": args.thr_action,
        "param": args.thr_param,
    }

    if args.no_infer:
        backend, desc = None, "仅录音（不加载模型）"
        warm_ms = 0.0
    else:
        backend, desc = s6_infer.load_backend(args)
        if backend.name != "surrogate":
            s6_infer.check_model_meta(args)
        # 预热：第一次 torch 调用含算子初始化，不计入延迟统计
        warm_ms = warmup(backend)

    max_sec = (
        float(config.FEATURE["max_frames"]) * float(config.FEATURE["hop_length"])
        / float(config.FEATURE["sample_rate"])
    )
    max_ms = args.max_utterance_ms or max_sec * 1000.0

    source = open_source(args)
    if source.sr != int(config.SAMPLE_RATE):
        rate_note = f"{source.sr} Hz -> 重采样 {config.SAMPLE_RATE} Hz"
    else:
        rate_note = f"{source.sr} Hz"

    # 启动只量底噪用于报告：采集侧不再放大（固定块级增益会削波），
    # 改在切出整句后按峰值归一到 -6 dBFS。
    auto_level = None
    if args.gain == 1.0:
        _, auto_level = measure_gain(source)

    gain_note = f"增益 x{args.gain:g}"
    if auto_level is not None:
        gain_note += f"（底噪 {auto_level:.1f} dBFS）"
    gain_note += (
        " | 逐句归一化 -6 dBFS" if args.normalize else " | 不归一化"
    )

    if not args.quiet:
        print("=" * 78)
        print(f"技能7 麦克风{'仅录音' if args.no_infer else '实时推理'}"
              f" | 后端 {'—' if args.no_infer else backend.name}")
        print(f"        {desc}")
        print(
            f"设备 {source.name}: {source.label} | {rate_note} | "
            f"块长 {args.block_ms:.0f} ms | 预热 {warm_ms:.1f} ms | "
            f"{gain_note}"
        )
        if not args.no_infer:
            print(
                f"阈值 {thresholds['room']:.2f}/"
                f"{thresholds['action']:.2f}/{thresholds['param']:.2f}"
            )
        if backend is not None and backend.name == "surrogate":
            print("[警告] surrogate 替代模型：结果没有识别意义，仅用于链路自检")
        if args.no_infer:
            print("模式 仅录音：按脚本逐句切句落盘，不推理")
            print("每句按回车开始，说完停顿自动结束。Ctrl+C 中断。")
        elif args.mode == "vad":
            print(
                f"模式 VAD 切句 | 最长 {max_ms/1000.0:.2f} s | "
                f"停顿 {args.end_silence_ms:.0f} ms 判停 | "
                f"噪声校准 {args.calibrate_ms:.0f} ms"
            )
        else:
            print(
                f"模式 滚动窗口 | 窗口 {max_sec:.2f} s | "
                f"每 {args.window_hop:.2f} s 推理一次"
            )
        if not args.no_infer:
            print("输出: 房间 / 操作 / 参数 + 指令 + 置信度（--jsonl 里带 id / code / 各头概率）")
            print("对着麦克风说指令，Ctrl+C 结束。")
        print("=" * 78, flush=True)

    if args.mode == "vad":
        detector = Endpointer(
            source.sr,
            vad_db=args.vad_db,
            margin_db=args.vad_margin,
            floor_db=args.vad_floor,
            min_speech_ms=args.min_speech_ms,
            end_silence_ms=args.end_silence_ms,
            pre_roll_ms=args.pre_roll_ms,
            max_utterance_ms=max_ms,
            calibrate_ms=args.calibrate_ms,
            remove_dc=not args.no_dc,
        )
    else:
        detector = RollingWindow(
            source.sr,
            window_sec=max_sec,
            hop_sec=args.window_hop,
            vad_db=args.vad_db,
            margin_db=args.vad_margin,
            floor_db=args.vad_floor,
            calibrate_sec=args.calibrate_ms / 1000.0,
        )

    script = load_script(args.script) if args.script else []

    if script:
        if not args.dump_dir:
            args.dump_dir = os.path.join(
                os.path.dirname(os.path.abspath(args.script)), "mic_dump",
            )
        from _s7_script_session import run_script_session
        try:
            return run_script_session(
                args, backend, desc, source, thresholds, script, max_ms,
            )
        finally:
            try:
                source.close()
            except Exception:
                pass

    log = open(args.jsonl, "a", encoding="utf-8", newline="\n") if args.jsonl else None
    count = ok = rejected = failed = 0
    latencies = []
    confs = []
    clipped_blocks = 0
    started = time.monotonic()

    try:
        while True:
            if args.duration_sec and time.monotonic() - started >= args.duration_sec:
                break
            try:
                block = source.read(timeout=0.5)
            except queue.Empty:
                continue

            if args.gain != 1.0:
                if np.max(np.abs(block)) >= 1.0 / args.gain:
                    clipped_blocks += 1     # 记一笔，结束时提示别再用大增益
                block = np.clip(block * args.gain, -1.0, 1.0).astype(np.float32)

            if args.level:
                db = db_fs(block)
                bar = int(max(0.0, min(1.0, (db + 60.0) / 60.0)) * 24)
                sys.stderr.write(
                    f"\r  电平 {db:6.1f} dBFS [{'#' * bar}{'.' * (24 - bar)}] "
                )
                sys.stderr.flush()

            for audio in detector.feed(block):
                count += 1
                if args.normalize:
                    audio = normalize_utterance(audio, args.normalize_peak)
                t0 = time.perf_counter()
                try:
                    res = infer_utterance(
                        backend, audio, source.sr, thresholds, args.topk,
                    )
                except Exception as exc:
                    failed += 1
                    print(f"[{clock()}] #{count:<2d} 推理失败: {exc}", flush=True)
                    continue
                latency = (time.perf_counter() - t0) * 1000.0
                latencies.append(latency)
                confs.append(float(res.get("confidence") or 0.0))

                res["audio"] = f"mic:{count}"
                label = script[count - 1] if count <= len(script) else None
                if args.dump_dir:
                    try:
                        dump_utterance(
                            args.dump_dir, audio, source.sr, res, count, label,
                        )
                    except Exception as exc:
                        sys.stderr.write(f"\n[警告] 落盘失败: {exc}\n")
                line = format_result(
                    res, count, latency, show_topk=args.show_topk,
                )
                if args.level:
                    sys.stderr.write("\r" + " " * 46 + "\r")
                print(line, flush=True)
                if label:
                    res["label"] = label

                if res["valid"]:
                    ok += 1
                else:
                    rejected += 1

                if log:
                    log.write(json.dumps(
                        jsonl_record(
                            res, count, latency, args.mode,
                            {"sr": source.sr, "backend_desc": desc},
                        ),
                        ensure_ascii=False,
                    ) + "\n")
                    log.flush()

                if args.max_utterances and count >= args.max_utterances:
                    return finish(count, ok, rejected, failed, latencies,
                                  detector, args, log, confs, clipped_blocks)
    except KeyboardInterrupt:
        if not args.quiet:
            print("\n[中断] 用户停止", flush=True)
    finally:
        try:
            source.close()
        except Exception:
            pass

    return finish(count, ok, rejected, failed, latencies, detector, args, log,
                  confs, clipped_blocks)


def warmup(backend, times=3):
    """跑几次空输入预热，返回单次耗时（毫秒）。"""
    x = np.zeros(
        (1, 1, int(config.FEATURE["max_frames"]), int(config.FEATURE["n_mels"])),
        dtype=np.float32,
    )
    t0 = time.perf_counter()
    for _ in range(times):
        backend.predict_proba(x)
    return (time.perf_counter() - t0) / float(times) * 1000.0


def finish(count, ok, rejected, failed, latencies, detector, args, log,
           confs=(), clipped=0):
    if log:
        log.close()
    if not args.quiet:
        stats = detector.flush_stats() if hasattr(detector, "flush_stats") else {}
        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        print("-" * 78)
        print(
            f"本次: 结果 {count} 句 | 可执行 {ok} | 拒绝 {rejected} | "
            f"失败 {failed} | 平均推理 {mean_lat:.1f} ms"
        )
        if stats:
            print(
                f"VAD: 噪声底 {stats['noise_db']} dBFS | "
                f"阈值 {stats['threshold_db']} dBFS | "
                f"过短丢弃 {stats['dropped_short']} | "
                f"超长强制切 {stats['forced_long']}"
            )
            if stats.get("noise_db") is not None and stats["noise_db"] < -90:
                print(
                    "[提示] 输入几乎是数字静音（< -90 dBFS）：先确认麦克风没被静音、"
                    "Windows 输入音量不是 0；不用再加 --gain，逐句归一化会救电平。"
                )
        if clipped:
            print(f"[警告] 采集侧增益造成 {clipped} 个块削波，建议 --gain 1")
        if confs:
            mean_conf = sum(confs) / len(confs)
            print(f"置信度: 平均 {mean_conf:.3f} | 最高 {max(confs):.3f} "
                  f"| 最低 {min(confs):.3f}")
            if count >= 3 and mean_conf < 0.6:
                print(
                    "[提示] 真实输入置信度整体偏低（模型只用合成语音训练），"
                    "不是采样问题；可加 --dump-dir build/mic_dump 收集真实录音，"
                    "再做阈值重标定或微调。"
                )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

