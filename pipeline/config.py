# -*- coding: utf-8 -*-
"""端到端语音多分类流水线 —— 全局配置。

设计原则
--------
1. 所有路径都锚定到本文件所在目录（pipeline/），从任意工作目录启动结果一致。
2. 特征参数、类别数、阈值是 Python 训练与 ESP32 C 代码的「唯一事实来源」；
   C 侧的表（窗函数 / Mel 三角形）由 ``features.export_c_tables()`` 导出，
   不允许手抄，避免两边参数漂移。
3. 本包不 import 仓库里已有的 ``text_gen`` / ``tts_gen``，两个阶段只通过
   产物文件（csv / wav / npy）交互，便于单独复用。
"""

import os

# ==========================================================================
# 路径
# ==========================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # .../wizlight_one_data/pipeline
PROJECT_ROOT = os.path.dirname(BASE_DIR)                        # .../wizlight_one_data
BUILD_DIR = os.path.join(BASE_DIR, "build")                     # 所有流水线产物

S1_OUT = os.path.join(BUILD_DIR, "s1_tts")                      # 技能1：wav + labels.csv
S2_OUT = os.path.join(BUILD_DIR, "s2_dataset")                  # 技能2：npy + meta
S3_OUT = os.path.join(BUILD_DIR, "s3_train")                    # 技能3：pth / pt / 日志
S4_OUT = os.path.join(BUILD_DIR, "s4_pc")                       # 技能4：PC 验证报告
S5_OUT = os.path.join(BUILD_DIR, "s5_deploy")                   # 技能5：量化 + ESP32 代码
VERIFY_OUT = os.path.join(BUILD_DIR, "_verify")                 # verify_all 冒烟目录

ESP32_SRC_DIR = os.path.join(BASE_DIR, "esp32")                 # C 接口模板（静态文件）

# ==========================================================================
# 音频格式（与端侧严格对齐）
# ==========================================================================
SAMPLE_RATE = 16000
SAMPLE_WIDTH_BYTES = 2        # 16 bit PCM
CHANNELS = 1                  # 单声道

# ==========================================================================
# Fbank 特征参数（与 ESP32 C 实现严格对齐）
# --------------------------------------------------------------------------
# 帧长 400 点 = 25 ms @16 kHz，帧移 160 点 = 10 ms，FFT 512 点，40 维 Mel。
# 归一化：整句 CMVN（对有效帧的 40 维联合求均值/标准差）。
#
# max_frames 现在只是「窗口上限」，不是每帧都要凑满的定长输入：
#   * 推理：只把有效帧送进模型（C 侧按实际 frames 传 ncnn::Mat），短句不补帧；
#   * 训练：同一 batch 内按最长样本补齐，且补的是「归一化后的静音值」，
#           不是 0（0 在 CMVN 域等于均值帧，语义是错的）。
# 330 帧 = 3.3 s，对应 TTS 长句的尾部覆盖率；超过就截断（见 audit_duration）。
# 这些数字会写进 meta.json 和 fbank_tables.h，任何一侧修改都必须同步。
# ==========================================================================
FEATURE = {
    "sample_rate": SAMPLE_RATE,
    "win_length": 400,
    "hop_length": 160,
    "n_fft": 512,
    "n_mels": 40,
    "fmin": 20.0,
    "fmax": 7600.0,
    "preemphasis": 0.97,
    "window": "hamming",
    "log_eps": 1e-10,
    "cmvn_eps": 1e-5,
    "max_frames": 330,          # 窗口上限 3.3 s；不再要求凑满
    "pad_mode": "post_silence", # 归一化后的静音值 (log_eps - mean)/(std+eps)
    # 长度语义：bucketed = 每条按 32 帧粒度向上取整到「桶」，训练/推理/端侧共用同一个 T。
    # 这一步是为了消掉 train/serve skew：池化（mean+energy）对 T 敏感，
    # 训练补到 batch 最长、推理不补，会让同一句话的池化特征换分布（实测掉 9 个点）。
    "length_mode": "bucketed",
    "length_bucket": 32,        # 桶粒度（帧）= 0.32 s；1 表示不取整（等价纯变长）
    "norm": "utterance_cmvn",
    "power_scale": "1/n_fft",   # |X|^2 / n_fft
}

# ==========================================================================
# TTS 配置（技能1）
# --------------------------------------------------------------------------
# synthetic：离线伪语音，仅用于验证代码链路（无网络/无 TTS 时的兜底）；
# edge     ：edge-tts 真实中文语音，需要 edge-tts + ffmpeg 做 mp3→wav；
# auto     ：edge 可用就用 edge，否则 synthetic。
# ==========================================================================
TTS_BACKEND = "auto"
TTS_VOICES = [
    {"id": "v_f1", "gender": "female", "edge": "zh-CN-XiaoxiaoNeural", "pitch": 1.00},
    {"id": "v_f2", "gender": "female", "edge": "zh-CN-XiaoyiNeural",   "pitch": 1.12},
    {"id": "v_m1", "gender": "male",   "edge": "zh-CN-YunxiNeural",    "pitch": 0.86},
    {"id": "v_m2", "gender": "male",   "edge": "zh-CN-YunjianNeural",  "pitch": 0.78},
    {"id": "v_f3", "gender": "female", "edge": "zh-CN-XiaomoNeural",   "pitch": 1.06},
]
# 基础语速扰动（只做轻微扰动，强扰动留给技能2的数据增强）
TTS_RATES = [1.0, 0.9, 1.1]
VOICE_FILLERS = True          # 是否随机加「呃 / 那个 / 吧 / 哦」口头词
FILLER_RATE = 0.15

# ==========================================================================
# 数据集划分（技能2）
# ==========================================================================
SPLIT = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
    "seed": 42,
    "calib": 300,             # 量化校准集条数，建议 200~500
    "neg_ratio": 0.12,        # 负样本占全量比例，建议 10%~15%
    "aug_per_sample": 2,      # 每条训练样本额外增强几条
}

# ==========================================================================
# 模型（技能3）
# ==========================================================================
MODEL = {
    # v2 = stem 提前下采样 + 通道瘦身 + mean+std 池化 + 变长输入
    # v1 = stem stride 1 + 全局平均池化（旧 checkpoint 不能混用，见 _check_arch）
    "arch": "ds_cnn_v2",
    "backbone": "ds_cnn",     # ds_cnn | tcn（tcn 预留）
    "channels": (24, 48, 64, 96),
    # stem 用 (2,2)：时间/频率同时下移一半，330 帧峰值激活从 422k 降到 79k
    "stem_stride": (2, 2),
    # 三个深度可分离块的 stride，时间×2/频率×2，最后一块频率只×1 保留 5 个 Mel bin
    "block_strides": ((2, 2), (2, 2), (2, 1)),
    "embed_dim": 128,
    "dropout": 0.1,
    # mean_energy = 全局均值 + 全局二阶矩（std² 的线性化写法，int8 全支持，默认）
    # mean_std    = 均值 + 标准差（有 sqrt/clamp，int8 会退回 fp32 子图，仅对拍用）
    # mean        = 只拼全局均值（v1 行为，丢能量离散度）
    "pool": "mean_energy",
    "loss_weights": (1.0, 1.0, 1.0),   # room / action / param
    "label_smoothing": 0.05,
}

TRAIN = {
    "epochs": 60,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "early_stop_patience": 10,
    "num_workers": 0,
    "seed": 42,
}

# ==========================================================================
# 推理阈值（技能3/4/5 共用，同时写进 ESP32 头文件）
# ==========================================================================
THRESHOLDS = {
    "room": 0.55,
    "action": 0.55,
    "param": 0.55,
}

# ==========================================================================
# 解码策略（技能4/6/7 与 ESP32 后处理共用）
# --------------------------------------------------------------------------
# structured=True：动作确定后，参数只在 VALID_BIND[action]（再加 INVALID）里挑，
# 置信度仍取原始 softmax 概率（不动阈值刻度）。等于把「光影灯不支持某参数」
# 这类先验直接写进解码器，不花任何算力，也不影响三头联合准确率，
# 只提升端到端可执行率。
# ==========================================================================
DECODE = {
    "structured": True,
    "warn_on_binding_fix": True,   # 结构化关闭时仍回退到旧绑定修正，并计数
}

# ==========================================================================
# ESP32-S3 资源约束（技能5 预算评估用，按实际模组改）
# ==========================================================================
ESP32 = {
    "target": "esp32s3",
    "flash_bytes": 8 * 1024 * 1024,
    "psram_bytes": 8 * 1024 * 1024,
    "sram_bytes": 512 * 1024,
    "task_stack_bytes": 16 * 1024,     # 建议主任务栈 ≥16 KB
    "int8_weights_budget": 512 * 1024,  # 模型权重上限（Flash）
    "psram_arena_budget": 2 * 1024 * 1024,
}

# ==========================================================================
# 训练/部署共用的输入形状
# --------------------------------------------------------------------------
# 训练集固定按 [N, 1, max_frames, n_mels] 落盘（方便 verify_all 做形状校验），
# 但每条的「有效帧数」单独存在 {split}_len.npy；模型本身对 T 无要求。
# ==========================================================================
def input_shape():
    """返回单样本模型输入形状 (C, T, F)，T 为窗口上限。"""
    return (1, FEATURE["max_frames"], FEATURE["n_mels"])


def pool_feature_dim():
    """池化层输出维度：非 mean 模式要拼两段（均值 + 能量/标准差）。"""
    c4 = MODEL["channels"][-1]
    return c4 * (1 if MODEL.get("pool") == "mean" else 2)


def ensure_build_dirs():
    for path in (BUILD_DIR, S1_OUT, S2_OUT, S3_OUT, S4_OUT, S5_OUT):
        os.makedirs(path, exist_ok=True)
