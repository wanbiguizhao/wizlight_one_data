# -*- coding: utf-8 -*-
"""技能3 的模型结构：共享 DS-CNN 骨干 + 房间/动作/参数三个分类头。

* 只使用 Conv2d / BatchNorm2d / ReLU / Linear / AdaptiveAvgPool2d / Concat，
  这些算子 pnnx + ncnn 都有成熟实现（含 int8），避免自定义算子导致转换失败；
* 对输入时间长度 T 没有任何硬要求：stem stride=(2,2) 提前下采样，
  池化用全局自适应池化，T 取 100 还是 390 都能跑，ncnn 侧直接按有效帧构造 Mat；
* 无 torch 环境也能 import 本模块（用于 --check 与资源估算）；
* NumpySurrogate 是「链路自检用」的替代模型，不是训练产物，
  精度没有任何参考价值，仅用于在无 torch/ncnn 的机器上跑通技能4/5。
"""

import math

import numpy as np

import config
import slots

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:       # pragma: no cover - 取决于运行环境
    torch = None
    nn = None
    F = None
    TORCH_AVAILABLE = False


# ==========================================================================
# 参数量估算（不依赖 torch，部署预算时也能用）
# ==========================================================================
def pool_dim(cfg=None):
    cfg = cfg or config.MODEL
    c4 = cfg["channels"][-1]
    mode = cfg.get("pool", "mean_energy")
    if mode == "mean":
        return c4
    if mode == "mean_energy_max":
        return c4 * 3
    return c4 * 2


def model_in_channels(cfg=None):
    """模型首层输入通道：静态 1 + 差分阶数（0/1/2）。"""
    delta_order = int(config.TRAIN.get("delta_order", 0) or 0)
    return 1 + max(0, delta_order)


def estimate_parameters(num_classes=None, cfg=None):
    cfg = cfg or config.MODEL
    num_classes = num_classes or slots.NUM_CLASSES
    c1, c2, c3, c4 = cfg["channels"]
    in_ch = model_in_channels()

    n = c1 * in_ch * 3 * 3 + c1 * 2                 # stem conv + bn
    for cin, cout in ((c1, c2), (c2, c3), (c3, c4)):
        n += cin * 3 * 3 + cin * 2                  # depthwise + bn
        n += cin * cout + cout * 2                  # pointwise + bn
    n += pool_dim(cfg) * cfg["embed_dim"] + cfg["embed_dim"]   # embed fc
    n += sum(cfg["embed_dim"] * c + c for c in num_classes)
    return int(n)


def _as_pair(v):
    """把 int / 长度为 2 的序列统统变成 (t, f) 二元组。"""
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


# ==========================================================================
# PyTorch 模型
# ==========================================================================
if TORCH_AVAILABLE:

    class DSConvBlock(nn.Module):
        """深度可分离卷积块：depthwise 3x3 -> BN -> ReLU -> pointwise 1x1 -> BN -> ReLU。

        stride 支持 (时间, 频率) 分开给：频率轴过早下采样到 1~2 个 bin 会丢谐波结构，
        所以最后一块常用 (2, 1)。
        """

        def __init__(self, in_ch, out_ch, stride=(1, 1)):
            super().__init__()
            self.stride = _as_pair(stride)
            self.depthwise = nn.Conv2d(
                in_ch, in_ch, kernel_size=3, stride=self.stride, padding=1,
                groups=in_ch, bias=False,
            )
            self.bn1 = nn.BatchNorm2d(in_ch)
            self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.act(self.bn1(self.depthwise(x)))
            x = self.act(self.bn2(self.pointwise(x)))
            return x

    class MultiCmdModel(nn.Module):
        """共享骨干 + 三独立分类头。输入 [B, 1, T, 40]，T 可为任意值。"""

        def __init__(self, num_classes=None, cfg=None):
            super().__init__()
            cfg = cfg or config.MODEL
            num_classes = num_classes or slots.NUM_CLASSES
            c1, c2, c3, c4 = cfg["channels"]
            self.pool_mode = cfg.get("pool", "mean_energy")

            # stem 直接 (2,2) 下采样：25 ms/帧 -> 等效 50 ms/帧，峰值激活降到 1/4
            stem_stride = _as_pair(cfg.get("stem_stride", (2, 2)))
            in_ch = model_in_channels()
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, c1, kernel_size=3, stride=stem_stride, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=True),
            )
            strides = cfg.get("block_strides", ((2, 2), (2, 2), (2, 2)))
            self.blocks = nn.Sequential(
                DSConvBlock(c1, c2, stride=strides[0]),
                DSConvBlock(c2, c3, stride=strides[1]),
                DSConvBlock(c3, c4, stride=strides[2]),
            )
            self.dropout = nn.Dropout(cfg["dropout"])
            self.embed = nn.Sequential(
                nn.Flatten(),
                nn.Linear(pool_dim(cfg), cfg["embed_dim"]),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg["dropout"]),
            )
            self.head_room = nn.Linear(cfg["embed_dim"], num_classes[0])
            self.head_action = nn.Linear(cfg["embed_dim"], num_classes[1])
            self.head_param = nn.Linear(cfg["embed_dim"], num_classes[2])

        def pool_features(self, h):
            """[B,C,H,W] -> [B, 2C]。

            mean_energy（默认）：全局均值 + 全局二阶矩。
                等价于 mean/std 的线性化写法（std² = E[x²] - E[x]²），
                只用 mul + 全局池化 + concat，ncnn 的 int8 路径全支持；
            mean_std：均值 + 标准差，需要 sqrt/clamp，int8 会退回 fp32 子图，
                只在精度对拍时用；
            mean：只拼全局均值（v1 行为，丢掉了能量离散度）。
            """
            mean = F.adaptive_avg_pool2d(h, 1).flatten(1)
            if self.pool_mode == "mean":
                return mean
            energy = F.adaptive_avg_pool2d(h * h, 1).flatten(1)
            if self.pool_mode == "mean_energy":
                return torch.cat([mean, energy], dim=1)
            if self.pool_mode == "mean_energy_max":
                # 第三路取时间维最大值：保留最响的瞬态（清辅音/塞音），
                # 补偿 mean 池化在慢速语音里对短瞬态的稀释；全局 max 是 ncnn 已有算子。
                peak = F.adaptive_max_pool2d(h, 1).flatten(1)
                return torch.cat([mean, energy, peak], dim=1)
            var = (energy - mean * mean).clamp_min(1e-6)
            return torch.cat([mean, torch.sqrt(var)], dim=1)
        def forward(self, x):
            h = self.blocks(self.stem(x))
            feat = self.embed(self.dropout(self.pool_features(h)))
            return (
                self.head_room(feat),
                self.head_action(feat),
                self.head_param(feat),
            )

    class MultiCmdExport(nn.Module):
        """导出用包装：显式命名三个输出，pnnx 转换后即为三个 blob。"""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            room, action, param = self.model(x)
            return room, action, param


def build_model(num_classes=None, cfg=None):
    if not TORCH_AVAILABLE:
        raise RuntimeError("未安装 torch，无法构建训练模型：pip install torch")
    model = MultiCmdModel(num_classes=num_classes, cfg=cfg)
    return model


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


# ==========================================================================
# 无 torch 时的替代推理器：只验证链路，不参与精度结论
# ==========================================================================
class NumpySurrogate:
    """固定随机权重的轻量统计模型。

    输入 [B,1,T,40] 或 [T,40]，对时间维取 mean/std/max/min 四个统计量，
    经 tanh 隐层后接三个线性头。输出为三个头的 softmax 概率。
    """

    def __init__(self, num_classes=None, seed=20240101, embed_dim=96):
        num_classes = num_classes or slots.NUM_CLASSES
        rng = np.random.default_rng(seed)
        self.num_classes = tuple(num_classes)
        self.w = (rng.standard_normal((40 * 4, embed_dim)) / math.sqrt(40 * 4)).astype(np.float32)
        self.b = np.zeros(embed_dim, dtype=np.float32)
        self.heads = [
            (rng.standard_normal((embed_dim, c)) / math.sqrt(embed_dim)).astype(np.float32)
            for c in self.num_classes
        ]
        self.biases = [np.zeros(c, dtype=np.float32) for c in self.num_classes]

    def _features(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 4:
            x = x[:, 0]
        elif x.ndim == 2:
            x = x[None, ...]
        feats = np.concatenate(
            [x.mean(axis=1), x.std(axis=1), x.max(axis=1), x.min(axis=1)],
            axis=1,
        )
        return feats

    def predict_proba(self, x):
        feats = self._features(x)
        h = np.tanh(feats @ self.w + self.b)
        return [softmax(h @ w + b) for w, b in zip(self.heads, self.biases)]

    def predict(self, x, thresholds=None):
        probs = self.predict_proba(x)
        results = []
        for i in range(probs[0].shape[0]):
            results.append(slots.decode_result(
                probs[0][i], probs[1][i], probs[2][i], thresholds=thresholds,
            ))
        return results


# ==========================================================================
# 数值工具
# ==========================================================================
def softmax(logits):
    x = np.asarray(logits, dtype=np.float32)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / (e.sum(axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


def logits_to_probs(outputs):
    """Torch/onnx/ncnn 的原始输出 -> 三个概率数组。"""
    return tuple(softmax(o) for o in outputs)
