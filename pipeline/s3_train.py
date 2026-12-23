# -*- coding: utf-8 -*-
"""技能3：端到端多分类模型训练。

模型：共享 DS-CNN 骨干 + 房间/动作/参数三个独立分类头，
多任务损失 = 三个交叉熵加权求和，按「三头全对」的验证集准确率早停。

没有 torch 的机器上：
    python pipeline/s3_train.py --check
只做数据/配置/形状自检并输出 check.json，不会假装训练过。

真实训练：
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python pipeline/s3_train.py --data-dir pipeline/build/s2_dataset --epochs 60
"""

import argparse
import math
import os
import time

import numpy as np

import common
import config
import features
import models
import slots


# ==========================================================================
# 数据
# ==========================================================================
def load_split(data_dir, split):
    x_path = os.path.join(data_dir, f"{split}_x.npy")
    y_path = os.path.join(data_dir, f"{split}_y.npy")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        raise SystemExit(
            f"缺少 {split} 数据: {x_path}\n先运行技能2: "
            f"python pipeline/s2_build_dataset.py"
        )
    x = np.load(x_path)
    y = np.load(y_path)
    if x.ndim != 4 or x.shape[1:] != config.input_shape():
        raise SystemExit(f"{split}_x.npy 形状异常: {x.shape}，期望 [N, *{config.input_shape()}]")
    if y.ndim != 2 or y.shape[0] != x.shape[0] or y.shape[1] != 3:
        raise SystemExit(f"{split}_y.npy 形状异常: {y.shape}")
    return x, y


def class_weights(y, num_classes):
    """按类别频率的倒数平方根加权，缓解负样本/长尾问题。"""
    weights = []
    for i, n_cls in enumerate(num_classes):
        counts = np.bincount(y[:, i], minlength=n_cls).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        w = 1.0 / np.sqrt(counts)
        w = w / w.mean()
        weights.append(w.astype(np.float32))
    return weights


class NpyDataset:
    """按「有效帧数」裁掉句尾填充再送模型。

    x.npy 仍是定长 [N,1,max_frames,40]（句尾补的是归一化静音值），
    这里按 {split}_len.npy 裁到真实帧数；同一个 batch 里长短不齐，
    由 pad_collate 按各样本自己的静音值补齐到 batch 内最长，
    所以模型看到的是「真声音 + 静音」，而不是「真声音 + 均值能量帧」。
    """

    def __init__(self, data_dir, split, variable=True, drop_truncated=False,
                 augment=False, delta_order=0, specaug_cfg=None, seed=42,
                 sample_weights=None):
        import torch

        self.x = np.load(os.path.join(data_dir, f"{split}_x.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(data_dir, f"{split}_y.npy"), mmap_mode="r")
        self.max_frames = int(self.x.shape[2])
        self.augment = bool(augment)
        self.delta_order = int(delta_order)
        self.specaug_cfg = dict(specaug_cfg or {})
        self._rng = np.random.default_rng(int(seed) + (0 if self.augment else 1))
        len_path = os.path.join(data_dir, f"{split}_len.npy")
        pad_path = os.path.join(data_dir, f"{split}_pad.npy")
        if os.path.exists(len_path):
            self.lengths = np.load(len_path)
        else:
            self.lengths = np.full(len(self.x), self.max_frames, dtype=np.int32)
        if os.path.exists(pad_path):
            self.pads = np.load(pad_path)
        else:
            self.pads = np.zeros(len(self.x), dtype=np.float32)
        self.variable = bool(variable)
        self._torch = torch
        if sample_weights is None:
            self.weights = np.ones(len(self.x), dtype=np.float32)
        else:
            self.weights = np.asarray(sample_weights, dtype=np.float32)
            if len(self.weights) != len(self.x):
                raise SystemExit(
                    f"样本权重长度 {len(self.weights)} 与数据集 {len(self.x)} 不一致")
        if self.variable:
            # T = bucket(有效帧数)：训练/验证/端侧共用同一套长度，避免池化特征漂移
            self.lengths = np.array([features.bucket_frames(int(v), config.FEATURE)
                                     for v in self.lengths], dtype=np.int32)
        else:
            self.lengths = np.full(len(self.x), self.max_frames, dtype=np.int32)

        idx = np.arange(len(self.x))
        if drop_truncated:
            # 满窗样本的句尾被硬截断，标签和内容已经不一致，训练时剔掉更干净
            idx = idx[self.lengths[idx] < self.max_frames]
        self.indices = idx

    def __len__(self):
        return len(self.indices)

    def bucket_at(self, i):
        """第 i 条（未剔样前）样本的 T，分桶 batch 用。"""
        j = int(self.indices[i])
        return int(self.lengths[j])

    def __getitem__(self, i):
        j = int(self.indices[i])
        t = int(self.lengths[j])
        t = max(1, min(t, self.max_frames))
        x = np.array(self.x[j, :, :t, :], dtype=np.float32)  # [1,T,40]
        y = np.array(self.y[j], dtype=np.int64)

        if self.augment and self.specaug_cfg:
            x = features.specaugment_np(x, self.specaug_cfg, self._rng)

        if self.delta_order > 0:
            # [1,T,40] -> [T,40] -> 差分堆叠 [D,T,40]
            x = features.stack_delta(x[0], order=self.delta_order)

        return (
            self._torch.from_numpy(x),
            np.asarray(self.pads[j], dtype=np.float32),
            self._torch.from_numpy(y),
            float(self.weights[j]),
        )


def pad_collate(batch, jitter=False, max_frames=None, bucket=None):
    """把样本补到 batch 内最长（或随机加长）；补的是各样本自己的静音值。

    正常情况下 BucketBatchSampler 已经保证同批同 T，这里只是兜底。
    jitter=True 时额外把整个 batch 随机加长 k 个桶（k=0..可达上界），
    让模型见过「句尾多几档静音」的样子——推理仍按自己的桶跑，
    这样既不吃定长那份算力，又不会一遇到补帧就崩。
    """
    import torch

    xs = [b[0] for b in batch]
    ys = [b[2] for b in batch]
    ws = [float(b[3]) if len(b) > 3 else 1.0 for b in batch]
    max_t = max(x.shape[1] for x in xs)
    target = max_t
    if jitter and bucket and max_frames:
        steps = (int(max_frames) - int(max_t)) // int(bucket)
        if steps > 0:
            target = int(max_t) + int(bucket) * int(np.random.randint(0, steps + 1))
    out = torch.empty(len(xs), xs[0].shape[0], target, xs[0].shape[-1], dtype=torch.float32)
    for i, (x, pad_value, _, _w) in enumerate(batch):
        # pad_value 是标量（global CMVN）或 [F] 向量（band CMVN），
        # 统一摊成 (1,1,F) 后广播，句尾每个 Mel 维填自己的静音值。
        pad = np.asarray(pad_value, dtype=np.float32).reshape(1, 1, -1)
        out[i].copy_(torch.from_numpy(np.ascontiguousarray(pad)).expand_as(out[i]))
        out[i, :, :x.shape[1], :] = x
    return out, torch.stack(ys), torch.tensor(ws, dtype=torch.float32)


def make_collate(jitter=False):
    """给 DataLoader 用的 collate：训练开抖动，验证/测试不开。"""
    import functools

    return functools.partial(
        pad_collate,
        jitter=bool(jitter),
        max_frames=int(config.FEATURE["max_frames"]),
        bucket=int(config.FEATURE.get("length_bucket", 1) or 1),
    )


class BucketBatchSampler:
    """把 T 相同的样本凑成一个 batch。

    这样训练时的 batch 里没有「为了对齐最长样本多出来的静音」，
    模型看到的 T 就是端侧会喂的 T（bucket(有效帧数)）。
    顺带省算力：不会为了 1 条 3.9 s 的样本让同批 63 条都按 3.9 s 算。
    """

    def __init__(self, dataset, batch_size, shuffle=True, drop_last=False, seed=0):
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    def _groups(self):
        groups = {}
        for i in range(len(self.dataset)):
            groups.setdefault(self.dataset.bucket_at(i), []).append(i)
        return groups

    @staticmethod
    def _n_batches(n, batch_size, drop_last):
        """drop_last 只在「这个桶本身够凑满一个 batch」时生效。

        否则小桶（比如只有 14 条的 160 帧桶）会被整桶丢掉，
        smoke 数据上甚至一个 batch 都不剩。
        """
        if drop_last and n >= batch_size:
            return n // batch_size
        return int(math.ceil(n / float(batch_size)))

    def __len__(self):
        return sum(self._n_batches(len(idx), self.batch_size, self.drop_last)
                   for idx in self._groups().values())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        groups = self._groups()
        keys = sorted(groups)
        if self.shuffle:
            rng.shuffle(keys)
        for key in keys:
            idx = np.asarray(groups[key])
            if self.shuffle:
                idx = idx[rng.permutation(len(idx))]
            keep_partial = not (self.drop_last and len(idx) >= self.batch_size)
            for s in range(0, len(idx), self.batch_size):
                chunk = idx[s:s + self.batch_size]
                if len(chunk) < self.batch_size and not keep_partial:
                    continue
                yield [int(v) for v in chunk]


# ==========================================================================
# 自检（无 torch 也能跑）
# ==========================================================================
def check(args):
    data_dir = os.path.abspath(args.data_dir)
    out_dir = common.ensure_dir(os.path.abspath(args.out))
    report = {
        "data_dir": data_dir,
        "torch_available": models.TORCH_AVAILABLE,
        "input_shape": list(config.input_shape()),
        "class_counts": list(slots.NUM_CLASSES),
        "estimated_parameters": models.estimate_parameters(),
        "checks": [],
        "ok": True,
    }

    def record(name, ok, detail=""):
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            report["ok"] = False

    meta_path = os.path.join(data_dir, "meta.json")
    record("meta.json 存在", os.path.exists(meta_path), meta_path)

    expected = list(config.input_shape())
    for split in ("train", "val", "test"):
        try:
            x, y = load_split(data_dir, split)
            record(f"{split} 特征形状", list(x.shape[1:]) == expected, str(x.shape))
            record(f"{split} 标签范围", y.min() >= 0 and all(
                y[:, i].max() < slots.NUM_CLASSES[i] for i in range(3)
            ), f"min={y.min(0)} max={y.max(0)}")
            record(f"{split} 非空", len(x) > 0, str(len(x)))
            record(f"{split} 数值有限", bool(np.isfinite(x[: min(64, len(x))]).all()), "")
        except Exception as exc:
            record(f"{split} 可读", False, str(exc))

    calib_path = os.path.join(data_dir, "calib_x.npy")
    if os.path.exists(calib_path):
        calib = np.load(calib_path, mmap_mode="r")
        record("校准集形状", list(calib.shape[1:]) == expected, str(calib.shape))
        record("校准集数量合理（<=500，正式建议 200~500）", 0 < len(calib) <= 500,
               f"{len(calib)} 条")
    else:
        record("校准集存在", False, calib_path)

    if models.TORCH_AVAILABLE:
        import torch

        model = models.build_model().eval()
        in_ch = models.model_in_channels()
        dummy = torch.zeros(1, in_ch, *config.input_shape()[1:])
        with torch.no_grad():
            out = model(dummy)
        record("三头输出形状", [tuple(o.shape) for o in out] ==
               [(1, c) for c in slots.NUM_CLASSES], str([tuple(o.shape) for o in out]))
        params = models.count_parameters(model)
        report["parameters"] = params
        record("参数量与估算一致（±5%）",
               abs(params - report["estimated_parameters"]) <= report["estimated_parameters"] * 0.05,
               f"实际 {params} / 估算 {report['estimated_parameters']}")
        report["torch_version"] = torch.__version__

    common.write_json(os.path.join(out_dir, "check.json"), report)

    common.banner("技能3 训练前置自检")
    for c in report["checks"]:
        print(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    if not models.TORCH_AVAILABLE:
        print("  [SKIP] 未安装 torch：不构建模型、不训练；安装后重跑即可。")
    print(f"  自检结果: {'通过' if report['ok'] else '存在失败项'} -> "
          f"{os.path.join(out_dir, 'check.json')}")
    return 0 if report["ok"] else 1


# ==========================================================================
# 评估
# ==========================================================================
def precise_bn(model, loader, device):
    """用训练集重算 BN 的 running_mean/var（momentum=None 的累积平均）。

    为什么需要：batch 按桶组织，每个 batch 的 T 不同，BN 滑动统计在多个空间尺寸
    之间被平均，lr 一高就严重滞后于当前权重；评估时用的是这些过期统计，
    val 于是会在相邻 epoch 之间抖 40 个点，连 best_model 都挑错。
    这里只重算统计，不动权重；dropout 等模块保持 eval 状态，避免统计里混进
    训练态的激活分布。
    """
    import torch
    import torch.nn as nn

    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None      # 累积平均：等于对全训练集算真实均值/方差
        m.train()
    with torch.no_grad():
        for x, _y, _w in loader:
            model(x.to(device))
    for m in bns:
        m.momentum = 0.1       # 恢复默认，后续训练继续滑动更新


def evaluate(model, loader, device, criterions=None):
    import torch

    model.eval()
    total = 0
    correct = np.zeros(3, dtype=np.int64)
    joint_all = 0
    joint_valid = 0
    valid_count = 0
    loss_sum = 0.0

    with torch.no_grad():
        for x, y, _w in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            if criterions is not None:
                loss = sum(
                    config.MODEL["loss_weights"][i]
                    * criterions[i](outputs[i], y[:, i]).mean()
                    for i in range(3)
                )
                loss_sum += float(loss.item()) * x.size(0)

            preds = [o.argmax(dim=1) for o in outputs]
            correct += np.array([(preds[i] == y[:, i]).sum().item() for i in range(3)])
            all_ok = torch.ones(x.size(0), dtype=torch.bool, device=device)
            for i in range(3):
                all_ok &= preds[i] == y[:, i]
            joint_all += int(all_ok.sum().item())

            valid = (
                (y[:, 0] < slots.INVALID_ROOM)
                & (y[:, 1] < slots.INVALID_ACTION)
                & (y[:, 2] < slots.INVALID_PARAM)
            )
            joint_valid += int((all_ok & valid).sum().item())
            valid_count += int(valid.sum().item())
            total += x.size(0)

    return {
        "loss": loss_sum / max(1, total),
        "room_acc": correct[0] / max(1, total),
        "action_acc": correct[1] / max(1, total),
        "param_acc": correct[2] / max(1, total),
        "joint_acc": joint_all / max(1, total),
        "joint_valid_acc": joint_valid / max(1, valid_count) if valid_count else 0.0,
        "num_samples": total,
        "num_valid": valid_count,
    }


# ==========================================================================
# 训练
# ==========================================================================
def train(args):
    if not models.TORCH_AVAILABLE:
        print("未安装 torch，无法训练。")
        print("  CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("  先跑自检: python pipeline/s3_train.py --check")
        return 2

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    if args.epochs < 1:
        print("--epochs 必须 >= 1")
        return 2

    data_dir = os.path.abspath(args.data_dir)
    out_dir = common.ensure_dir(os.path.abspath(args.out))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    print(f"[技能3] device={device}")

    if args.room_weight != 1.0:
        lw = list(config.MODEL["loss_weights"])
        lw[0] = float(args.room_weight)
        config.MODEL["loss_weights"] = tuple(lw)
        print(f"  房间头损失加权: room x{args.room_weight} -> "
              f"{config.MODEL['loss_weights']}")

    delta_order = int(config.TRAIN.get("delta_order", 0) or 0)
    specaug_cfg = config.TRAIN.get("specaug", {})
    # 真实行采样加权：按 train_samples.csv 的 backend 标记给指定后端样本提权重
    sample_weights = None
    if args.real_weight != 1.0:
        samples_csv = os.path.join(data_dir, "train_samples.csv")
        if os.path.exists(samples_csv):
            samp = common.read_csv(samples_csv)
            sample_weights = np.array([
                args.real_weight if (s.get("backend") or "") == args.real_backend else 1.0
                for s in samp], dtype=np.float32)
            n_real = int((sample_weights > 1.0).sum())
            print(f"  真实行加权: {n_real} 条 ×{args.real_weight} "
                  f"（后端 {args.real_backend}）")
        else:
            print("  [警告] 未找到 train_samples.csv，采样加权未生效")

    train_ds = NpyDataset(data_dir, "train", variable=not args.fixed_length,
                          drop_truncated=args.drop_truncated,
                          augment=True, delta_order=delta_order,
                          specaug_cfg=specaug_cfg if specaug_cfg.get("enabled") else None,
                          seed=args.seed, sample_weights=sample_weights)
    val_ds = NpyDataset(data_dir, "val", variable=not args.fixed_length,
                        drop_truncated=args.eval_drop_truncated,
                        augment=False, delta_order=delta_order, seed=args.seed)
    test_ds = NpyDataset(data_dir, "test", variable=not args.fixed_length,
                         drop_truncated=args.eval_drop_truncated,
                         augment=False, delta_order=delta_order, seed=args.seed)
    if args.drop_truncated:
        print(f"  剔除满窗样本：训练 {len(train_ds)} 条"
              f"（原 {len(np.load(os.path.join(data_dir, 'train_y.npy'), mmap_mode='r'))}）")
    if args.eval_drop_truncated:
        print(f"  剔除满窗样本：验证 {len(val_ds)} 条 / 测试 {len(test_ds)} 条（可部署口径）")
    if args.t_jitter:
        print(f"  T 抖动：训练时随机把 batch 加长 0~{(int(config.FEATURE['max_frames']) - 1)//int(config.FEATURE['length_bucket'])} 个桶")

    # 按 T 分桶凑 batch：同批同长，训练看到的输入和端侧完全一致
    buckets = np.bincount([train_ds.bucket_at(i) for i in range(len(train_ds))])
    top = np.argsort(-buckets)[:6]
    print("  训练集长度桶：" + "，".join(
        f"{int(t)}帧×{int(buckets[t])}" for t in top if buckets[t] > 0))
    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(
            train_ds, args.batch, shuffle=True,
            drop_last=len(train_ds) > args.batch, seed=args.seed),
        num_workers=args.num_workers, collate_fn=make_collate(jitter=args.t_jitter),
    )
    val_loader = DataLoader(
        val_ds, batch_sampler=BucketBatchSampler(val_ds, args.batch, shuffle=False),
        num_workers=args.num_workers, collate_fn=make_collate(False),
    )
    test_loader = DataLoader(
        test_ds, batch_sampler=BucketBatchSampler(test_ds, args.batch, shuffle=False),
        num_workers=args.num_workers, collate_fn=make_collate(False),
    )

    model = models.build_model().to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        init_sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(init_sd, strict=False)
        print(f"  继承初始化：{args.init_from}")
        if missing:
            print(f"    未匹配键（{len(missing)}）：{', '.join(missing)}")
        if unexpected:
            print(f"    多余键（{len(unexpected)}）：{', '.join(unexpected)}")
    n_params = models.count_parameters(model)
    print(f"[技能3] 参数量 {n_params}（int8 约 {n_params / 1024:.1f} KB）")

    losses = class_weights(np.load(os.path.join(data_dir, "train_y.npy")), slots.NUM_CLASSES)
    criterions = [
        nn.CrossEntropyLoss(
            weight=torch.tensor(losses[i], dtype=torch.float32, device=device),
            label_smoothing=config.MODEL["label_smoothing"],
            reduction="none",
        )
        for i in range(3)
    ]
    # 分层参数组：骨干 = stem/blocks/embed；三头 = head_room/head_action/head_param。
    # 继承微调时可冻结骨干只训头，或给骨干更低 lr（分层微调），避免小批真人数据
    # 把合成底座的声学先验冲掉、或在稀疏类别上过拟合。
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        (head_params if name.startswith("head_") else backbone_params).append(p)

    head_lr = args.head_lr if args.head_lr > 0 else args.lr
    backbone_lr = args.backbone_lr if args.backbone_lr > 0 else args.lr

    if args.freeze_backbone:
        for p in backbone_params:
            p.requires_grad = False
        param_groups = [{"params": head_params, "lr": head_lr}]
        trainable = sum(p.numel() for p in head_params)
        print(f"  冻结骨干：仅训三头，可训练参数 {trainable}（骨干 {len(backbone_params)} 组冻结）")
    else:
        param_groups = [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ]
        trainable = sum(p.numel() for p in head_params + backbone_params)
        if backbone_lr != head_lr:
            print(f"  分层微调：骨干 lr={backbone_lr:.2e}，三头 lr={head_lr:.2e}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(0, int(args.sched_patience)),
        min_lr=1e-5,
    )
    warmup_epochs = max(0, int(math.ceil(float(args.lr_warmup))))
    # 记录各组基础 lr，warmup 按组各自线性升到目标（分层 lr 下两组基线不同）
    group_base_lr = [g["lr"] for g in optimizer.param_groups]
    if warmup_epochs:
        print(f"  线性 warmup：前 {warmup_epochs} 轮升到各组目标 lr，期间不降 lr、不判早停")

    best_acc = -1.0
    best_epoch = -1
    bad_epochs = 0
    log_rows = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        # 线性 warmup：按轮粒度缩放 lr，warmup 期间不降 lr、也不参与 best/早停判定，
        # 否则前几轮低 lr 的低分会被当成「不提升」，把降 lr 和早停都触发掉。
        in_warmup = warmup_epochs > 0 and epoch <= warmup_epochs
        if in_warmup:
            for gi, group in enumerate(optimizer.param_groups):
                group["lr"] = group_base_lr[gi] * (epoch / float(warmup_epochs))

        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y, w in train_loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            head_losses = []
            for i in range(3):
                ce = criterions[i](outputs[i], y[:, i])      # [B] 逐样本
                head_losses.append((w * ce).sum() / w.sum())
            loss = sum(
                config.MODEL["loss_weights"][i] * head_losses[i]
                for i in range(3)
            )
            loss.backward()
            trainable_params = [p for g in optimizer.param_groups for p in g["params"]]
            nn.utils.clip_grad_norm_(trainable_params, 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * x.size(0)
            seen += x.size(0)

        train_loss = loss_sum / max(1, seen)
        if args.precise_bn:
            precise_bn(model, train_loader, device)
        val = evaluate(model, val_loader, device, criterions=criterions)
        if not in_warmup:
            scheduler.step(val["joint_valid_acc"])
        lr = optimizer.param_groups[0]["lr"]
        log_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val["loss"], 5),
            "val_room_acc": round(val["room_acc"], 4),
            "val_action_acc": round(val["action_acc"], 4),
            "val_param_acc": round(val["param_acc"], 4),
            "val_joint_acc": round(val["joint_acc"], 4),
            "val_joint_valid_acc": round(val["joint_valid_acc"], 4),
            "lr": lr,
        })
        print(
            f"  epoch {epoch:03d} loss={train_loss:.4f} "
            f"val_joint={val['joint_acc']:.4f} val_valid={val['joint_valid_acc']:.4f} "
            f"room={val['room_acc']:.3f} act={val['action_acc']:.3f} "
            f"par={val['param_acc']:.3f} lr={lr:.2e}"
        )

        if in_warmup:
            continue

        if val["joint_valid_acc"] > best_acc + 1e-6:
            best_acc = val["joint_valid_acc"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pth"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.early_stop:
                print(f"  验证集连续 {bad_epochs} 轮未提升，提前停止")
                break

    common.write_csv(os.path.join(out_dir, "train_log.csv"), log_rows)

    if best_epoch < 0:
        # warmup 期长于总轮数时没有任何一轮参与 best 判定，兜底存最后一轮
        torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pth"))
        best_epoch = args.epochs

    # 用最佳权重评估测试集并导出 TorchScript
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_model.pth"),
                                     map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    val_metrics = evaluate(model, val_loader, device)

    model.eval()
    # 统一在 CPU 上 trace，避免 CUDA 训练出的 .pt 在无 GPU 的机器/转换工具上加载失败。
    # 这里仍用 max_frames（390）的定长 dummy：pnnx 需要一个具体 shape 才能转；
    # 转出来的 ncnn 图里没有固定尺寸算子（无 AdaptivePool 之外的 shape 绑定），
    # ncnn 运行时会按输入的 h 重新推导，所以 ESP32 侧可以喂任意帧数。
    # 这条假设由 s4 的「变长推理」对比验证（torch 与 ncnn 在同一条短句上概率应一致）。
    export_model = models.MultiCmdExport(model).to("cpu").eval()
    in_ch = models.model_in_channels()
    dummy = torch.zeros(1, in_ch, *config.input_shape()[1:])
    with torch.no_grad():
        traced = torch.jit.trace(export_model, dummy)
    traced.save(os.path.join(out_dir, "model.pt"))

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_shape": list(config.input_shape()),
        "feature": config.FEATURE,
        "num_classes": list(slots.NUM_CLASSES),
        "labels": slots.labels_for_json(),
        "thresholds": config.THRESHOLDS,
        "num_parameters": n_params,
        "arch": config.MODEL.get("arch"),
        "model": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.MODEL.items()},
        "decode": dict(config.DECODE),
        "dynamic_frames": not args.fixed_length,
        "delta_order": int(config.TRAIN.get("delta_order", 0) or 0),
        "specaug": dict(config.TRAIN.get("specaug", {})),
        "length_mode": ("bucketed" if int(config.FEATURE.get("length_bucket", 1) or 1) > 1
                        else "variable") if not args.fixed_length else "fixed",
        "length_bucket": int(config.FEATURE.get("length_bucket", 1) or 1),
        "dropped_truncated": bool(args.drop_truncated),
        "torch_version": torch.__version__,
        "best_epoch": best_epoch,
        "best_val_joint_valid_acc": round(best_acc, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "device": str(device),
            "loss_weights": config.MODEL["loss_weights"],
            "init_from": args.init_from,
            "freeze_backbone": bool(args.freeze_backbone),
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "trainable_parameters": trainable,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    common.write_json(os.path.join(out_dir, "model_meta.json"), meta)

    len_desc = (
        f"定长 {config.FEATURE['max_frames']} 帧" if args.fixed_length else "变长输入（按桶对齐）"
    )
    lines = [
        "# 技能3 训练报告",
        "",
        f"- 最佳 epoch：{best_epoch}",
        f"- 参数量：{n_params}（int8 权重约 {n_params / 1024:.1f} KB）",
        f"- 架构：{config.MODEL['arch']} | stem stride {config.MODEL['stem_stride']} | "
        f"channels {config.MODEL['channels']} | pool {config.MODEL['pool']} | {len_desc}",
        f"- 验证集三头全对：{val_metrics['joint_acc']:.2%}",
        f"- 验证集（仅有效指令）三头全对：{val_metrics['joint_valid_acc']:.2%}",
        f"- 测试集三头全对：{test_metrics['joint_acc']:.2%}",
        f"- 测试集（仅有效指令）三头全对：{test_metrics['joint_valid_acc']:.2%}",
        "",
        "| 分类头 | 验证集准确率 | 测试集准确率 |",
        "| --- | --- | --- |",
        f"| 房间 | {val_metrics['room_acc']:.2%} | {test_metrics['room_acc']:.2%} |",
        f"| 动作 | {val_metrics['action_acc']:.2%} | {test_metrics['action_acc']:.2%} |",
        f"| 参数 | {val_metrics['param_acc']:.2%} | {test_metrics['param_acc']:.2%} |",
        "",
        f"TorchScript：`model.pt`；权重：`best_model.pth`",
    ]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    common.banner("技能3 训练完成")
    print(f"  最佳 epoch : {best_epoch}，验证集有效指令全对 {best_acc:.2%}")
    print(f"  测试集全对 : {test_metrics['joint_acc']:.2%} "
          f"（有效指令 {test_metrics['joint_valid_acc']:.2%}）")
    print(f"  权重       : {os.path.join(out_dir, 'best_model.pth')}")
    print(f"  TorchScript: {os.path.join(out_dir, 'model.pt')}")
    print(f"  训练日志   : {os.path.join(out_dir, 'train_log.csv')}")

    if args.target_valid_acc > 0 and best_acc < args.target_valid_acc:
        print(f"  [警告] 验证集准确率低于目标 {args.target_valid_acc:.0%}")
        return 1
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="技能3：多任务语音分类模型训练")
    p.add_argument("--data-dir", default=config.S2_OUT)
    p.add_argument("--out", default=config.S3_OUT)
    p.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    p.add_argument("--batch", type=int, default=config.TRAIN["batch_size"])
    p.add_argument("--lr", type=float, default=config.TRAIN["lr"])
    p.add_argument("--weight-decay", type=float, default=config.TRAIN["weight_decay"])
    p.add_argument("--early-stop", type=int, default=config.TRAIN["early_stop_patience"])
    p.add_argument("--num-workers", type=int, default=config.TRAIN["num_workers"])
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=config.TRAIN["seed"])
    p.add_argument("--cmvn", choices=("global", "frame", "band"), default="",
                   help="覆盖 config.FEATURE['cmvn']，必须与 s2 建库时一致")
    p.add_argument("--lr-warmup", type=float, default=config.TRAIN["lr_warmup"],
                   help="前 N 轮线性 warmup（轮，可为小数），0 关闭")
    p.add_argument("--sched-patience", type=int, default=config.TRAIN["sched_patience"],
                   help="val 连续 patience+1 轮不提升就降 lr（默认 1，即连坏 2 轮）")
    p.add_argument("--check", action="store_true", help="只做前置自检，不训练")
    p.add_argument("--fixed-length", action="store_true",
                   help=f"回到老行为：每条都补齐到 {config.FEATURE['max_frames']} 帧再训练（默认按有效帧裁剪）")
    p.add_argument("--drop-truncated", action="store_true",
                   help="训练集剔除有效帧 >= max_frames 的满窗样本（句尾被硬截断的那批）")
    p.add_argument("--eval-drop-truncated", action="store_true",
                   help="验证/测试也剔除满窗样本（报「可部署口径」，报告里两组数并列）")
    p.add_argument("--t-jitter", action="store_true",
                   help="训练时把 batch 随机加长 0~k 个桶（实测无收益：池化对越长越偏，"
                        "部署用的又是最短情形，只在排查时用）")
    p.add_argument("--precise-bn", action="store_true",
                   help="每轮评估前用训练集重算 BN 统计（消掉 val 大幅震荡，让 best_model 选得准）")
    p.add_argument("--target-valid-acc", type=float, default=0.0,
                   help="验证集有效指令全对率低于该值时返回码 1")
    p.add_argument("--delta-order", type=int, default=-1, choices=(0, 1, 2),
                   help="差分阶数：0=静态；1=+Δ；2=+Δ+ΔΔ；-1 沿用 config.TRAIN")
    p.add_argument("--specaug", action="store_true",
                   help="开启训练期频谱/时间掩码（SpecAugment，推理零成本）")
    p.add_argument("--real-weight", type=float, default=1.0,
                   help="真实后端样本的逐样本损失权重（1.0=不加权；10=提权 10 倍）")
    p.add_argument("--real-backend", default="esp32_human",
                   help="参与加权的样本 backend 标记（对齐 labels.csv 的 backend 列）")
    p.add_argument("--init-from", default="",
                   help="继承微调：从已有 best_model.pth / state_dict 加载权重后再训练")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="继承微调时冻结骨干(stem/blocks/embed)，只训练三个分类头；"
                        "避免小批真人数据把合成先验冲掉/过拟合")
    p.add_argument("--head-lr", type=float, default=0.0,
                   help="分类头参数组学习率（0=沿用 --lr）")
    p.add_argument("--backbone-lr", type=float, default=0.0,
                   help="骨干参数组学习率（0=沿用 --lr；分层微调时给骨干更低 lr，如 1e-4）")
    p.add_argument("--room-weight", type=float, default=1.0,
                   help="房间头损失权重倍率（1.0=均衡；>1 提高房间头在多任务损失中的占比）")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    if getattr(args, "cmvn", ""):
        config.FEATURE["cmvn"] = args.cmvn
    else:
        # 未显式指定时继承建库时实际使用的 cmvn，避免把 config 默认值写进
        # model_meta.json（否则推理/端侧会按错误的归一化方式取特征）。
        ds_meta = common.read_json(os.path.join(args.data_dir, "meta.json"))
        ds_cmvn = (ds_meta.get("feature") or {}).get("cmvn")
        if ds_cmvn:
            config.FEATURE["cmvn"] = ds_cmvn
    if getattr(args, "delta_order", -1) >= 0:
        config.TRAIN["delta_order"] = int(args.delta_order)
    if getattr(args, "specaug", False):
        config.TRAIN["specaug"]["enabled"] = True
    return check(args) if args.check else train(args)


if __name__ == "__main__":
    import sys
    sys.exit(main())
