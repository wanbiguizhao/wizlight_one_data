# -*- coding: utf-8 -*-
"""量化前置自检：从服务器拉下来的产物，是否彼此一致、且与本地代码契约一致。

为什么需要
----------
量化掉点最常见的根因不是 ncnn2int8 本身，而是「校准集与模型不是同一套特征」：
旧 calib_x.npy 是 330 帧、post_zero 补零那一版导出的，config 后来改成 390 帧、
bucketed 长度 + post_silence 静音值。形状也许能对齐（都是 [N,1,T,40]），
scale 却已经偏了，量化表算出来的激活范围整层错位，最后表现为「量化后掉 3 个点，
查不出原因」。

所以 s5 之前先跑这一支：meta / calib / 权重 / 工具链 四方对齐，任何一项不一致
都直接报错，不要等到 ESP32 上才发现。

用法
----
    python pipeline/check_quant_inputs.py
    python pipeline/check_quant_inputs.py --model-dir ... --data-dir ...
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

OK, WARN, FAIL = "OK", "WARN", "FAIL"
_rows = []


def add(level, item, detail):
    _rows.append((level, item, detail))


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==========================================================================
# 1. 权重与 meta
# ==========================================================================
def check_model(model_dir, meta):
    pt = os.path.join(model_dir, "model.pt")
    if not os.path.exists(pt):
        add(FAIL, "model.pt", "缺失；pnnx 只吃 TorchScript，不能用 .pth 代替")
        return
    try:
        import torch
    except Exception as exc:
        add(WARN, "model.pt", f"本机无 torch，跳过校验（{exc}）")
        return
    try:
        m = torch.jit.load(pt, map_location="cpu")
    except Exception as exc:
        add(FAIL, "model.pt", f"不是可加载的 TorchScript：{exc}")
        return
    n = sum(p.numel() for p in m.parameters())
    expect = int(meta.get("num_parameters") or 0)
    if expect and n != expect:
        add(FAIL, "参数量", f"model.pt={n} 与 meta={expect} 不一致，可能拉错版本")
    else:
        add(OK, "参数量", f"{n}，与 meta 一致")

    # 输入形状：trace 时写进图里的 T 必须等于 meta 的 max_frames
    try:
        dummy = torch.zeros(1, *config.input_shape())
        with torch.no_grad():
            outs = m(dummy)
        add(OK, "前向", f"{len(outs)} 个输出，类数 {[int(o.shape[-1]) for o in outs]}")
    except Exception as exc:
        add(WARN, "前向", f"按本地 config {config.input_shape()} 跑不通：{exc}")


# ==========================================================================
# 2. 特征契约：meta["feature"] vs 本地 config.FEATURE
# ==========================================================================
def check_feature_contract(meta):
    feat = meta.get("feature") or {}
    if not feat:
        add(WARN, "特征契约", "meta 里没有 feature 块，无法核对")
        return
    critical = ("sample_rate", "win_length", "hop_length", "n_fft", "n_mels",
                "fmin", "fmax", "preemphasis", "window", "log_eps",
                "cmvn_eps", "max_frames", "pad_mode", "norm", "cmvn", "length_mode",
                "length_bucket")
    diffs = []
    for k in critical:
        a, b = feat.get(k, "<缺>"), config.FEATURE.get(k, "<缺>")
        if isinstance(a, float) or isinstance(b, float):
            try:
                if abs(float(a) - float(b)) < 1e-9:
                    continue
            except (TypeError, ValueError):
                pass
        if a != b:
            diffs.append(f"{k}: 服务器={a} / 本地={b}")
    if diffs:
        add(FAIL, "特征契约", "；".join(diffs))
        add(WARN, "结论", "服务器的特征版本与本地 config.py 不同，"
                          "calib_x.npy 必须按服务器那一版重新导出，不能直接复用旧文件")
    else:
        add(OK, "特征契约", "meta 与 config.FEATURE 逐键一致")


# ==========================================================================
# 3. 校准集与测试集
# ==========================================================================
def _trim_pad(feat):
    """去掉尾部补帧：s2 按 max_frames 定长落盘，尾部全是同一个静音向量。

    直接对整段求统计量会被补帧拉偏（本数据集约 40% 是补帧，pad≈-5.9），
    看起来像「calib 与 test 不同源」，其实两边去掉补帧后都是 mean≈0 / std≈1。
    """
    a = np.asarray(feat, dtype=np.float32)
    if a.ndim != 2 or len(a) < 2:
        return a
    tail = a[-1]
    keep = ~np.all(np.isclose(a, tail, atol=1e-5), axis=1)
    if not keep.any():
        return a
    last = int(np.nonzero(keep)[0][-1]) + 1
    return a[:last]


def _stats(items, nf):
    parts = [_trim_pad(np.asarray(x).reshape(-1, nf)).ravel() for x in items]
    v = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
    return float(v.mean()), float(v.std())


def check_calib(data_dir, meta):
    p = os.path.join(data_dir, "calib_x.npy")
    if not os.path.exists(p):
        add(FAIL, "calib_x.npy", f"缺失：{p}")
        return
    a = np.load(p, mmap_mode="r")
    size_mb = os.path.getsize(p) / 1024 / 1024
    if a.ndim != 4 or a.shape[1] != 1:
        add(FAIL, "calib 形状", f"{a.shape}，应为 [N,1,T,40]")
        return
    expect_t = int((meta.get("feature") or {}).get("max_frames") or config.FEATURE["max_frames"])
    if a.shape[2] != expect_t:
        add(FAIL, "calib 帧数", f"{a.shape[2]}（meta 声明 {expect_t}）；"
                                f"量化表会按错误的时间轴统计激活")
    else:
        add(OK, "calib 帧数", f"T={a.shape[2]} 与 meta 一致")
    if a.shape[3] != config.FEATURE["n_mels"]:
        add(FAIL, "calib 维数", f"F={a.shape[3]} ≠ config {config.FEATURE['n_mels']}")
    if not (100 <= a.shape[0] <= 1000):
        add(WARN, "calib 条数", f"{a.shape[0]} 条，建议 200~500（覆盖率与耗时折中）")
    else:
        add(OK, "calib 条数", f"{a.shape[0]} 条 / {size_mb:.1f} MB")
    # 数值分布：s2 按 max_frames 定长落盘，尾部是补帧（静音值），均值天然为负，
    # 所以不能拿「mean≈0」当判据；正确做法是去掉补帧后与 test 集比。
    sample_mu, sample_sd = _stats(a[: min(16, a.shape[0])], a.shape[-1])
    mu, sd = sample_mu, sample_sd
    tp = os.path.join(data_dir, "test_x.npy")
    if os.path.exists(tp):
        rmu, rsd = _stats(np.load(tp, mmap_mode="r")[:8], a.shape[-1])
        if abs(mu - rmu) > 0.5 or not (0.7 < sd / max(rsd, 1e-6) < 1.4):
            add(FAIL, "calib 分布", f"去补帧后 mean/std={mu:+.2f}/{sd:.2f} 与 test {rmu:+.2f}/{rsd:.2f} "
                                    f"不同源，量化表会按错的动态范围算 scale")
        else:
            add(OK, "calib 分布", f"去补帧后 mean/std={mu:+.2f}/{sd:.2f}，与 test {rmu:+.2f}/{rsd:.2f} 同源")
    else:
        add(WARN, "calib 分布", f"去补帧后 mean={mu:+.2f} std={sd:.2f}（无 test 集可比）")


def check_split(data_dir, name):
    xp = os.path.join(data_dir, f"{name}_x.npy")
    yp = os.path.join(data_dir, f"{name}_y.npy")
    if not (os.path.exists(xp) and os.path.exists(yp)):
        add(WARN, f"{name} 集", "缺失；只能做校准，无法量化前后对拍")
        return
    x = np.load(xp, mmap_mode="r")
    y = np.load(yp, mmap_mode="r")
    add(OK, f"{name} 集", f"x{x.shape} y{y.shape} / {os.path.getsize(xp)/1024/1024:.0f} MB")
    check_csv_alignment(data_dir, name, int(y.shape[0]))


def check_csv_alignment(data_dir, name, n_label):
    """清单行数必须与标签行数一致，抽查的音频路径必须真实存在。

    这两条是最容易被「只同步了一半」破坏的不变量：npy 从服务器新下、csv 还是
    上一代本地文件，行数对不上时 s4 直接 SystemExit；路径对不上时 s4 能跑完，
    但 errors.csv 里的定位信息是错的，等于白跑。
    """
    import csv as _csv

    path = os.path.join(data_dir, f"{name}_samples.csv")
    if not os.path.exists(path):
        add(WARN, f"{name}_samples.csv", "缺失（s4 会用空占位行兜底，报错定位会失效）")
        return
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(_csv.DictReader(f))
    if len(rows) != n_label:
        add(FAIL, f"{name}_samples.csv", f"{len(rows)} 行 ≠ 标签 {n_label} 行，"
                                         f"这份 csv 与 npy 不是同一次构建")
        return
    miss = 0
    probe = rows[:20]
    for r in probe:
        rel = r.get("audio_path") or ""
        if not os.path.exists(os.path.normpath(os.path.join(data_dir, rel))):
            miss += 1
    if probe and miss:
        add(FAIL, f"{name} 路径", f"抽查 {len(probe)} 条有 {miss} 条音频不存在，语料已换过代")
    else:
        add(OK, f"{name}_samples.csv", f"{len(rows)} 行，抽查路径全部存在")


# ==========================================================================
# 4. 工具链
# ==========================================================================
def check_tools(tool_root):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tool_root = tool_root or os.path.join(root, "tool")
    for name in ("pnnx", "ncnn2int8"):
        hits = []
        for dirpath, _dirs, files in os.walk(tool_root):
            for cand in (name, name + ".exe"):
                if cand in files:
                    hits.append(os.path.join(dirpath, cand))
        # release 包里 x64 / x86 / arm64 各有一份，跑错架构会直接报「不是有效的应用程序」
        x64 = [h for h in hits if os.sep + "x64" + os.sep in h]
        hit = (x64 or hits or [None])[0]
        if not hit:
            add(FAIL, name, "未找到，s5 会跳过该步骤")
        elif name == "ncnn2int8" and not x64:
            add(WARN, name, f"{hit}（非 x64，Windows 上跑不起来，检查 tool/ 目录）")
        else:
            add(OK, name, hit)
        if len(hits) > 1:
            add(WARN, name + " 多份", f"tool/ 下有 {len(hits)} 份，确认架构与 pnnx/ncnn 版本同批")
    try:
        import ncnn
        add(OK, "python ncnn", getattr(ncnn, "__version__", "已安装") + "（gen_table 要用它跑 fp32 校准）")
    except Exception as exc:
        add(FAIL, "python ncnn", f"import 失败：{exc}；pip install ncnn")


# ==========================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="量化前置自检")
    p.add_argument("--model-dir", default=config.S3_OUT)
    p.add_argument("--data-dir", default=config.S2_OUT)
    p.add_argument("--tool-root", default="")
    a = p.parse_args(argv)

    meta_path = os.path.join(a.model_dir, "model_meta.json")
    if not os.path.exists(meta_path):
        print(f"[FAIL] 缺少 {meta_path}")
        return 2
    meta = read_json(meta_path)

    print(f"模型目录: {os.path.abspath(a.model_dir)}")
    print(f"数据目录: {os.path.abspath(a.data_dir)}")
    print(f"meta 训练时间: {meta.get('created_at')} / 最佳 epoch {meta.get('best_epoch')} "
          f"/ val 有效指令 {meta.get('best_val_joint_valid_acc')}")
    print("")

    check_model(a.model_dir, meta)
    check_feature_contract(meta)
    check_calib(a.data_dir, meta)
    check_split(a.data_dir, "test")
    check_tools(a.tool_root)

    width = max(len(r[1]) for r in _rows) + 2
    for level, item, detail in _rows:
        print(f"[{level:4s}] {item.ljust(width)} {detail}")

    fails = [r for r in _rows if r[0] == FAIL]
    print("")
    if fails:
        print(f"结论：{len(fails)} 项不通过，先修好再跑 s5_quant_deploy.py")
        return 1
    print("结论：可以开始量化")
    return 0


if __name__ == "__main__":
    sys.exit(main())