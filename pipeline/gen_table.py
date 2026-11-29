# -*- coding: utf-8 -*-
"""从 fp32 ncnn 模型实测各层激活范围，生成 ncnn int8 量化表（.table）。

为什么需要它
------------
ncnn2table 的 imagelist 流程是给图像输入设计的。本模型的输入是 float fbank
(1×390×40)，用它的 npy 模式凑出来的激活 scale 与真实取值差 3~4 倍：
实测 fcrelu_0 表里隐含上限仅 0.207，而真实激活到 0.93，中间层被大面积截断，
int8 模型因此掉 2.66pp 且出现 40+ 条样本整句判错。

它做什么
--------
用 fp32 的 model.ncnn.param/bin 跑一遍校准集，逐层记录 top blob 的 absmax；
权重按输出通道从 .bin 里直接读出来算 per-channel scale；然后写标准 .table：

    <layer>_param_0  s0 s1 s2 ...      # 权重，每输出通道一个 scale（127/max|w_c|）
    <layer>          127/max|act|      # 激活，键为层名（ncnn2int8 的查找方式）
    <input_blob>     127/max|input|

数值方向：ncnn 里 int8 = float × scale，所以 scale = 127 / max_abs。

用法
----
    python pipeline/gen_table.py --dir pipeline/build/s5_deploy --out model.table.v2
    python pipeline/gen_table.py --dir pipeline/build/s5_deploy --check model.table
"""

import argparse
import json
import os
import sys

import numpy as np


# ==========================================================================
# param 解析
# ==========================================================================
def parse_param(param_path):
    """解析 ncnn .param，返回 (layers, input_blob)。

    layers: [{"type","name","bottoms","tops","params"}]，顺序与文件一致。
    """
    with open(param_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines or not lines[0].startswith("7767517"):
        raise ValueError(f"不是 ncnn param 文件: {param_path}")

    layers = []
    input_blob = None
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        ltype, lname = parts[0], parts[1]
        nb, nt = int(parts[2]), int(parts[3])
        bottoms = parts[4:4 + nb]
        tops = parts[4 + nb:4 + nb + nt]
        kv = {}
        for item in parts[4 + nb + nt:]:
            if "=" in item:
                k, v = item.split("=", 1)
                try:
                    kv[int(k)] = int(v)
                except ValueError:
                    kv[k] = v
        if ltype == "Input" and tops:
            input_blob = tops[0]
        layers.append({"type": ltype, "name": lname,
                       "bottoms": bottoms, "tops": tops, "params": kv})
    return layers, input_blob


def read_table(path):
    """读 .table：返回 {key: [float...]}，保持文件顺序。"""
    table = {}
    order = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            key = parts[0]
            try:
                table[key] = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            order.append(key)
    return table, order


# ==========================================================================
# 实测激活
# ==========================================================================
def measure_activation(param_path, bin_path, sample_arrays, layers, input_blob="in0"):
    """跑 fp32 ncnn，返回 {层名: absmax(top blob)}。"""
    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    if net.load_param(param_path) != 0:
        raise RuntimeError(f"ncnn 加载 param 失败: {param_path}")
    if net.load_model(bin_path) != 0:
        raise RuntimeError(f"ncnn 加载 bin 失败: {bin_path}")

    # 每层都统计（Pooling 输出喂给后面的 InnerProduct，也要有 scale；
    # Split 取第一个 top，几路输出同值）
    probes = []
    for layer in layers:
        if layer["type"] == "Input" or not layer["tops"]:
            continue
        probes.append((layer["name"], layer["tops"][0]))

    amax = {name: 0.0 for name, _ in probes}
    for arr in sample_arrays:
        if arr.ndim == 3:
            arr = arr[0]
        mat = ncnn.Mat(np.ascontiguousarray(arr, dtype=np.float32))
        ex = net.create_extractor()
        if ex.input(input_blob, mat) != 0:
            raise RuntimeError(f"输入 blob 名不对，ncnn 拒绝输入: {input_blob}")
        for name, blob in probes:
            ret, out = ex.extract(blob)
            if ret != 0:
                continue
            v = float(np.abs(np.array(out, dtype=np.float32).ravel()).max())
            if v > amax[name]:
                amax[name] = v
    return amax


def measure_activation_stats(param_path, bin_path, sample_arrays, layers,
                             input_blob="in0", top_k=4000):
    """跑 fp32 ncnn，返回 {blob: {"absmax", "samples", "n", "pool"}}。

    pool 存每个样本绝对值最大的 top_k 个值（小层直接存全部），
    后面按样本数 × 元素数算出真实的分位点，内存只占常数级。
    """
    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    if net.load_param(param_path) != 0:
        raise RuntimeError(f"ncnn 加载 param 失败: {param_path}")
    if net.load_model(bin_path) != 0:
        raise RuntimeError(f"ncnn 加载 bin 失败: {bin_path}")

    probes = []
    for layer in layers:
        if layer["type"] == "Input" or not layer["tops"]:
            continue
        probes.append(layer["tops"][0])

    blobs = ([input_blob] if input_blob else []) + probes
    stats = {b: {"absmax": 0.0, "n": 0, "pool": []} for b in blobs}

    def absorb(blob, arr):
        a = np.abs(np.asarray(arr, dtype=np.float32).ravel())
        s = stats[blob]
        s["n"] = a.size
        v = float(a.max()) if a.size else 0.0
        if v > s["absmax"]:
            s["absmax"] = v
        if a.size <= top_k:
            s["pool"].append(a)
        else:
            s["pool"].append(np.partition(a, a.size - top_k)[a.size - top_k:])

    for arr in sample_arrays:
        if arr.ndim == 3:
            arr = arr[0]
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if input_blob:
            absorb(input_blob, arr)
        ex = net.create_extractor()
        if ex.input(input_blob, ncnn.Mat(arr)) != 0:
            raise RuntimeError(f"输入 blob 名不对，ncnn 拒绝输入: {input_blob}")
        for blob in probes:
            ret, out = ex.extract(blob)
            if ret != 0:
                continue
            absorb(blob, np.array(out, dtype=np.float32))

    for s in stats.values():
        s["samples"] = len(s["pool"])
    return stats


def quantile_of(entry, percentile):
    """从 measure_activation_stats 的条目取分位点；percentile>=100 即 absmax。"""
    if percentile >= 100.0:
        return entry["absmax"]
    pool = entry["pool"]
    n_samples = entry.get("samples", 0)
    if not pool or n_samples == 0:
        return entry["absmax"]
    flat = np.sort(np.concatenate(pool))
    total = entry["n"] * n_samples
    rank = int(np.ceil((1.0 - percentile / 100.0) * total))
    rank = max(1, min(rank, flat.size))
    return float(flat[flat.size - rank])


def load_calib(npy_list_path, limit=0):
    base = os.path.dirname(os.path.abspath(npy_list_path))
    with open(npy_list_path, "r", encoding="utf-8") as f:
        entries = [ln.strip() for ln in f if ln.strip()]
    if limit > 0:
        entries = entries[:limit]
    for rel in entries:
        yield np.load(os.path.join(base, rel))


# ==========================================================================
# 主流程
# ==========================================================================
def build_table(param_path, bin_path, npy_list_path, out_table,
                base_table=None, limit=0, margin=1.0, verbose=True,
                recompute_weights=False, percentile=99.99, percentile_map=None):
    """生成 .table，返回诊断 dict。

    激活 scale 用高分位（默认 p99.99）而不是 absmax：fbank 特征和 ReLU 输出的分布
    都是长尾，absmax 被极少数离群值拉高 2~3 倍，int8 分辨率会被白白浪费。实测
    p99.99 比 absmax 高 13.7pp（92.95% vs 79.21%），比旧表的紧范围高 1.6pp。

    权重 scale 默认从 base_table 原样继承（_param_0 行等价于 127/max|w|，与激活
    范围无关，换激活 scale 不会破坏一致性）；只有 --recompute-weights 才从 .bin 重算。
    """
    layers, input_blob = parse_param(param_path)

    model_bytes = os.path.getsize(bin_path)
    weight_bytes = None
    w_scales = None
    leftover = None
    if recompute_weights:
        for wb in (2, 4):
            try:
                # 试探阶段会把 fp32 的 bin 当成 fp16 读，读出 NaN 属正常现象，
                # 这里静音即可；最终按「剩余字节 ≤64」选定真实宽度。
                with np.errstate(invalid="ignore", divide="ignore"):
                    sc, left = median_weight_scales_bin_for(param_path, bin_path, wb)
            except Exception:
                continue
            if w_scales is None:
                weight_bytes, w_scales, leftover = wb, sc, left
            if abs(left) <= 64:
                weight_bytes, w_scales, leftover = wb, sc, left
                break

    # ---------- 激活 ----------
    samples = list(load_calib(npy_list_path, limit)) if npy_list_path else []
    stats = measure_activation_stats(param_path, bin_path, samples, layers, input_blob)
    act_max = {b: quantile_of(s, percentile) for b, s in stats.items()}
    input_max = act_max.get(input_blob, 0.0) if input_blob else 0.0

    # ---------- 组装 ----------
    old_table = {}
    if base_table and os.path.exists(base_table):
        old_table, _ = read_table(base_table)

    diag = []
    lines = []

    for layer in layers:
        if layer["type"] not in ("Convolution", "ConvolutionDepthWise", "InnerProduct"):
            continue
        name = layer["name"]
        key = f"{name}_param_0"
        num_output = layer["params"].get(0, 0)
        if w_scales is not None and name in w_scales:
            vals = w_scales[name]
            src = "bin"
        elif key in old_table:
            vals = old_table[key]
            src = "base"
        else:
            diag.append({"layer": name, "kind": "weights", "note": "缺少权重 scale"})
            continue
        lines.append(key + " " + " ".join("%.6f" % v for v in vals))
        if len(vals) != num_output:
            diag.append({"layer": name, "kind": "weights", "source": src,
                         "note": f"通道数 {len(vals)} 与 0={num_output} 不符"})

    for layer in layers:
        if layer["type"] == "Input" or not layer["tops"]:
            continue
        blob = layer["tops"][0]
        if blob not in act_max or act_max[blob] <= 1e-8:
            continue
        used = act_max[blob]
        # 逐层覆盖分位点：长尾特别重的层（如 mean×energy 的 mul）用全局 p99.99
        # 会把真实峰值裁掉数倍，这类层单独给 absmax 更稳。
        pct = (percentile_map or {}).get(layer["name"], percentile)
        if pct != percentile and blob in stats:
            # 100 = 用实测 absmax（完全不裁长尾）；其它值按该层自己的分位点取
            used = stats[blob]["absmax"] if pct >= 100 else quantile_of(stats[blob], pct)
            if used <= 1e-8:
                used = act_max[blob]
        scale = 127.0 / (used * margin)
        # 表里的 key 必须是层名：pnnx 导出的中间 blob 是数字编号（1、2、3…），
        # 而 ncnn2int8 是按层名查 scale 的，写 blob 名会导致所有层都"没有 scale param"。
        key = layer["name"]
        lines.append(f"{key} {scale:.6f}")

        old = old_table.get(key)
        amax = stats[blob]["absmax"] if blob in stats else 0.0
        diag.append({
            "layer": layer["name"],
            "blob": blob,
            "kind": "activation",
            "percentile": percentile,
            "observed_max": round(amax, 6),
            "used_max": round(used, 6),
            "new_scale": round(scale, 3),
            "new_implied_max": round(127.0 / scale, 6),
            "old_scale": round(old[0], 3) if old else None,
            "old_implied_max": round(127.0 / old[0], 6) if old else None,
            "ratio_old_over_new": round(old[0] / scale, 3) if old else None,
        })

    if input_blob and input_max > 1e-8:
        scale_in = 127.0 / (input_max * margin)
        lines.insert(0, f"{input_blob} {scale_in:.6f}")
        diag.insert(0, {"layer": input_blob, "kind": "input",
                        "percentile": percentile,
                        "observed_max": round(stats[input_blob]["absmax"], 6),
                        "used_max": round(input_max, 6),
                        "new_scale": round(scale_in, 3),
                        "new_implied_max": round(127.0 / scale_in, 6)})

    with open(out_table, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    report = {
        "param": os.path.abspath(param_path),
        "bin": os.path.abspath(bin_path),
        "table": os.path.abspath(out_table),
        "input_blob": input_blob,
        "num_calib": len(samples),
        "percentile": percentile,
        "weight_bytes": weight_bytes,
        "bin_size": model_bytes,
        "bin_leftover_bytes": leftover,
        "layers": diag,
    }
    if verbose:
        wsrc = ("bin 重算 %d bit / 剩余 %d B" % (weight_bytes * 8, leftover)
                if weight_bytes else "继承 %s" % (base_table or "-"))
        print(f"量化表 -> {out_table}")
        print(f"  校准样本 {len(samples)} / 权重 {wsrc} / 激活分位 p{percentile:g}")
        print(f"  {'blob/layer':16s} {'absmax':>10s} {'p分位':>10s} "
              f"{'旧隐含max':>10s} {'新隐含max':>10s} {'旧/新':>7s}")
        for d in diag:
            if d["kind"] == "weights":
                continue
            print(f"  {d['layer']:16s} {d['observed_max']:10.4f} {d['used_max']:10.4f} "
                  f"{(d.get('old_implied_max') if d.get('old_implied_max') is not None else float('nan')):10.4f} "
                  f"{d['new_implied_max']:10.4f} "
                  f"{(d.get('ratio_old_over_new') if d.get('ratio_old_over_new') is not None else float('nan')):7.2f}")
    return report


def median_weight_scales_bin_for(param_path, bin_path, weight_bytes):
    """按指定权重字节宽度解析 bin（供 auto 探测用），返回 (scales, leftover)。"""
    layers, _ = parse_param(param_path)
    dtype = np.float16 if weight_bytes == 2 else np.float32
    with open(bin_path, "rb") as f:
        data = f.read()

    scales = {}
    offset = 0
    for layer in layers:
        if layer["type"] not in ("Convolution", "ConvolutionDepthWise", "InnerProduct"):
            continue
        p = layer["params"]
        num_output = int(p.get(0, 0))
        if num_output <= 0:
            continue
        if layer["type"] == "InnerProduct":
            n_w, bias_term = int(p.get(2, 0)), int(p.get(1, 0))
        else:
            n_w, bias_term = int(p.get(6, 0)), int(p.get(5, 0))
        if n_w <= 0:
            continue

        need = n_w * weight_bytes
        if offset + need > len(data):
            raise ValueError("权重越界")
        w = np.frombuffer(data, dtype=dtype, count=n_w, offset=offset).astype(np.float32)
        offset += need

        if bias_term:
            offset += num_output * 4

        if n_w % num_output != 0:
            continue
        amax = np.abs(w.reshape(num_output, -1)).max(axis=1)
        amax = np.where(amax < 1e-8, 1e-8, amax)
        scales[layer["name"]] = 127.0 / amax

    return scales, len(data) - offset


# ==========================================================================
# 检表：用真实取值验证 table 会不会截断
# ==========================================================================
def check_table(param_path, bin_path, npy_list_path, table_path, limit=0,
                percentile=99.99):
    """校验一张表：分位点是否落在表的隐含上限内（absmax 只作参考，不参与判定）。"""
    layers, input_blob = parse_param(param_path)
    samples = list(load_calib(npy_list_path, limit))
    stats = measure_activation_stats(param_path, bin_path, samples, layers, input_blob)
    table, _ = read_table(table_path)

    rows = []
    name_of_blob = {}
    for layer in layers:
        for blob in layer["tops"]:
            name_of_blob[blob] = layer["name"]
    for blob, entry in stats.items():
        lname = name_of_blob.get(blob, blob)
        implied_by_table = table.get(lname) or table.get(blob)
        q = quantile_of(entry, percentile)
        if not implied_by_table:
            rows.append({"layer": lname, "status": "MISSING",
                         "absmax": round(entry["absmax"], 5),
                         "quantile": round(q, 5)})
            continue
        implied = 127.0 / implied_by_table[0]
        rows.append({
            "layer": lname,
            "absmax": round(entry["absmax"], 5),
            "quantile": round(q, 5),
            "implied_max": round(implied, 5),
            "status": "CLIP" if q > implied * 1.02 else "ok",
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="从 fp32 ncnn 模型实测激活，生成 int8 量化表")
    p.add_argument("--dir", default="pipeline/build/s5_deploy",
                   help="含 model.ncnn.param/bin、npy_list.txt 的目录")
    p.add_argument("--param", default="")
    p.add_argument("--bin", default="")
    p.add_argument("--npy-list", default="")
    p.add_argument("--out", default="model.table.v2")
    p.add_argument("--base-table", default="",
                   help="旧表：权重 scale 从这里继承（默认 model.table）")
    p.add_argument("--recompute-weights", action="store_true",
                   help="从 .bin 重算权重 scale（结果未经 ncnn2int8 校验，非必要别用）")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--percentile", type=float, default=99.99,
                   help="激活 scale 的分位点（默认 99.99；100 = 用 absmax，实测掉点严重）")
    p.add_argument("--pct-map", default="",
                   help='逐层覆盖分位点，如 "mul_0=100"（100=absmax）；多个用逗号分隔')
    p.add_argument("--report", default="", help="诊断 JSON 输出路径")
    p.add_argument("--check", default="", help="校验模式：给一个 .table，输出是否截断")
    args = p.parse_args(argv)

    d = os.path.abspath(args.dir)
    param = args.param or os.path.join(d, "model.ncnn.param")
    binary = args.bin or os.path.join(d, "model.ncnn.bin")
    npy_list = args.npy_list or os.path.join(d, "npy_list.txt")

    if args.check:
        rows = check_table(param, binary, npy_list, args.check, args.limit,
                           args.percentile)
        print(f"{'layer':16s} {'absmax':>10s} {'p分位':>10s} {'implied_max':>12s} {'status':>8s}")
        bad = 0
        for r in rows:
            print(f"{r['layer']:16s} {r['absmax']:10.4f} {r.get('quantile', float('nan')):10.4f} "
                  f"{r.get('implied_max', float('nan')):12.4f} {r['status']:>8s}")
            bad += int(r["status"] != "ok")
        print(f"\n截断/缺失层数: {bad} / {len(rows)}")
        return 0 if bad == 0 else 3

    out = args.out if os.path.isabs(args.out) else os.path.join(d, args.out)
    base = args.base_table or os.path.join(d, "model.table")
    pct_map = {}
    for item in (args.pct_map or "").split(","):
        if "=" in item:
            name, _, val = item.partition("=")
            try:
                pct_map[name.strip()] = float(val)
            except ValueError:
                print(f"[警告] --pct-map 里的 {item!r} 不是 层名=数值，已忽略")
    report = build_table(param, binary, npy_list, out,
                         base_table=base, limit=args.limit,
                         margin=args.margin,
                         recompute_weights=args.recompute_weights,
                         percentile=args.percentile,
                         percentile_map=pct_map)
    if args.report:
        path = args.report if os.path.isabs(args.report) else os.path.join(d, args.report)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"诊断 -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
