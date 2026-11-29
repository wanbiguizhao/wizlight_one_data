"""定位 int8 量化损失落在哪一层。

用法::

    python pipeline/diag_int8_layers.py --limit 50

做法：同一批校准输入分别喂 fp32 与 int8 的 ncnn 模型，逐层取 top blob，
算相对误差 ||y_i8 - y_f32|| / ||y_f32||，按误差从大到小排序。

依赖 python 版 ncnn（与 gen_table.py 同一个包）。相对误差接近 0 的层是安全的，
误差突然跳到 10% 以上的那层，就是该放回 fp32 或放宽 scale 的候选。
"""
import argparse
import os
import sys

import numpy as np


def load_net(param, bin_path):
    import ncnn
    net = ncnn.Net()
    net.opt.num_threads = 1
    net.opt.use_vulkan_compute = False
    if net.load_param(param) != 0:
        raise SystemExit(f"加载 param 失败: {param}")
    if net.load_model(bin_path) != 0:
        raise SystemExit(f"加载 bin 失败: {bin_path}")
    return net


def run_blobs(net, input_blob, arr, blobs):
    import ncnn
    ex = net.create_extractor()
    if ex.input(input_blob, ncnn.Mat(np.ascontiguousarray(arr, dtype=np.float32))) != 0:
        raise SystemExit(f"输入 blob 名不对: {input_blob}")
    out = {}
    for name in blobs:
        ret, mat = ex.extract(name)
        if ret == 0:
            out[name] = np.array(mat).reshape(-1)
    return out


def blob_order(layers, input_blob):
    """按 param 里层出现顺序收集 unique top blob，跳过输入自身。"""
    names, seen = [], {input_blob}
    for layer in layers:
        for top in layer["tops"]:
            if top not in seen:
                seen.add(top)
                names.append(top)
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description="int8 逐层误差定位")
    p.add_argument("--dir", default=os.path.join("pipeline", "build", "s5_deploy"))
    p.add_argument("--limit", type=int, default=50, help="用多少条校准样本")
    p.add_argument("--top", type=int, default=0, help="只打印最差的 N 层，0=全部")
    args = p.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen_table

    d = args.dir
    fp32_param = os.path.join(d, "model.ncnn.param")
    fp32_bin = os.path.join(d, "model.ncnn.bin")
    i8_param = os.path.join(d, "model_int8.param")
    i8_bin = os.path.join(d, "model_int8.bin")
    npy_list = os.path.join(d, "npy_list.txt")
    for path in (fp32_param, fp32_bin, i8_param, i8_bin, npy_list):
        if not os.path.exists(path):
            raise SystemExit(f"缺少 {path}")

    layers, input_blob = gen_table.parse_param(fp32_param)
    blobs = blob_order(layers, input_blob)
    samples = list(gen_table.load_calib(npy_list, args.limit))
    if not samples:
        raise SystemExit("校准样本为空")
    print(f"[info] {len(samples)} 条样本，{len(blobs)} 个 blob，输入 {input_blob}")

    net32 = load_net(fp32_param, fp32_bin)
    net8 = load_net(i8_param, i8_bin)

    num = {b: 0.0 for b in blobs}      # Σ||c - a||²
    den = {b: 0.0 for b in blobs}      # Σ||a||²
    dot = {b: 0.0 for b in blobs}      # Σ<a, c>
    nn = {b: 0.0 for b in blobs}       # Σ||c||²
    amax32 = {b: 0.0 for b in blobs}
    miss = set()

    for arr in samples:
        y32 = run_blobs(net32, input_blob, arr, blobs)
        y8 = run_blobs(net8, input_blob, arr, blobs)
        for b in blobs:
            a, c = y32.get(b), y8.get(b)
            if a is None or c is None:
                miss.add(b)
                continue
            if a.shape != c.shape:
                miss.add(b)
                continue
            num[b] += float(np.sum((c - a) ** 2))
            den[b] += float(np.sum(a ** 2))
            dot[b] += float(np.sum(a * c))
            nn[b] += float(np.sum(c ** 2))
            amax32[b] = max(amax32[b], float(np.max(np.abs(a))) if a.size else 0.0)

    rows = []
    for b in blobs:
        if b in miss or den[b] <= 0 or nn[b] <= 0:
            continue
        raw = (num[b] / den[b]) ** 0.5
        # 中间 blob 里 ncnn 可能直接存 int8（按 127/max 缩放），数量级天然对不上。
        # 拟合最优缩放 alpha = <a,c>/||c||²，扣掉它之后的残差才是真误差。
        alpha = dot[b] / nn[b]
        resid = (den[b] - 2.0 * alpha * dot[b] + alpha * alpha * nn[b])
        resid = (max(resid, 0.0) / den[b]) ** 0.5
        rows.append((resid, raw, alpha, b, amax32[b]))

    rows.sort(reverse=True)
    if args.top:
        rows = rows[: args.top]

    print(f"  {'blob':<6} {'真误差':>8} {'原始比':>8} {'alpha':>7} {'fp32 absmax':>12}")
    for resid, raw, alpha, name, mx in rows:
        print(f"  {name:<6} {resid:7.2%} {raw:7.0%} {alpha:7.3f} {mx:12.4f}")
    if miss:
        print(f"  [跳过 {len(miss)} 个 blob：int8 模型里缺失或形状不符]")
    print("\n判读：alpha ≈ 1 时两列等价；alpha 明显偏离 1（如 8 倍、29 倍）说明该 blob"
          "在 int8 模型里直接存整数，「原始比」无意义，只看「真误差」。"
          "真误差 <2% 的层无碍，某一层明显高于前后层才是量化把它裁坏了。")


if __name__ == "__main__":
    main()
