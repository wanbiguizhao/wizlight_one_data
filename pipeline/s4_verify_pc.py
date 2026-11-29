# -*- coding: utf-8 -*-
"""技能4：PC 端推理验证。

对比对象
--------
* ncnn  ：真正上板前的量化模型（需要 pip install ncnn，以及技能5 产出的 param/bin）
* torch ：TorchScript 基准（需要 torch + 技能3 的 model.pt）
* surrogate：无 torch/ncnn 时的链路替代模型，只证明数据流跑通，精度无意义

指标
----
* 三个头各自的 Top-1 准确率；
* 三头全对率（joint）；
* 有效指令上的三头全对率；
* 置信度阈值 + 绑定后处理后的「可执行率 / 端到端正确率 / 负样本误触发率」。

用法：
    python pipeline/s4_verify_pc.py --backend surrogate
    python pipeline/s4_verify_pc.py --backend ncnn --param model_int8.param --bin model_int8.bin
"""

import argparse
import os

import numpy as np

import common
import config
import features
import models
import quant
import slots


def iter_samples(x):
    """统一迭代单样本 [1,T,F]；x 可以是定长 ndarray，也可以是长度不一的 list。"""
    if isinstance(x, np.ndarray):
        for i in range(x.shape[0]):
            yield x[i:i + 1]
        return
    for item in x:
        item = np.asarray(item, dtype=np.float32)
        yield item[None, ...] if item.ndim == 2 else item


def build_inputs(x, lengths=None, adaptive=True):
    """按有效帧数裁到「桶」，桶外留白不送模型。

    桶 = bucket_frames(有效帧数)，与训练/端侧完全同一套 T；
    x.npy 里 n 之后本来就是静音填充，所以直接切片就等于"补到桶"。
    adaptive=False 时保持定长（老协议，用来复现 train/serve skew）。
    """
    if not adaptive or lengths is None:
        return x
    out = []
    max_t = x.shape[2]      # [N, 1, T, F] 里的 T
    for i in range(len(x)):
        t = features.bucket_frames(min(int(lengths[i]), max_t), config.FEATURE)
        # 保持 [1,1,T,F] 四维，和各后端的输入约定一致
        out.append(np.asarray(x[i:i + 1, :, :t, :], dtype=np.float32))
    return out


# ==========================================================================
# 后端
# ==========================================================================
class SurrogateBackend:
    name = "surrogate"

    def __init__(self, **kwargs):
        self.model = models.NumpySurrogate()

    def predict_proba(self, x):
        probs = [self.model.predict_proba(item) for item in iter_samples(x)]
        return tuple(np.concatenate([p[i] for p in probs], axis=0) for i in range(3))


class TorchBackend:
    name = "torch"

    def __init__(self, model_path, device="cpu", **kwargs):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(model_path, map_location=self.device).eval()

    def predict_proba(self, x):
        probs = [[] for _ in range(3)]
        with self.torch.no_grad():
            for item in iter_samples(x):
                tensor = self.torch.from_numpy(
                    np.ascontiguousarray(item, dtype=np.float32)).to(self.device)
                outputs = self.model(tensor)
                for j, o in enumerate(outputs):
                    probs[j].append(models.softmax(o.cpu().numpy())[0])
        return tuple(np.stack(p) for p in probs)


class NcnnBackend:
    name = "ncnn"

    def __init__(self, param_path, bin_path, input_blob="in0",
                 output_blobs=("room", "action", "param"), **kwargs):
        import ncnn

        self.ncnn = ncnn
        self.input_blob = input_blob
        self.output_blobs = list(output_blobs)
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        if self.net.load_param(param_path) != 0:
            raise RuntimeError(f"ncnn 加载 param 失败: {param_path}")
        if self.net.load_model(bin_path) != 0:
            raise RuntimeError(f"ncnn 加载 bin 失败: {bin_path}")

    def predict_proba(self, x):
        probs = [[] for _ in self.output_blobs]
        for item in iter_samples(x):
            # [1,T,F] -> ncnn::Mat(w=F, h=T, c=1)，与 pnnx 的 NCHW 布局对应。
            # 这里 T 是动态的：短句只传真实帧数，顺便验证「不重新导出也能变长推理」。
            arr = np.ascontiguousarray(item[0], dtype=np.float32)
            # iter_samples 给到的是 [1,T,F] 三维（数据集是 [N,1,T,F]），而 ncnn
            # 只吃 2D 的 (T,F)。必须先把通道维压掉再构造 Mat，否则下面那句
            # 「w/h 校正」会拿 3 维数组的 shape[1]=T 去和 mat.w=F 比，条件恒真、
            # 把整句转置成 [F,T,1]，所有样本布局全错（实测单头掉到 33%）。
            while arr.ndim > 2:
                arr = arr[0]
            mat = self.ncnn.Mat(arr)
            # 校验：ncnn::Mat(w=F, h=T, c=1)，w 是频率维、h 是时间维
            if mat.w != arr.shape[1] or mat.h != arr.shape[0]:
                mat = self.ncnn.Mat(np.ascontiguousarray(arr.T))
            ex = self.net.create_extractor()
            ex.input(self.input_blob, mat)
            for j, blob in enumerate(self.output_blobs):
                ret, out = ex.extract(blob)
                if ret != 0:
                    raise RuntimeError(
                        f"ncnn 取输出失败: blob={blob}。"
                        f"请用 --output-blobs 指定 pnnx 实际输出名"
                    )
                probs[j].append(models.softmax(np.array(out).reshape(-1)))
        return tuple(np.stack(p) for p in probs)


def resolve_blobs(args, param_path):
    """输出 blob 名：CLI 显式指定 > 从 param 反读 > 默认。

    pnnx 导出的输出 blob 一般是 out0/out1/out2；写死 room/action/param 会 extract 失败。
    """
    if args.output_blobs:
        return args.output_blobs, (args.input_blob or "in0")
    detected = quant.detect_blob_names(param_path, slots.NUM_CLASSES)
    blobs = [detected["room"], detected["action"], detected["param"]]
    print(f"[info] 输出 blob 由 param 推断: {','.join(blobs)}"
          f"（来源 {detected.get('source')}）")
    if detected.get("warning"):
        print(f"[提示] {detected['warning']}")
    return blobs, (args.input_blob or detected["input"])


def detect_input_blob(param_path, fallback="in0"):
    """从 ncnn param 文本里找 Input 层，拿真实输入 blob 名。"""
    try:
        with open(param_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "Input":
                    return parts[1]
    except OSError:
        pass
    return fallback


# ==========================================================================
# 指标
# ==========================================================================
def compute_metrics(probs, y, sample_rows, thresholds, structured=None):
    preds = [p.argmax(axis=1) for p in probs]
    n = len(y)
    metrics = {
        "num_samples": n,
        "room_acc": float((preds[0] == y[:, 0]).mean()),
        "action_acc": float((preds[1] == y[:, 1]).mean()),
        "param_acc": float((preds[2] == y[:, 2]).mean()),
    }
    all_ok = np.ones(n, dtype=bool)
    for i in range(3):
        all_ok &= preds[i] == y[:, i]
    metrics["joint_acc"] = float(all_ok.mean())

    valid_mask = (
        (y[:, 0] < slots.INVALID_ROOM)
        & (y[:, 1] < slots.INVALID_ACTION)
        & (y[:, 2] < slots.INVALID_PARAM)
    )
    metrics["num_valid"] = int(valid_mask.sum())
    metrics["joint_valid_acc"] = (
        float(all_ok[valid_mask].mean()) if valid_mask.any() else 0.0
    )

    decoded = []
    binding_fixed = 0
    for i in range(n):
        d = slots.decode_result(
            probs[0][i], probs[1][i], probs[2][i],
            thresholds=thresholds, structured=structured,
        )
        binding_fixed += int(d["binding_fixed"])
        decoded.append(d)

    accepted = np.array([d["valid"] for d in decoded], dtype=bool)
    correct = np.array([
        d["valid"]
        and d["room_id"] == y[i, 0]
        and d["action_id"] == y[i, 1]
        and (d["param_id"] == y[i, 2] or (d["binding_fixed"] and y[i, 2] == 0))
        for i, d in enumerate(decoded)
    ], dtype=bool)

    metrics["accept_rate"] = float(accepted.mean())
    metrics["e2e_acc"] = float(correct.mean())
    metrics["e2e_valid_acc"] = float(correct[valid_mask].mean()) if valid_mask.any() else 0.0
    metrics["false_accept_rate"] = (
        float(accepted[~valid_mask].mean()) if (~valid_mask).any() else 0.0
    )
    metrics["false_reject_rate"] = (
        float((~accepted[valid_mask]).mean()) if valid_mask.any() else 0.0
    )
    metrics["binding_fixed"] = binding_fixed
    metrics["mean_confidence"] = float(np.mean([d["confidence"] for d in decoded]))
    metrics["thresholds"] = dict(thresholds)
    return metrics, preds, decoded


def write_predictions(path, probs, preds, decoded, y, sample_rows):
    rows = []
    for i, meta in enumerate(sample_rows):
        row = {
            "sample_id": i,
            "audio_path": meta.get("audio_path", ""),
            "text": meta.get("text", ""),
            "is_negative": meta.get("is_negative", "0"),
            "true_room": int(y[i, 0]),
            "true_action": int(y[i, 1]),
            "true_param": int(y[i, 2]),
            "pred_room": int(preds[0][i]),
            "pred_action": int(preds[1][i]),
            "pred_param": int(preds[2][i]),
            "room_conf": f"{probs[0][i].max():.4f}",
            "action_conf": f"{probs[1][i].max():.4f}",
            "param_conf": f"{probs[2][i].max():.4f}",
            "accepted": int(decoded[i]["valid"]),
            "reason": decoded[i]["reason"],
            "binding_fixed": int(decoded[i]["binding_fixed"]),
        }
        rows.append(row)
    common.write_csv(path, rows)


# ==========================================================================
# 主流程
# ==========================================================================
def build_backend(args):
    if args.backend in ("auto", "ncnn"):
        param = args.param or os.path.join(args.model_dir, "model.ncnn.param")
        binary = args.bin or os.path.join(args.model_dir, "model.ncnn.bin")
        if common.has_module("ncnn") and os.path.exists(param) and os.path.exists(binary):
            out_blobs, in_blob = resolve_blobs(args, param)
            return NcnnBackend(
                param, binary,
                input_blob=in_blob,
                output_blobs=out_blobs,
            )
        if args.backend == "ncnn":
            raise SystemExit(
                "ncnn 后端不可用：需要 pip install ncnn，且存在 "
                f"{param} / {binary}"
            )

    if args.backend in ("auto", "torch"):
        model_path = args.torch_model or os.path.join(args.model_dir, "model.pt")
        if common.has_module("torch") and os.path.exists(model_path):
            return TorchBackend(model_path, device=args.device)
        if args.backend == "torch":
            raise SystemExit(
                f"torch 后端不可用：需要 torch + {model_path}"
            )

    return SurrogateBackend()


def run(args):
    data_dir = os.path.abspath(args.data_dir)
    out_dir = common.ensure_dir(os.path.abspath(args.out))

    x_path = os.path.join(data_dir, f"{args.split}_x.npy")
    y_path = os.path.join(data_dir, f"{args.split}_y.npy")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        raise SystemExit(
            f"缺少 {args.split} 数据: {x_path}\n先运行技能2: "
            f"python pipeline/s2_build_dataset.py"
        )
    x = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)
    len_path = os.path.join(data_dir, f"{args.split}_len.npy")
    lengths = np.load(len_path) if os.path.exists(len_path) else None
    sample_path = os.path.join(data_dir, f"{args.split}_samples.csv")
    sample_rows = common.read_csv(sample_path) if os.path.exists(sample_path) else [
        {"audio_path": "", "text": "", "is_negative": "0"} for _ in range(len(y))
    ]
    if len(sample_rows) != len(y):
        raise SystemExit(f"{sample_path} 行数 {len(sample_rows)} 与标签 {len(y)} 不一致")

    if args.limit > 0 and len(x) > args.limit:
        idx = np.linspace(0, len(x) - 1, args.limit).astype(int)
        x, y = x[idx], y[idx]
        if lengths is not None:
            lengths = lengths[idx]
        sample_rows = [sample_rows[i] for i in idx]

    if args.exclude_truncated and lengths is not None:
        keep = np.where(lengths < int(x.shape[2]))[0]
        dropped = len(lengths) - len(keep)
        x, y = x[keep], y[keep]
        lengths = lengths[keep]
        sample_rows = [sample_rows[i] for i in keep]
        print(f"[info] 剔除满窗样本 {dropped} 条（>= {int(x.shape[2])} 帧），"
              f"只剩可部署口径 {len(keep)} 条")

    backend = build_backend(args)
    thresholds = {
        "room": args.thr_room,
        "action": args.thr_action,
        "param": args.thr_param,
    }
    structured = bool(config.DECODE.get("structured", True)) and not args.no_structured
    adaptive = not args.fixed_length and lengths is not None

    common.banner(
        f"技能4 PC 端验证 | backend={backend.name} | split={args.split} | "
        f"样本 {len(x)} | 阈值 {thresholds} | "
        f"{'变长（按 32 帧桶对齐）' if adaptive else '定长 ' + str(x.shape[2]) + ' 帧（老协议）'} | "
        f"结构化解码 {'开' if structured else '关'}"
    )
    if backend.name == "surrogate":
        print("[警告] 当前使用 surrogate 替代模型：只能验证数据流/指标计算，")
        print("       准确率没有参考价值。装好 torch 或 ncnn 后 --backend auto 会自动切换。")

    inputs = build_inputs(np.asarray(x, dtype=np.float32), lengths, adaptive)
    if adaptive:
        avg_t = float(np.mean([t.shape[-2] for t in inputs]))   # [1,1,T,F] -> T
        full_macs = quant.estimate_macs()
        avg_macs = quant.estimate_macs(frames=int(round(avg_t)))
        print(f"[info] 变长推理（按桶）：平均 {avg_t:.0f} 帧（{avg_t / 100:.2f} s），"
              f"等效 {avg_macs / 1e6:.2f} M MAC vs 满窗 {full_macs / 1e6:.2f} M "
              f"（省 {1 - avg_macs / max(full_macs, 1):.1%}）")

    probs = backend.predict_proba(inputs)
    for i, p in enumerate(probs):
        if p.shape != (len(y), slots.NUM_CLASSES[i]):
            raise SystemExit(f"输出 {i} 形状异常: {p.shape}")

    metrics, preds, decoded = compute_metrics(
        probs, y, sample_rows, thresholds, structured=structured)

    if args.thr_sweep:
        # 量化后概率分布会整体平移，拿 fp32 定的阈值去筛 int8 输出必然错位。
        # 同一份概率扫一遍门槛，就能看出该把阈值挪到哪里。
        seq = [float(v) for v in args.thr_sweep.split(",") if v.strip()]
        common.banner("阈值扫描（同一份概率，不重跑推理）")
        print(f"  {'thr':>5} {'指令接受率':>10} {'三头全对':>8} {'端到端':>7} {'误触发':>7}")
        for thr in seq:
            m, _, _ = compute_metrics(
                probs, y, sample_rows,
                {"room": thr, "action": thr, "param": thr}, structured=structured)
            # 只算真指令（分母不含负样本），否则负样本全被拒会把接受率压得很低
            cmd_accept = 1.0 - m["false_reject_rate"]
            print(f"  {thr:5.2f} {cmd_accept:9.1%} "
                  f"{m['joint_valid_acc']:7.1%} {m['e2e_valid_acc']:6.1%} "
                  f"{m['false_accept_rate']:6.1%}")
        metrics["thr_sweep"] = seq
    metrics["backend"] = backend.name
    metrics["split"] = args.split
    metrics["data_dir"] = data_dir
    metrics["model_dir"] = os.path.abspath(args.model_dir)
    metrics["length_mode"] = (
        ("bucketed" if int(config.FEATURE.get("length_bucket", 1) or 1) > 1 else "variable")
        if adaptive else "fixed"
    )
    metrics["length_bucket"] = int(config.FEATURE.get("length_bucket", 1) or 1)
    metrics["structured_decode"] = structured
    if adaptive:
        metrics["avg_frames"] = round(avg_t, 1)
        metrics["avg_macs"] = int(avg_macs)
        metrics["full_macs"] = int(full_macs)
    common.write_json(os.path.join(out_dir, "metrics.json"), metrics)

    pred_rows_path = os.path.join(out_dir, "predictions.csv")
    write_predictions(pred_rows_path, probs, preds, decoded, y, sample_rows)
    errors = []
    for row in common.read_csv(pred_rows_path):
        if (
            row["true_room"] != row["pred_room"]
            or row["true_action"] != row["pred_action"]
            or row["true_param"] != row["pred_param"]
        ):
            errors.append(row)
    if errors:
        common.write_csv(os.path.join(out_dir, "errors.csv"), errors)

    # 可选：与 Torch 基准逐样本比对（只有两边都可用时）
    diff = None
    if backend.name == "ncnn" and common.has_module("torch"):
        try:
            torch_probs = TorchBackend(
                os.path.join(args.model_dir, "model.pt"), device="cpu",
            ).predict_proba(inputs)
            diff = float(max(
                np.abs(probs[i] - torch_probs[i]).max() for i in range(3)
            ))
            baseline_metrics, _, _ = compute_metrics(
                torch_probs, y, sample_rows, thresholds, structured=structured,
            )
            metrics["torch_reference"] = baseline_metrics
            metrics["quant_acc_drop"] = (
                baseline_metrics["joint_acc"] - metrics["joint_acc"]
            )
            metrics["torch_max_abs_diff"] = diff
            common.write_json(os.path.join(out_dir, "metrics.json"), metrics)
        except Exception as exc:
            print(f"[提示] 与 torch 基准对比失败（可忽略）: {exc}")

    lines = [
        f"# 技能4 PC 端验证报告（{backend.name}）",
        "",
        f"- 数据：`{data_dir}` / split=`{args.split}` / {metrics['num_samples']} 条",
        f"- 后端：`{backend.name}`",
        f"- 输入长度：{'按 32 帧桶对齐（bucket(有效帧数)）' if adaptive else f'定长 {x.shape[2]} 帧（句尾静音填充）'}"
        + (f"，平均 {avg_t:.0f} 帧" if adaptive else ""),
        f"- 解码：{'结构化解码（参数限制在动作允许的子集内）' if structured else '普通 argmax + 绑定修正'}",
        f"- 阈值：房间 {thresholds['room']:.2f} / 动作 {thresholds['action']:.2f} / "
        f"参数 {thresholds['param']:.2f}",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 房间 Top-1 | {metrics['room_acc']:.2%} |",
        f"| 动作 Top-1 | {metrics['action_acc']:.2%} |",
        f"| 参数 Top-1 | {metrics['param_acc']:.2%} |",
        f"| 三头全对 | {metrics['joint_acc']:.2%} |",
        f"| 有效指令三头全对 | {metrics['joint_valid_acc']:.2%} |",
        f"| 指令可执行率 | {metrics['accept_rate']:.2%} |",
        f"| 端到端正确率（全部样本，含负样本） | {metrics['e2e_acc']:.2%} |",
        f"| 端到端正确率（仅有效指令） | {metrics['e2e_valid_acc']:.2%} |",
        f"| 负样本误触发率 | {metrics['false_accept_rate']:.2%} |",
        f"| 有效指令误拒率 | {metrics['false_reject_rate']:.2%} |",
        f"| 绑定后处理修正数 | {metrics['binding_fixed']} |",
    ]
    if diff is not None:
        lines.append(f"| 与 Torch 最大概率差 | {diff:.6f} |")
        if "quant_acc_drop" in metrics:
            lines.append(f"| 量化后三头全对率下降 | {metrics['quant_acc_drop']:+.2%} |")
    if backend.name == "surrogate":
        lines += ["", "> ⚠️ surrogate 替代模型的准确率无参考价值，仅用于确认链路可运行。"]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    common.banner("技能4 验证结果")
    print(f"  房间/动作/参数 Top-1 : {metrics['room_acc']:.2%} / "
          f"{metrics['action_acc']:.2%} / {metrics['param_acc']:.2%}")
    print(f"  三头全对 / 有效指令 : {metrics['joint_acc']:.2%} / "
          f"{metrics['joint_valid_acc']:.2%}")
    print(f"  端到端正确率（有效）: {metrics['e2e_valid_acc']:.2%}"
          f"（全部含负样本 {metrics['e2e_acc']:.2%}）")
    print(f"  负样本误触发率      : {metrics['false_accept_rate']:.2%}")
    if diff is not None:
        print(f"  与 Torch 最大概率差 : {diff:.6f}")
    print(f"  错误样例            : {len(errors)} 条 -> "
          f"{os.path.join(out_dir, 'errors.csv') if errors else '无'}")
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="技能4：PC 端模型推理验证")
    p.add_argument("--data-dir", default=config.S2_OUT)
    p.add_argument("--model-dir", default=config.S3_OUT)
    p.add_argument("--out", default=config.S4_OUT)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--backend", default="auto", choices=["auto", "ncnn", "torch", "surrogate"])
    p.add_argument("--param", default="", help="ncnn .param 路径")
    p.add_argument("--bin", default="", help="ncnn .bin 路径")
    p.add_argument("--torch-model", default="", help="TorchScript .pt 路径")
    p.add_argument("--input-blob", default="", help="留空则从 param 反读（默认 in0）")
    p.add_argument("--output-blobs", "--out-blobs", dest="output_blobs", default="",
                   help="ncnn 三个输出 blob 名，逗号分隔；留空则从 param 反读")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--thr-room", type=float, default=config.THRESHOLDS["room"])
    p.add_argument("--thr-action", type=float, default=config.THRESHOLDS["action"])
    p.add_argument("--thr-param", type=float, default=config.THRESHOLDS["param"])
    p.add_argument("--thr-sweep", default="",
                   help="逗号分隔的阈值列表，用同一份概率扫一遍（如 0.30,0.35,0.40,0.45,0.55）")
    p.add_argument("--fixed-length", action="store_true",
                   help="回退到定长窗口推理（用于和变长结果对拍）")
    p.add_argument("--exclude-truncated", action="store_true",
                   help="剔除有效帧 >= max_frames 的满窗样本（句尾被截断，标签不可信）")
    p.add_argument("--no-structured", action="store_true",
                   help="关闭结构化解码，回到普通 argmax + 绑定修正")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    raw = [b.strip() for b in args.output_blobs.split(",") if b.strip()]
    if raw and len(raw) != 3:
        raise SystemExit("--output-blobs 必须是三个 blob 名（或直接留空自动反读）")
    args.output_blobs = raw
    return run(args)


if __name__ == "__main__":
    import sys
    sys.exit(main())
