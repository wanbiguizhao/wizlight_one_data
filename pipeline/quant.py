# -*- coding: utf-8 -*-
"""技能5 的纯 Python 部分：资源估算、校准数据导出、ESP32 头文件生成。

这里不依赖 ncnn / pnnx 工具链，保证在只有 numpy 的机器上也能产出
可编译的 C 头文件、量化校准样本和一份诚实的资源预算报告；
真正的 pnnx 转换与 ncnn2int8 量化由 s5_quant_deploy.py 在工具存在时执行。
"""

import os
import shutil

import numpy as np

import common
import config
import slots


# ==========================================================================
# 资源估算
# ==========================================================================
def _conv_out(size, kernel, stride, padding=1):
    """Conv2d 输出边长（floor 模式，与 torch/ncnn 一致）。"""
    return (size + 2 * padding - kernel) // stride + 1


def _block_shapes(cfg, frames):
    """按 stem / 三个可分离块的 stride 逐层推 (H, W)。"""
    c1, c2, c3, c4 = cfg["channels"]
    st, sf = cfg.get("stem_stride", (1, 1))
    if isinstance(st, int):
        st, sf = st, st
    h = _conv_out(frames, 3, st, 1)
    w = _conv_out(config.FEATURE["n_mels"], 3, sf, 1)
    out = [("stem", c1, h, w)]
    for i, (cin, cout) in enumerate(((c1, c2), (c2, c3), (c3, c4))):
        stride = cfg.get("block_strides", ((2, 2), (2, 2), (2, 2)))[i]
        if isinstance(stride, int):
            stride = (stride, stride)
        h = _conv_out(h, 3, int(stride[0]), 1)
        w = _conv_out(w, 3, int(stride[1]), 1)
        out.append((f"block{i + 1}", cout, h, w))
    return out


def activation_shapes(cfg=None, frames=None):
    """返回每层输出元素数（单样本），用于峰值内存估算。"""
    cfg = cfg or config.MODEL
    frames = int(frames or config.FEATURE["max_frames"])
    f = config.FEATURE["n_mels"]
    shapes = {"input": (1, frames, f)}
    for name, c, h, w in _block_shapes(cfg, frames):
        shapes[name] = (c, h, w)
    shapes["embed"] = (config.pool_feature_dim(), 1)
    return {k: int(np.prod(v)) for k, v in shapes.items()}


def estimate_macs(cfg=None, frames=None):
    """粗略 MACs（乘加）计数，用于判断端侧算力是否够。

    frames 缺省按窗口上限算（最坏情况）；传实际帧数可估算变长推理的典型开销。
    """
    cfg = cfg or config.MODEL
    frames = int(frames or config.FEATURE["max_frames"])
    f = config.FEATURE["n_mels"]
    c1 = cfg["channels"][0]

    st, sf = cfg.get("stem_stride", (1, 1))
    if isinstance(st, int):
        st, sf = st, st
    stem_h = _conv_out(frames, 3, st, 1)
    stem_w = _conv_out(f, 3, sf, 1)
    macs = c1 * 1 * 9 * stem_h * stem_w

    layers = _block_shapes(cfg, frames)
    for i in range(1, len(layers)):
        cin = layers[i - 1][1]
        cout, h, w = layers[i][1], layers[i][2], layers[i][3]
        macs += cin * 9 * h * w              # depthwise 3x3
        macs += cin * cout * h * w           # pointwise 1x1
    macs += config.pool_feature_dim() * cfg["embed_dim"]     # 池化后的 embed
    macs += cfg["embed_dim"] * sum(slots.NUM_CLASSES)        # 三个头
    return int(macs)


def estimate_sizes(param_count, cfg=None, esp=None):
    cfg = cfg or config.MODEL
    esp = esp or config.ESP32
    acts = activation_shapes(cfg)
    peak = max(acts.values())
    peak_layer = max(acts, key=acts.get)

    int8_weights = int(param_count * 1.05) + 2048     # 权重 + 每通道 scale/zero_point 余量
    fp32_weights = int(param_count * 4)
    param_text = 8192
    peak_f32 = peak * 4
    peak_i8 = peak
    arena = int(peak_i8 * 2.2 + peak_f32 * 0.25)      # lightmode 双缓冲 + im2col 余量

    return {
        "param_count": int(param_count),
        "int8_weights_bytes": int8_weights,
        "fp32_weights_bytes": fp32_weights,
        "param_text_bytes": param_text,
        "peak_activation_layer": peak_layer,
        "peak_activation_elems": int(peak),
        "peak_activation_f32_bytes": int(peak_f32),
        "peak_activation_i8_bytes": int(peak_i8),
        "psram_arena_estimate_bytes": int(arena),
        "macs": estimate_macs(cfg),                     # 满窗（max_frames）的峰值
        "macs_at_typical": estimate_macs(cfg, 230),     # 测试集有效帧 P50=230
        "macs_at_short": estimate_macs(cfg, 150),       # 1.5 s 短句
        "macs_per_frame": int(estimate_macs(cfg) / max(int(config.FEATURE["max_frames"]), 1)),
        "flash_budget_bytes": esp["flash_bytes"],
        "psram_budget_bytes": esp["psram_bytes"],
        "sram_budget_bytes": esp["sram_bytes"],
        "task_stack_bytes": esp["task_stack_bytes"],
        "static_input_buffer_bytes": config.FEATURE["max_frames"] * config.FEATURE["n_mels"] * 4,
    }


def budget_checks(sizes):
    checks = []

    def add(name, used, budget, ok_text):
        ok = used <= budget
        checks.append({
            "name": name, "used": int(used), "budget": int(budget), "ok": bool(ok),
            "detail": ok_text,
        })

    add("权重（Flash）", sizes["int8_weights_bytes"] + sizes["param_text_bytes"],
        sizes["flash_budget_bytes"], "int8 模型 + param 文本")
    add("PSRAM 推理 arena", sizes["psram_arena_estimate_bytes"],
        sizes["psram_budget_bytes"], "lightmode 估算，含双缓冲余量")
    add("SRAM 静态占用", sizes["static_input_buffer_bytes"] + sizes["task_stack_bytes"],
        sizes["sram_budget_bytes"], "输入缓冲 + 建议任务栈")
    return checks


# ==========================================================================
# 校准集
# ==========================================================================
def export_calibration(data_dir, out_dir, limit=0):
    """把 calib_x.npy 拆成每样本一个文件，同时导出：
      - calib/*.bin        float32 raw bin + calib_list.txt（原始格式，便于复算）
      - calib_npy/*.npy    npy + npy_list.txt（供 ncnn2table 的 npy 模式使用）
    """
    calib_path = os.path.join(data_dir, "calib_x.npy")
    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"缺少校准集: {calib_path}")

    calib = np.load(calib_path)
    if calib.ndim != 4:
        raise ValueError(f"calib_x.npy 形状异常: {calib.shape}")
    if limit > 0:
        calib = calib[:limit]

    # ---------- 1. 原始 float32 raw bin ----------
    calib_dir = common.ensure_dir(os.path.join(out_dir, "calib"))
    bin_entries = []
    for i in range(len(calib)):
        rel = f"calib/calib_{i:04d}.bin"
        path = os.path.join(out_dir, rel.replace("/", os.sep))
        np.ascontiguousarray(calib[i], dtype="<f4").tofile(path)
        bin_entries.append(rel)

    with open(os.path.join(out_dir, "calib_list.txt"),
              "w", encoding="utf-8", newline="\n") as f:
        for rel in bin_entries:
            f.write(rel + "\n")

    # ---------- 2. npy 版本（供 ncnn2table 使用） ----------
    # calib[i] 形状为 [C, T, F]，即 [1, T, F]，不含 batch 维度，
    # 正好对应模型的输入张量形状，ncnn2table 直接读取即可。
    npy_dir = common.ensure_dir(os.path.join(out_dir, "calib_npy"))
    npy_entries = []
    for i in range(len(calib)):
        rel = f"calib_npy/calib_{i:04d}.npy"
        path = os.path.join(out_dir, rel.replace("/", os.sep))
        np.save(path, np.ascontiguousarray(calib[i], dtype=np.float32))
        npy_entries.append(rel)

    with open(os.path.join(out_dir, "npy_list.txt"),
              "w", encoding="utf-8", newline="\n") as f:
        for rel in npy_entries:
            f.write(rel + "\n")

    # ---------- 3. 元信息 ----------
    common.write_json(os.path.join(out_dir, "calib_meta.json"), {
        "count": len(bin_entries),
        "shape": list(calib.shape),               # [N, C, T, F]
        "per_sample_shape": list(calib.shape[1:]),# [C, T, F]
        "dtype": "float32 little-endian",
        "layout": "[N, C, T, F]；每样本导出为 [C, T, F]",
        "bin_list": "calib_list.txt",
        "npy_list": "npy_list.txt",
        "note": "calib/*.bin 为原始 float32 扁平数据，供复算；"
                "calib_npy/*.npy 保留 [C,T,F] 形状，供 ncnn2table 的 npy 模式读取。"
                "ncnn2table 调用时 shape 建议先试 [C,T,F]（即 [1,T,F]），"
                "若报维度不匹配再尝试 [T,F,C] 或 [T,F]。",
    })
    return len(bin_entries)


def export_calibration_npy(data_dir, out_dir, limit=0):
    """导出 .npy 校准集，供 ncnn2table 的 npy 模式使用。"""
    calib = np.load(os.path.join(data_dir, "calib_x.npy"))
    if limit > 0:
        calib = calib[:limit]

    calib_dir = common.ensure_dir(os.path.join(out_dir, "calib_npy"))
    entries = []
    for i in range(len(calib)):
        # calib[i] 形状应为 [1, T, F]（去掉批次维度）
        # 如果原 calib 是 [N,1,T,F]，这里 calib[i] 就是 [1,T,F]
        npy_path = os.path.join(calib_dir, f"calib_{i:04d}.npy")
        np.save(npy_path, np.ascontiguousarray(calib[i], dtype=np.float32))
        entries.append(f"calib_npy/calib_{i:04d}.npy")

    with open(os.path.join(out_dir, "npy_list.txt"), "w", newline="\n") as f:
        for rel in entries:
            f.write(rel + "\n")
    return len(entries)
# ==========================================================================
# ncnn param 解析 / 输出 blob 名推断
# ==========================================================================
def parse_param_layers(param_path):
    """解析 ncnn .param：返回 (layers, input_blob)。

    layers: [{"type","name","bottoms","tops","params"}]，params 的键是 int（"0=" → 0）。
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
        params = {}
        for item in parts[4 + nb + nt:]:
            if "=" in item:
                k, v = item.split("=", 1)
                try:
                    params[int(k)] = int(v)
                except ValueError:
                    params[k] = v
        if ltype == "Input" and tops:
            input_blob = tops[0]
        layers.append({"type": ltype, "name": lname,
                       "bottoms": bottoms, "tops": tops, "params": params})
    return layers, input_blob


def detect_blob_names(param_path, num_classes=None,
                      keys=("room", "action", "param"), fallback_input="in0"):
    """从 param 反读输入/输出 blob 名。

    pnnx 导出的输出 blob 通常叫 out0/out1/out2，而不是模型里的 room/action/param；
    写死会直接导致端侧 ex.extract() 返回非 0。这里按「终端 blob 的类数」匹配：
    三个头的类数一般互不相同（本例 6/5/7），因此能唯一确定映射。
    """
    num_classes = tuple(num_classes or slots.NUM_CLASSES)
    names = {"input": fallback_input, "source": "fallback", "warning": ""}
    for k in keys:
        names[k] = k

    try:
        layers, input_blob = parse_param_layers(param_path)
    except (OSError, ValueError) as exc:
        names["warning"] = f"param 解析失败：{exc}"
        return names

    if input_blob:
        names["input"] = input_blob

    used = set()
    for layer in layers:
        used.update(layer["bottoms"])

    terminals = []
    for layer in layers:
        if layer["type"] == "Input":
            continue
        for top in layer["tops"]:
            if top in used:
                continue
            terminals.append({"blob": top, "type": layer["type"],
                              "size": layer["params"].get(0)})

    if len(terminals) != len(keys):
        names["warning"] = f"终端 blob 数 {len(terminals)} ≠ {len(keys)}，按顺序兜底"
        for k, t in zip(keys, terminals):
            names[k] = t["blob"]
        names["source"] = "order"
        names["sizes"] = [t["size"] for t in terminals]
        return names

    sizes = [t["size"] for t in terminals]
    names["sizes"] = sizes
    if len(set(num_classes)) == len(keys) and sorted(sizes) == sorted(num_classes):
        for k, cnt in zip(keys, num_classes):
            names[k] = next(t["blob"] for t in terminals if t["size"] == cnt)
        names["source"] = "param"
        return names

    for k, t in zip(keys, terminals):
        names[k] = t["blob"]
    names["source"] = "order"
    names["warning"] = f"终端 blob 类数 {sizes} 与 {list(num_classes)} 对不上，按顺序兜底"
    return names


# ==========================================================================
# ESP32 头文件
# ==========================================================================
def _c_escape(text):
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def write_model_info(path, blob_names, sizes, thresholds=None, enable_esp_nn=1):
    thresholds = thresholds or config.THRESHOLDS
    text = f"""/* 自动生成：pipeline/s5_quant_deploy.py
 * 模型/输入/阈值/资源信息。请勿手改，改配置后重新生成。
 */
#ifndef VC_MODEL_INFO_H
#define VC_MODEL_INFO_H

#include <stdint.h>

#define VC_INPUT_C   {config.input_shape()[0]}
#define VC_INPUT_T   {config.input_shape()[1]}   /* 窗口上限，推理按有效帧动态传入 */
#define VC_INPUT_F   {config.input_shape()[2]}
#define VC_INPUT_BUCKET {int(config.FEATURE.get('length_bucket', 1) or 1)}  /* 前端把帧数补到该粒度的整数倍 */

#define VC_DECODE_STRUCTURED {1 if config.DECODE.get('structured', True) else 0}  /* 参数头是否在合法子集内解码 */
#define VC_MODEL_ARCH "{_c_escape(config.MODEL.get('arch', 'unknown'))}"

#define VC_NUM_ROOMS      {slots.NUM_CLASSES[0]}
#define VC_NUM_ACTIONS    {slots.NUM_CLASSES[1]}
#define VC_NUM_PARAMS     {slots.NUM_CLASSES[2]}
#define VC_INVALID_ROOM   {slots.INVALID_ROOM}
#define VC_INVALID_ACTION {slots.INVALID_ACTION}
#define VC_INVALID_PARAM  {slots.INVALID_PARAM}

#define VC_THRESHOLD_ROOM   {float(thresholds['room']):.6f}f
#define VC_THRESHOLD_ACTION {float(thresholds['action']):.6f}f
#define VC_THRESHOLD_PARAM  {float(thresholds['param']):.6f}f

#define VC_ENABLE_ESP_NN {int(enable_esp_nn)}

#define VC_INPUT_BLOB "{_c_escape(blob_names['input'])}"
#define VC_BLOB_ROOM  "{_c_escape(blob_names['room'])}"
#define VC_BLOB_ACTION "{_c_escape(blob_names['action'])}"
#define VC_BLOB_PARAM "{_c_escape(blob_names['param'])}"

#define VC_MODEL_PARAMS          {sizes['param_count']}
#define VC_MODEL_INT8_BYTES      {sizes['int8_weights_bytes']}
#define VC_MODEL_FP32_BYTES      {sizes['fp32_weights_bytes']}
#define VC_ACTIVATION_PEAK_BYTES {sizes['peak_activation_f32_bytes']}
#define VC_PSRAM_ARENA_BYTES     {sizes['psram_arena_estimate_bytes']}
#define VC_TASK_STACK_BYTES      {sizes['task_stack_bytes']}

#endif /* VC_MODEL_INFO_H */
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def write_labels_header(path):
    def arr(name, values):
        body = ",\n".join(f'    "{_c_escape(v)}"' for v in values)
        return f"static const char *const {name}[{len(values)}] = {{\n{body}\n}};"

    bind_rows = []
    for action_id in range(slots.NUM_CLASSES[1]):
        row = []
        for param_id in range(slots.NUM_CLASSES[2]):
            allowed = (
                action_id < len(slots.ACTIONS)
                and param_id < len(slots.PARAMS)
                and slots.is_binding_valid(action_id, param_id)
            )
            row.append("1" if allowed else "0")
        bind_rows.append("    { " + ", ".join(row) + " },")

    text = f"""/* 自动生成：pipeline/s5_quant_deploy.py
 * 类别中文名 + 动作-参数绑定矩阵。请勿手改。
 */
#ifndef VC_CMD_LABELS_H
#define VC_CMD_LABELS_H

#include <stdint.h>

#include "model_info.h"

{arr('vc_room_labels', slots.ROOM_TEXT_BY_ID + ['无效指令'])}
{arr('vc_action_labels', slots.ACTION_TEXT_BY_ID + ['无效指令'])}
{arr('vc_param_labels', slots.PARAM_TEXT_BY_ID + ['无效指令'])}

/* [action][param]，1 表示该组合合法；最后一行/列对应 INVALID */
static const uint8_t vc_bind_allowed[VC_NUM_ACTIONS][VC_NUM_PARAMS] = {{
{chr(10).join(bind_rows)}
}};

#endif /* VC_CMD_LABELS_H */
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def copy_esp32_sources(out_esp32_dir):
    src = config.ESP32_SRC_DIR
    os.makedirs(out_esp32_dir, exist_ok=True)
    for name in ("cmd_model.h", "cmd_model.cpp", "CMakeLists.txt", "README.md"):
        shutil.copy2(os.path.join(src, name), os.path.join(out_esp32_dir, name))
    return out_esp32_dir


# ==========================================================================
# 生成命令脚本
# ==========================================================================
def write_quant_scripts(out_dir, blob_names, table_name="model.table", verify_script=None):
    c, t, f = config.input_shape()
    nchw = f"[1,{c},{t},{f}]"
    pnnx_cmd = f"pnnx model.pt inputshape={nchw}"
    gen_table_py = os.path.join(config.BASE_DIR, "gen_table.py").replace("\\", "/")
    gen_table_cmd = f'python "{gen_table_py}" --dir . --out {table_name}'
    int8_cmd = (
        f"ncnn2int8 model.ncnn.param model.ncnn.bin model_int8.param model_int8.bin {table_name}"
    )
    verify_script = verify_script or os.path.join(config.BASE_DIR, "s4_verify_pc.py")
    verify_script = verify_script.replace("\\", "/")
    txt = f"""# 技能5 量化命令（在 s5_deploy 目录下执行）
# 前置：pnnx（或下载预编译包）、ncnn 的 ncnn2int8；生成表用本仓库的 gen_table.py

1) TorchScript -> ncnn
{pnnx_cmd}

2) 生成 {table_name}（用 fp32 模型实测每层激活范围）
{gen_table_cmd}
# 不建议再用 ncnn2table：它的 imagelist/npy 流程是给图像输入设计的，
# float fbank 会算出偏小 3~5 倍的激活 scale，int8 中间层被截断，掉点严重。

3) int8 量化（确认 {table_name} 存在后再执行）
{int8_cmd}

4) 验证（输出 blob 名会自动从 param 反读）
python "{verify_script}" --backend ncnn --split test
"""
    with open(os.path.join(out_dir, "quant_commands.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)

    with open(os.path.join(out_dir, "quant_commands.ps1"), "w",
              encoding="utf-8-sig", newline="\r\n") as f:
        f.write(f"""$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "[1/3] TorchScript -> ncnn"
{pnnx_cmd}

Write-Host "[2/3] 生成量化表（实测激活范围）"
{gen_table_cmd}
if (-not (Test-Path "{table_name}")) {{
    Write-Host "缺少 {table_name}：gen_table 未执行成功。"
    exit 1
}}

Write-Host "[3/3] int8 量化"
{int8_cmd}
Write-Host "量化完成，用 python '{verify_script}' --backend ncnn --split test 验证"
""")
    return txt

