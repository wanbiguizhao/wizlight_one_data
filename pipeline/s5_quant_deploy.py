# -*- coding: utf-8 -*-
"""技能5：模型量化与 ESP32 部署产物生成。

做的事情
--------
1. 复制 TorchScript / 权重 / model_meta；
2. 拆出 int8 量化校准集（float32 raw bin + 清单）；
3. 估算权重大小、峰值激活、PSRAM arena、MACs，并对照 ESP32-S3 预算；
4. 生成 ESP32 端 `model_info.h` / `cmd_labels.h`，复制 C 接口与 IDF 组件；
5. 生成 pnnx / ncnn2table / ncnn2int8 的可执行命令脚本；
6. 如果本机装了 pnnx / ncnn2int8 且存在 .table，就真的执行转换与量化。

没有 torch/pnnx/ncnn 时不会假装成功：产物照常生成，报告里明确标
「未执行量化」，模型文件留空等你在有工具链的机器上补。
"""

import argparse
import json
import os
import shutil
import subprocess
import time

import common
import config
import models
import quant
import slots


# ==========================================================================
# 工具
# ==========================================================================
def find_tool(explicit, name):
    """按 --参数 > PATH > 仓库 tool/ 目录（pnnx/ncnn 预编译包解压在里面）找可执行文件。

    一律返回**绝对路径**：run_cmd 会把 cwd 切到产物目录，此时命令行里传来的
    `../tool/pnnx/...` 这类相对路径会指向别处，子进程直接 FileNotFoundError，
    表现成「pnnx failed」但看不到原因（踩过）。
    """
    if explicit:
        return os.path.abspath(explicit) if os.path.exists(explicit) else None
    found = shutil.which(name)
    if found:
        return os.path.abspath(found)
    tool_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tool")
    if not os.path.isdir(tool_root):
        return None
    exts = ("", ".exe")
    for entry in sorted(os.listdir(tool_root)):
        d = os.path.join(tool_root, entry)
        if not os.path.isdir(d):
            continue
        for sub in ("", "bin", "x64", os.path.join("x64", "bin")):
            for ext in exts:
                cand = os.path.join(d, sub, name + ext)
                if os.path.isfile(cand):
                    return cand
    return None


def run_cmd(cmd, cwd, timeout=1800):
    print(f"  $ {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout_tail": (proc.stdout or "")[-2000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
        }
    except Exception as exc:
        return {"cmd": cmd, "returncode": -1, "stderr_tail": str(exc)}


def table_has_weights(table_path):
    """表里必须有 "<layer>_param_0" 权重行；只剩激活行时 ncnn2int8 会一层都不量化。"""
    try:
        with open(table_path, "r", encoding="utf-8", errors="ignore") as f:
            return any(line.split(" ", 1)[0].endswith("_param_0")
                       for line in f if line.strip())
    except OSError:
        return False


def int8_shrink_ratio(int8_bin, fp32_bin):
    """int8 的 bin 相对输入 bin 的体积比。权重真被量化时每权重 1 字节，
    fp32 输入应缩到 1/4 左右、fp16 输入 1/2 左右；比值接近 1 说明没量化。"""
    try:
        a = os.path.getsize(int8_bin)
        b = os.path.getsize(fp32_bin)
    except OSError:
        return 0.0, False
    if b <= 0:
        return 0.0, False
    ratio = a / b
    return ratio, ratio < 0.75


def fail_reason(result, label):
    """把子进程的失败原因写进 reason 并立刻打到终端。

    run_cmd 已经捕获了 stdout/stderr，但报告里「说明」列只读 reason；
    失败时不填 reason，终端就只剩一个 [failed]，报错原文彻底丢失（踩过）。
    """
    raw = (result.get("stderr_tail") or result.get("stdout_tail") or "").strip()
    line = raw.splitlines()[-1] if raw else "无输出"
    reason = f"退出码 {result.get('returncode')}: {line}"[:300]
    print(f"  [{label} 报错] {reason}")
    return reason


def copy_optional(src, dst):
    if os.path.exists(src):
        shutil.copy2(src, dst)
        return True
    return False


def resolve_blob_names(args, param_path):
    """blob 名优先级：CLI 显式指定 > 从 param 反读 > 兜底默认。

    pnnx 导出的输出 blob 通常叫 out0/out1/out2，写死 room/action/param 会让端侧
    ex.extract() 直接失败，所以只要有 param 就一定反读。
    """
    if args.output_blobs:
        return {
            "input": args.input_blob or "in0",
            "room": args.output_blobs[0],
            "action": args.output_blobs[1],
            "param": args.output_blobs[2],
            "source": "cli",
        }
    if os.path.exists(param_path):
        return quant.detect_blob_names(param_path, slots.NUM_CLASSES)
    return {
        "input": args.input_blob or "in0",
        "room": "room", "action": "action", "param": "param",
        "source": "fallback",
        "warning": "还没有 model.ncnn.param，blob 名先按默认写；pnnx 跑完后会自动校正。",
    }


# ==========================================================================
# 主流程
# ==========================================================================
def run(args):
    t0 = time.time()
    model_dir = os.path.abspath(args.model_dir)
    data_dir = os.path.abspath(args.data_dir)
    out_dir = common.ensure_dir(os.path.abspath(args.out))
    esp32_dir = common.ensure_dir(os.path.join(out_dir, "esp32"))

    model_meta_path = os.path.join(model_dir, "model_meta.json")
    dataset_meta_path = os.path.join(data_dir, "meta.json")
    if os.path.exists(model_meta_path):
        model_meta = common.read_json(model_meta_path)
    elif os.path.exists(dataset_meta_path):
        model_meta = common.read_json(dataset_meta_path)
    else:
        model_meta = {}

    param_count = int(model_meta.get("num_parameters") or models.estimate_parameters())
    sizes = quant.estimate_sizes(param_count)
    thresholds = model_meta.get("thresholds") or config.THRESHOLDS

    common.banner(
        f"技能5 量化与部署 | 参数 {param_count} | "
        f"int8 权重约 {common.human_bytes(sizes['int8_weights_bytes'])} | "
        f"目标 {config.ESP32['target']}"
    )

    # ---------- 1. 产物复制 ----------
    copied = []
    for name in ("model.pt", "best_model.pth", "model_meta.json", "report.md"):
        if copy_optional(os.path.join(model_dir, name), os.path.join(out_dir, name)):
            copied.append(name)

    # ---------- 2. 校准集 ----------
    try:
        calib_count = quant.export_calibration(data_dir, out_dir, limit=args.calib_limit)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[错误] 校准集不可用：{exc}")
        print("       先运行技能2 生成 calib_x.npy。")
        return 2
    print(f"  校准样本: {calib_count} 条 -> {os.path.join(out_dir, 'calib_list.txt')}")

    # ---------- 3. blob 名（优先从已存在的 .param 反读）----------
    ncnn_param = os.path.join(out_dir, "model.ncnn.param")
    ncnn_bin = os.path.join(out_dir, "model.ncnn.bin")
    int8_param = os.path.join(out_dir, "model_int8.param")
    int8_bin = os.path.join(out_dir, "model_int8.bin")

    quant.copy_esp32_sources(esp32_dir)
    blob_names = resolve_blob_names(args, ncnn_param)
    print(f"  blob 名: input={blob_names['input']} room={blob_names['room']} "
          f"action={blob_names['action']} param={blob_names['param']}"
          f"（来源 {blob_names.get('source', '?')}）")
    if blob_names.get("warning"):
        print(f"  [提示] {blob_names['warning']}")

    table = os.path.join(out_dir, "model.table")
    if args.table and os.path.exists(args.table) and os.path.abspath(args.table) != table:
        shutil.copy2(args.table, table)
    else:
        # 清掉上一轮残留的表：ncnn2table 失败时留下的残表只有激活行，
        # 会被 gen_table 当成 base_table 继承，等于权重 scale 全缺。
        if os.path.exists(table):
            os.remove(table)

    # 假 int8 也要清：上一轮 ncnn2int8 一层没量化时留下的 bin 与 fp32 同大小，
    # 不清掉就会被第 5 步「用真实文件大小修正预算」当成真结果读进去。
    for stale in (int8_param, int8_bin):
        if os.path.exists(stale):
            os.remove(stale)

    quant.write_model_info(
        os.path.join(esp32_dir, "model_info.h"),
        blob_names, sizes, thresholds,
        enable_esp_nn=0 if args.disable_esp_nn else 1,
    )
    quant.write_labels_header(os.path.join(esp32_dir, "cmd_labels.h"))
    quant.write_quant_scripts(out_dir, blob_names, table_name=os.path.basename(table))

    # ---------- 4. 真实工具链（存在才跑） ----------
    steps = []
    pnnx = find_tool(args.pnnx, "pnnx")
    ncnn2int8 = find_tool(args.ncnn2int8, "ncnn2int8")
    torchscript = os.path.join(out_dir, "model.pt")

    if args.dry_run:
        steps.append({"name": "pnnx", "status": "skipped", "reason": "--dry-run"})
        steps.append({"name": "ncnn2int8", "status": "skipped", "reason": "--dry-run"})
    else:
        if pnnx and os.path.exists(torchscript):
            c, t, f = config.input_shape()
            nchw = f"[1,{c},{t},{f}]"
            cmd = [pnnx, "model.pt", f"inputshape={nchw}"]
            if args.pnnx_fp16:
                cmd.append("fp16=1")
            else:
                # 默认 fp16=0：gen_table 要从 .bin 里按 fp32 逐通道读权重算
                # per-channel scale，fp16 存的 bin 会被读成乱码 → 表里没有权重行
                # → ncnn2int8 一层都不量化却 0 退出。部署反正用 int8，不必省这点体积。
                cmd.append("fp16=0")
            result = run_cmd(cmd, out_dir)
            result["name"] = "pnnx"
            ok = os.path.exists(ncnn_param) and os.path.exists(ncnn_bin)
            result["status"] = "ok" if ok else "failed"
            if not ok:
                result["reason"] = fail_reason(result, "pnnx")
            steps.append(result)
        else:
            steps.append({
                "name": "pnnx", "status": "skipped",
                "reason": "未找到 pnnx" if not pnnx else "缺少 model.pt",
            })
        
        # ---------- pnnx 之后：生成量化表 ----------
        # ncnn2table 的 imagelist 路径是给图像输入设计的；fbank 是 float 输入，
        # 它算出来的激活 scale 会偏小几倍，导致 int8 中间层截断。
        # 因此默认改用 gen_table.py：拿 fp32 模型实测各层激活范围。
        ncnn2table = find_tool(args.ncnn2table, "ncnn2table")
        npy_list = os.path.join(out_dir, "npy_list.txt")
        can_table = (os.path.exists(ncnn_param) and os.path.exists(ncnn_bin)
                     and os.path.exists(npy_list))

        if args.ncnn2table and ncnn2table and can_table:
            c, t, f = config.input_shape()  # (C, T, F) = (1, max_frames, 40)
            shape_whc = f"[{f},{t},{c}]"    # [40, max_frames, 1]
            result = run_cmd([
                ncnn2table, "model.ncnn.param", "model.ncnn.bin",
                "npy_list.txt", "model.table",
                f"shape={shape_whc}", "type=1", "method=absmax",
            ], out_dir)
            result["name"] = "ncnn2table"
            result["reason"] = "显式指定 --ncnn2table；激活 scale 可能偏小，建议改用 gen_table"
            result["status"] = "ok" if os.path.exists(table) else "failed"
            steps.append(result)
        elif can_table:
            try:
                import gen_table
                pct_map = {}
                for item in (args.pct_map or "").split(","):
                    if "=" in item:
                        name, _, val = item.partition("=")
                        try:
                            pct_map[name.strip()] = float(val)
                        except ValueError:
                            pass
                kwargs = dict(base_table=table if os.path.exists(table) else None,
                              limit=args.calib_limit, percentile=args.percentile,
                              percentile_map=pct_map)
                rep = gen_table.build_table(ncnn_param, ncnn_bin, npy_list, table, **kwargs)
                missing_w = [d for d in rep["layers"]
                             if d.get("kind") == "weights" and d.get("note") == "缺少权重 scale"]
                reason = (f"实测 {len([d for d in rep['layers'] if d.get('kind') != 'weights'])} 个 blob，"
                          f"激活分位 p{args.percentile:g}")
                if missing_w:
                    # 残留的旧表（典型是 ncnn2table 失败留下的 375 字节残表）里只有激活行、
                    # 没有 "<layer>_param_0" 权重行，继承不到 scale 就跟没表一样：
                    # ncnn2int8 会一层都不量化却 0 退出。这时直接从 .bin 重算权重 scale
                    # （gen_table 会试 2/4 字节两种宽度，fp16 的 bin 也能读）。
                    rep = gen_table.build_table(ncnn_param, ncnn_bin, npy_list, table,
                                                recompute_weights=True, **kwargs)
                    missing_w = [d for d in rep["layers"]
                                 if d.get("kind") == "weights" and d.get("note") == "缺少权重 scale"]
                    reason += "；旧表无权重行，已改从 .bin 重算权重 scale"
                with open(os.path.join(out_dir, "table_report.json"), "w", encoding="utf-8") as f:
                    json.dump(rep, f, ensure_ascii=False, indent=2)
                status = "ok"
                if missing_w:
                    status = "failed"
                    reason += f"；{len(missing_w)} 层仍缺权重 scale，量化会被整层跳过"
                steps.append({"name": "gen_table", "status": status, "reason": reason})
            except Exception as exc:
                steps.append({"name": "gen_table", "status": "failed", "reason": str(exc)})
        else:
            missing = []
            if not os.path.exists(npy_list):
                missing.append("npy_list.txt")
            if not (os.path.exists(ncnn_param) and os.path.exists(ncnn_bin)):
                missing.append("ncnn param/bin")
            steps.append({
                "name": "gen_table", "status": "skipped",
                "reason": "缺少 " + "、".join(missing),
            })
            
        has_w = os.path.exists(table) and table_has_weights(table)
        if ncnn2int8 and os.path.exists(ncnn_param) and os.path.exists(ncnn_bin) and os.path.exists(table):
            result = run_cmd([
                ncnn2int8, "model.ncnn.param", "model.ncnn.bin",
                "model_int8.param", "model_int8.bin", os.path.abspath(table),
            ], out_dir)
            result["name"] = "ncnn2int8"
            ok = (result.get("returncode") == 0
                  and os.path.exists(int8_param) and os.path.exists(int8_bin))
            # 判据只能用体积：ncnn 的 param 是纯数字键值对（0=24 6=216 9=1），
            # 里面不会出现 "int8_scale_term" 这段字面串，数它永远是 0。
            # 权重真被量化时每权重 1 字节，bin 一定明显小于输入（fp32 1/4、fp16 1/2）。
            ratio, shrunk = int8_shrink_ratio(int8_bin, ncnn_bin) if ok else (0.0, False)
            notes = []
            if not has_w:
                notes.append("表里没有 <层名>_param_0 权重行")
            if shrunk:
                notes.insert(0, f"int8 bin 缩到输入的 {ratio:.0%}")
            result["status"] = "ok" if (ok and shrunk) else "failed"
            if result["status"] == "failed":
                notes.insert(0, fail_reason(result, "ncnn2int8")
                             if result.get("returncode") not in (0, None)
                             else f"int8 bin 占输入的 {ratio:.0%}（≥75% 说明权重没被量化）")
            result["reason"] = "；".join(notes)
            steps.append(result)
        else:
            missing = []
            if not ncnn2int8:
                missing.append("ncnn2int8")
            if not os.path.exists(table):
                missing.append("model.table")
            if not (os.path.exists(ncnn_param) and os.path.exists(ncnn_bin)):
                missing.append("ncnn param/bin")
            steps.append({
                "name": "ncnn2int8", "status": "skipped",
                "reason": "缺少 " + "、".join(missing),
            })

    # ---------- 5. 用真实文件大小修正预算 ----------
    if os.path.exists(int8_bin):
        sizes["actual_int8_bin_bytes"] = os.path.getsize(int8_bin)
        sizes["int8_weights_bytes"] = sizes["actual_int8_bin_bytes"]
    if os.path.exists(ncnn_bin):
        sizes["actual_ncnn_bin_bytes"] = os.path.getsize(ncnn_bin)
    if os.path.exists(int8_param):
        sizes["actual_int8_param_bytes"] = os.path.getsize(int8_param)

    # pnnx 跑完之后 param 才存在，这里按真实 param 再校正一次 blob 名
    if os.path.exists(ncnn_param):
        refreshed = quant.detect_blob_names(ncnn_param, slots.NUM_CLASSES)
        if refreshed.get("warning"):
            print(f"  [提示] {refreshed['warning']}")
        if refreshed.get("source") == "param":
            before = {k: blob_names.get(k) for k in ("input", "room", "action", "param")}
            blob_names = refreshed
            changed = [f"{k}: {before[k]} -> {refreshed[k]}"
                       for k in before if before[k] != refreshed.get(k)]
            if changed:
                print("  blob 名按 param 校正：" + "，".join(changed))
        quant.write_model_info(
            os.path.join(esp32_dir, "model_info.h"),
            blob_names, sizes, thresholds,
            enable_esp_nn=0 if args.disable_esp_nn else 1,
        )
    elif "actual_int8_bin_bytes" in sizes:
        quant.write_model_info(
            os.path.join(esp32_dir, "model_info.h"),
            blob_names, sizes, thresholds,
            enable_esp_nn=0 if args.disable_esp_nn else 1,
        )

    checks = quant.budget_checks(sizes)
    generated = [
        os.path.join(out_dir, "calib_list.txt"),
        os.path.join(out_dir, "quant_commands.ps1"),
        os.path.join(esp32_dir, "model_info.h"),
        os.path.join(esp32_dir, "cmd_labels.h"),
        os.path.join(esp32_dir, "cmd_model.cpp"),
    ]
    missing_generated = [p for p in generated if not os.path.exists(p)]

    # ---------- 6. 报告 ----------
    status_rows = []
    for step in steps:
        status_rows.append(
            f"| {step['name']} | {step['status']} | {str(step.get('reason', '')).replace('|', '/')} |"
        )
    budget_rows = []
    for c in checks:
        budget_rows.append(
            f"| {c['name']} | {common.human_bytes(c['used'])} | "
            f"{common.human_bytes(c['budget'])} | {'OK' if c['ok'] else '超预算'} |"
        )

    report = [
        "# 技能5 量化与 ESP32 部署报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 目标芯片：{config.ESP32['target']}",
        f"- 参数量：{param_count}",
        f"- 输入形状：[1, 1, {config.FEATURE['max_frames']}, {config.FEATURE['n_mels']}]"
        f"（窗口上限；C 侧按有效帧动态构造 Mat，短句不补帧）",
        f"- 校准样本：{calib_count}",
        "",
        "## 工具链执行情况",
        "",
        "| 步骤 | 状态 | 说明 |",
        "| --- | --- | --- |",
        *status_rows,
        "",
        "> 工具链会在 PATH 和仓库 `tool/` 目录里自动查找（`tool/ncnn-*/x64/bin/ncnn2int8.exe`、"
        "`tool/pnnx-*/pnnx.exe`）；只有状态为 skipped 的步骤才需要人工补。",
        "",
        "## 资源预算",
        "",
        "| 项 | 估算占用 | 预算 | 结论 |",
        "| --- | --- | --- | --- |",
        *budget_rows,
        "",
        f"- 峰值激活层：`{sizes['peak_activation_layer']}`，"
        f"{sizes['peak_activation_elems']} 个元素（float32 "
        f"{common.human_bytes(sizes['peak_activation_f32_bytes'])}）",
        f"- 计算量：约 {sizes['macs'] / 1e6:.2f} M MACs/满窗样本"
        f"（{config.FEATURE['max_frames']} 帧）；典型 237 帧约 "
        f"{sizes['macs_at_typical'] / 1e6:.2f} M，1.5 s 短句约 "
        f"{sizes['macs_at_short'] / 1e6:.2f} M",
        f"- 架构：{config.MODEL.get('arch')}（stem stride {config.MODEL['stem_stride']}、"
        f"通道 {config.MODEL['channels']}、池化 {config.MODEL['pool']}）",
        f"- 模型权重：int8 约 {common.human_bytes(sizes['int8_weights_bytes'])}，"
        f"fp32 约 {common.human_bytes(sizes['fp32_weights_bytes'])}",
        "",
        "## ESP32 产物",
        "",
        f"- 组件目录：`{esp32_dir}`",
        "- `cmd_model.cpp/.h`：ncnn 推理封装、softmax、阈值、结构化解码、耗时埋点",
        "- `cmd_labels.h`：类别中文名 + `vc_bind_allowed` 绑定矩阵",
        "- `model_info.h`：类别数/输入形状/阈值/blob 名/体积/栈建议",
        "- `CMakeLists.txt`：IDF 组件，`REQUIRES ncnn`",
        "",
        f"> pnnx 转换仍按 {config.FEATURE['max_frames']} 帧的定长 shape 导出（转换工具需要具体尺寸）；",
        "> 图里没有绑定尺寸的算子，ncnn 运行时会按输入 h 重算，所以 ESP32 可喂任意帧数。",
        "> 这条假设必须用技能4 `--backend ncnn` 的变长推理跑一遍确认（与 torch 概率差应 < 0.02）。",
        "",
        "## 下一步",
        "",
        "1. 在装好 torch 的机器上跑技能3，得到 `model.pt`；",
        "2. 工具链（pnnx / ncnn2int8）就绪时 s5 会自动执行转换与量化，否则按 `quant_commands.ps1` 手动跑；",
        "3. 用技能4 `--backend ncnn` 对比量化前后精度（损失 ≤2% 为目标）；",
        "4. 把 `esp32/` 拷进 IDF 工程，模型文件用 `EMBED_FILES` 烧进 Flash。",
        "",
        "## 自检",
        "",
        f"- 生成文件缺失：{missing_generated if missing_generated else '无'}",
        f"- 校准样本数：{calib_count}",
        f"- 生成耗时：{time.time() - t0:.2f} 秒",
    ]
    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    deploy = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": config.ESP32["target"],
        "param_count": param_count,
        "input_shape": list(config.input_shape()),
        "blob_names": blob_names,
        "thresholds": thresholds,
        "decode": dict(config.DECODE),
        "length_mode": config.FEATURE.get("length_mode", "variable"),
        "sizes": sizes,
        "budget_checks": checks,
        "calib_count": calib_count,
        "steps": steps,
        "copied": copied,
        "missing_generated": missing_generated,
        "esp32_dir": esp32_dir,
    }
    common.write_json(os.path.join(out_dir, "deploy.json"), deploy)

    # ---------- 7. 控制台汇总 ----------
    common.banner("技能5 产物生成完成")
    print(f"  校准集     : {calib_count} 条（float32 raw bin）")
    print(f"  int8 权重大小: {common.human_bytes(sizes['int8_weights_bytes'])}")
    print(f"  峰值激活    : {common.human_bytes(sizes['peak_activation_f32_bytes'])}"
          f"（{sizes['peak_activation_layer']}）")
    print(f"  MAC/满窗    : {sizes['macs'] / 1e6:.2f} M（{config.FEATURE['max_frames']} 帧，"
          f"典型 237 帧 {sizes['macs_at_typical'] / 1e6:.2f} M）")
    print(f"  PSRAM arena : {common.human_bytes(sizes['psram_arena_estimate_bytes'])}")
    print(f"  ESP32 组件  : {esp32_dir}")
    print(f"  命令脚本    : {os.path.join(out_dir, 'quant_commands.ps1')}")
    print(f"  报告        : {os.path.join(out_dir, 'REPORT.md')}")
    for step in steps:
        print(f"  [{step['status']}] {step['name']}"
              + (f"（{step.get('reason', '')}）" if step.get("reason") else ""))
    if missing_generated:
        print(f"  [警告] 有生成文件缺失: {missing_generated}")
        return 1
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="技能5：量化与 ESP32 部署产物生成")
    p.add_argument("--model-dir", default=config.S3_OUT)
    p.add_argument("--data-dir", default=config.S2_OUT)
    p.add_argument("--out", default=config.S5_OUT)
    p.add_argument("--input-blob", default="", help="留空则从 param 反读（默认 in0）")
    p.add_argument("--output-blobs", default="",
                   help="留空则从 model.ncnn.param 反读（pnnx 一般是 out0,out1,out2）")
    p.add_argument("--pnnx", default="", help="pnnx 可执行文件路径（默认查 PATH）")
    p.add_argument("--pnnx-fp16", type=int, default=0, choices=[0, 1],
                   help="pnnx 导出权重是否用 fp16 存 .bin（默认 0）；"
                        "开成 1 会省一半体积，但 gen_table 读不了权重、量化会被整层跳过")
    p.add_argument("--ncnn2table", default="", help="ncnn2table 可执行文件路径")
    p.add_argument("--ncnn2int8", default="", help="ncnn2int8 可执行文件路径")
    p.add_argument("--table", default="", help="已生成的校准表 .table 路径")
    p.add_argument("--percentile", type=float, default=99.99,
                   help="激活 scale 分位点（默认 99.99；100=absmax，实测掉点严重）")
    p.add_argument("--calib-limit", type=int, default=0)
    p.add_argument("--pct-map", default="",
                   help='逐层覆盖激活分位点，如 "convrelu_3=100"（100=absmax）；逗号分隔多层。'
                        '只对 Convolution/ConvolutionDepthWise/InnerProduct 有效，'
                        'BinaryOp/Pooling/Concat 走 fp32 旁路，改它们的 scale 不会改变任何结果')
    p.add_argument("--disable-esp-nn", action="store_true",
                   help="ncnn port 不支持 use_esp_nn 时使用")
    p.add_argument("--dry-run", action="store_true", help="只生成产物，不调用外部工具")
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

