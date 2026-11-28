# -*- coding: utf-8 -*-
"""全链路冒烟验证：真正把技能1~6 跑一遍，不依赖 torch / ncnn / edge-tts。

运行：
    python pipeline/verify_all.py
    python pipeline/verify_all.py --keep                # 保留上一次产物

验证内容
--------
1. 技能1：合成 wav，校验 16k/16bit/单声道、标签合法、组合全覆盖；
1a. 数据体检：统计空文件、会被截断、过短、格式不符的 wav 时长；
2. 技能2：特征形状/数值、8:1:1 划分、按文本无泄漏、负样本比例、校准集；
3. 技能3：无 torch 时的前置自检（数据形状/标签范围/参数量）；
4. 技能4：surrogate 后端跑通推理、指标、预测明细；
5. 技能5：校准 bin、ESP32 头文件、预算报告、命令脚本；
6. 技能6：对参考 wav 走格式化推理，校验 JSON 结构与 Top-K 字段。
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

try:
    import numpy as np
except ImportError:     # 给出可操作的提示，而不是一串 import 栈
    print("缺少 numpy，无法运行。")
    print(f"当前解释器: {sys.executable}")
    print("请换用装了 numpy 的 Python，或执行: python -m pip install numpy")
    raise SystemExit(2)

import audio_io
import common
import config
import features
import slots


PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, ok, detail=""):
        self.results.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        return bool(ok)

    def ok(self):
        return all(r["ok"] for r in self.results)

    def summary(self):
        passed = sum(1 for r in self.results if r["ok"])
        return passed, len(self.results)


def run_stage(name, script, args, cwd):
    cmd = [PY, "-u", os.path.join(HERE, script)] + args
    print(f"\n>>> {name}")
    print("    " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise SystemExit(f"{name} 失败，返回码 {proc.returncode}")
    print(f"    OK（{elapsed:.1f}s）")
    return proc.stdout


# ==========================================================================
# 各阶段断言
# ==========================================================================
def verify_s1(out_dir, ck):
    labels_path = os.path.join(out_dir, "labels.csv")
    rows = common.read_csv(labels_path)
    ck.check("技能1 labels.csv 非空", len(rows) > 0, f"{len(rows)} 条")

    wavs = []
    for root, _, files in os.walk(os.path.join(out_dir, "wav")):
        wavs += [os.path.join(root, f) for f in files if f.endswith(".wav")]
    ck.check("技能1 wav 数量与标签一致", len(wavs) == len(rows),
             f"{len(wavs)} wav / {len(rows)} labels")

    bad_format = []
    for path in wavs[:50]:
        info = audio_io.inspect_wav(path)
        if (info["sample_rate"], info["channels"], info["bits"]) != (16000, 1, 16):
            bad_format.append((path, info))
    ck.check("技能1 音频格式 16k/16bit/mono", not bad_format,
             f"抽查 50 条，异常 {len(bad_format)}")

    legal = all(slots.is_binding_valid(r["action_id"], r["param_id"]) for r in rows)
    ck.check("技能1 全部标签满足强绑定", legal)

    combos = {(int(r["room_id"]), int(r["action_id"]), int(r["param_id"])) for r in rows}
    ck.check("技能1 覆盖全部合法组合", combos == set(slots.iter_legal_combos()),
             f"{len(combos)}/{slots.num_legal_combos()}")

    voices = {r["voice"] for r in rows}
    ck.check("技能1 多音色", len(voices) >= 2, str(sorted(voices)))
    texts = {r["text"] for r in rows}
    ck.check("技能1 文本变体充足", len(texts) >= len(combos) * 3,
             f"{len(texts)} 句 / {len(combos)} 组合")


def verify_audit(out_dir, total_n, ck):
    summary = common.read_json(os.path.join(out_dir, "summary.json"))
    ck.check("数据体检 样本总数", summary["total_files"] == total_n,
             f"{summary['total_files']}/{total_n}")
    ck.check("数据体检 风险分类完整",
             all(k in summary["categories"] for k in
                 ("truncated", "too_short", "bad_format", "empty", "unreadable")))
    ck.check("数据体检 时长分布覆盖全部样本",
             sum(b["files"] for b in summary["buckets"]) == total_n)
    flagged = common.read_csv(os.path.join(out_dir, "flagged.csv"))
    ck.check("数据体检 明细行数与风险数一致",
             len(flagged) >= summary["risk_files"],
             f"{len(flagged)} 行 / {summary['risk_files']} 风险")


def verify_s2(out_dir, ck):
    meta = common.read_json(os.path.join(out_dir, "meta.json"))
    counts = meta["splits"]
    total = sum(counts.values())
    ck.check("技能2 三个 split 都非空",
             all(counts[s] > 0 for s in ("train", "val", "test")), str(counts))

    arrays = {}
    for split in ("train", "val", "test"):
        x = np.load(os.path.join(out_dir, f"{split}_x.npy"))
        y = np.load(os.path.join(out_dir, f"{split}_y.npy"))
        arrays[split] = (x, y)
        ck.check(f"技能2 {split} 形状", x.shape[1:] == config.input_shape(),
                 str(x.shape))
        ck.check(f"技能2 {split} 数值有限", bool(np.isfinite(x).all()))
        ck.check(f"技能2 {split} 标签范围",
                 y.min() >= 0 and all(y[:, i].max() < slots.NUM_CLASSES[i] for i in range(3)),
                 f"max={y.max(0)}")

    # 按文本分组：同一文本不能跨 split
    text_split = {}
    leak = 0
    for split in ("train", "val", "test"):
        rows = common.read_csv(os.path.join(out_dir, f"{split}_samples.csv"))
        for r in rows:
            if not r["text"]:
                continue
            if r["text"] in text_split and text_split[r["text"]] != split:
                leak += 1
            text_split[r["text"]] = split
    ck.check("技能2 文本无跨 split 泄漏", leak == 0, f"泄漏 {leak}")

    # 负样本比例
    all_y = np.concatenate([arrays[s][1] for s in ("train", "val", "test")])
    neg = int(((all_y[:, 0] == slots.INVALID_ROOM)
               & (all_y[:, 1] == slots.INVALID_ACTION)
               & (all_y[:, 2] == slots.INVALID_PARAM)).sum())
    ratio = neg / max(1, len(all_y))
    ck.check("技能2 负样本比例 5%~20%", 0.05 <= ratio <= 0.20, f"{ratio:.1%}")

    calib = np.load(os.path.join(out_dir, "calib_x.npy"))
    ck.check("技能2 校准集形状/数量",
             calib.shape[1:] == config.input_shape() and 0 < len(calib) <= 500,
             str(calib.shape))

    calib_meta = common.read_csv(os.path.join(out_dir, "calib_meta.csv"))
    calib_classes = {(int(r["room_id"]), int(r["action_id"]), int(r["param_id"]))
                     for r in calib_meta}
    ck.check("技能2 校准集覆盖全部类别", len(calib_classes) >= slots.num_legal_combos(),
             f"{len(calib_classes)} 类")

    tables = os.path.join(out_dir, "fbank_tables.h")
    with open(tables, encoding="utf-8") as f:
        text = f.read()
    ck.check("技能2 C 特征表完整",
             all(k in text for k in ("vc_fbank_window[400]", "vc_mel_left[40]",
                                     "vc_mel_center[40]", "vc_mel_right[40]")),
             tables)

    left, center, right = features.mel_bin_table()
    ck.check("技能2 Mel 三角边界单调",
             bool(np.all(left < center) and np.all(center < right)),
             f"left[0]={left[0]} right[-1]={right[-1]}")

    ref = np.load(os.path.join(out_dir, "ref", "ref_feat.npy"))
    ref_wav, _ = audio_io.read_wav(os.path.join(out_dir, "ref", "ref.wav"))
    ref_again = features.extract_fixed(ref_wav)
    ck.check("技能2 参考特征可复现",
             ref.shape == (config.FEATURE["max_frames"], config.FEATURE["n_mels"])
             and bool(np.isfinite(ref).all())
             and float(np.max(np.abs(ref - ref_again))) < 1e-6,
             f"{ref.shape}, max_diff={float(np.max(np.abs(ref - ref_again))):.2e}")
    return total


def verify_s3(out_dir, ck):
    report = common.read_json(os.path.join(out_dir, "check.json"))
    ck.check("技能3 前置自检通过", report["ok"] is True,
             f"{len(report['checks'])} 项")
    ck.check("技能3 参数量估算", report["estimated_parameters"] > 1000,
             str(report["estimated_parameters"]))
    ck.check("技能3 torch 状态已记录",
             isinstance(report["torch_available"], bool),
             f"torch_available={report['torch_available']}")


def verify_s4(out_dir, test_n, ck):
    metrics = common.read_json(os.path.join(out_dir, "metrics.json"))
    ck.check("技能4 指标文件完整",
             all(k in metrics for k in ("room_acc", "action_acc", "param_acc",
                                        "joint_acc", "e2e_acc")),
             metrics["backend"])
    preds = common.read_csv(os.path.join(out_dir, "predictions.csv"))
    ck.check("技能4 预测明细行数", len(preds) == test_n, f"{len(preds)}/{test_n}")
    ck.check("技能4 报告生成", os.path.exists(os.path.join(out_dir, "report.md")))
    with open(os.path.join(out_dir, "report.md"), encoding="utf-8") as f:
        report_text = f.read()
    ck.check("技能4 surrogate 已明确标注", "surrogate" in report_text)


def verify_s6(out_dir, ref_wav, ck):
    path = os.path.join(out_dir, "infer.json")
    ck.check("技能6 推理结果文件", os.path.exists(path))
    doc = common.read_json(path)
    ck.check("技能6 JSON 外层结构完整",
             doc.get("schema") == "wizlight.command-result/v1"
             and doc.get("count") == 1
             and isinstance(doc.get("results"), list)
             and len(doc["results"]) == 1)
    result = doc["results"][0]
    fields = ("audio", "valid", "reason", "intent", "confidence",
              "room", "action", "param", "binding_fixed",
              "topk", "duration_sec", "backend")
    ck.check("技能6 单条结果字段完整",
             all(k in result for k in fields),
             f"backend={doc.get('backend')}")
    ck.check("技能6 输出对应输入音频",
             os.path.basename(result["audio"]) == os.path.basename(ref_wav))
    ck.check("技能6 Top-K 候选数量",
             all(len(result["topk"][k]) == 2 for k in ("room", "action", "param")))


def verify_s5(out_dir, calib_n, ck):
    esp = os.path.join(out_dir, "esp32")
    for name in ("cmd_model.cpp", "cmd_model.h", "cmd_labels.h", "model_info.h",
                 "CMakeLists.txt"):
        ck.check(f"技能5 {name} 存在", os.path.exists(os.path.join(esp, name)))

    with open(os.path.join(esp, "model_info.h"), encoding="utf-8") as f:
        info = f.read()
    ck.check("技能5 model_info 宏完整",
             all(k in info for k in ("VC_INPUT_T", "VC_NUM_ROOMS", "VC_BLOB_ROOM",
                                     "VC_ENABLE_ESP_NN", "VC_TASK_STACK_BYTES")),
             "")
    with open(os.path.join(esp, "cmd_labels.h"), encoding="utf-8") as f:
        labels = f.read()
    ck.check("技能5 labels 头文件完整",
             "vc_room_labels" in labels and "vc_action_labels" in labels
             and "vc_param_labels" in labels and "vc_bind_allowed" in labels)
    ck.check("技能5 绑定矩阵维度",
             f"vc_bind_allowed[VC_NUM_ACTIONS][VC_NUM_PARAMS]" in labels)

    with open(os.path.join(esp, "cmd_model.cpp"), encoding="utf-8") as f:
        model_c = f.read()
    ck.check("技能5 C 接口实现完整",
             all(k in model_c for k in ("vc_model_init_mem", "vc_model_infer",
                                        "use_esp_nn", "vc_bind_allowed")))

    bins = [f for f in os.listdir(os.path.join(out_dir, "calib")) if f.endswith(".bin")]
    ck.check("技能5 校准 bin 数量", len(bins) == calib_n, f"{len(bins)}/{calib_n}")

    deploy = common.read_json(os.path.join(out_dir, "deploy.json"))
    ck.check("技能5 预算检查通过", all(c["ok"] for c in deploy["budget_checks"]),
             str([c["name"] for c in deploy["budget_checks"] if not c["ok"]]))
    ck.check("技能5 命令脚本存在",
             os.path.exists(os.path.join(out_dir, "quant_commands.ps1"))
             and os.path.exists(os.path.join(out_dir, "quant_commands.txt")))
    ck.check("技能5 部署报告存在", os.path.exists(os.path.join(out_dir, "REPORT.md")))


# ==========================================================================
# 主流程
# ==========================================================================
def main(argv=None):
    common.setup_console()
    parser = argparse.ArgumentParser(description="全链路冒烟验证")
    parser.add_argument("--workdir", default=config.VERIFY_OUT)
    parser.add_argument("--keep", action="store_true", help="保留上一次产物")
    args = parser.parse_args(argv)

    work = os.path.abspath(args.workdir)
    if not args.keep and os.path.isdir(work):
        shutil.rmtree(work)
    common.ensure_dir(work)

    s1 = os.path.join(work, "s1")
    s2 = os.path.join(work, "s2")
    s3 = os.path.join(work, "s3")
    s4 = os.path.join(work, "s4")
    s5 = os.path.join(work, "s5")
    s6 = os.path.join(work, "s6")

    t0 = time.time()
    common.banner("全链路冒烟验证（不依赖 torch / ncnn / edge-tts）")

    # 0. 语法编译
    py_files = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if d not in ("build", "__pycache__")]
        py_files += [os.path.join(root, f) for f in files if f.endswith(".py")]
    proc = subprocess.run(
        [PY, "-m", "py_compile"] + py_files,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    ck = Checker()
    ck.check("所有 Python 模块可编译", proc.returncode == 0,
             proc.stderr[-500:] if proc.returncode else "")

    proc = subprocess.run(
        [PY, "-m", "unittest", "discover", "-s", os.path.join(HERE, "tests"), "-q"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    ck.check("核心单元测试", proc.returncode == 0,
             (proc.stderr or proc.stdout)[-800:] if proc.returncode else "unittest 全部通过")

    # 1. TTS
    s1_args = [
        "--backend", "synthetic",
        "--voices", "v_f1,v_m1",
        "--rates", "1.0",
        "--out", s1,
        "--overwrite",
    ]
    run_stage("技能1：TTS 批量生成", "s1_gen_tts.py", s1_args, HERE)
    verify_s1(s1, ck)

    # 1a. 时长体检（不依赖模型，先找出空文件/会被截断的样本）
    s1_n = len(common.read_csv(os.path.join(s1, "labels.csv")))
    audit_dir = os.path.join(work, "audit")
    run_stage("数据体检：wav 时长", "audit_duration.py", [
        "--labels", os.path.join(s1, "labels.csv"),
        "--out-dir", audit_dir,
        "--top", "5",
    ], HERE)
    verify_audit(audit_dir, s1_n, ck)

    # 2. 数据集
    s2_args = [
        "--labels", os.path.join(s1, "labels.csv"),
        "--out", s2,
        "--aug", "1",
        "--neg-ratio", "0.12",
        "--calib", "120",
        "--regenerate-negatives",
    ]
    run_stage("技能2：数据集构建", "s2_build_dataset.py", s2_args, HERE)
    verify_s2(s2, ck)
    test_n = int(np.load(os.path.join(s2, "test_y.npy")).shape[0])
    calib_n = int(np.load(os.path.join(s2, "calib_x.npy")).shape[0])

    # 3. 训练自检
    run_stage("技能3：训练前置自检", "s3_train.py", [
        "--check", "--data-dir", s2, "--out", s3,
    ], HERE)
    verify_s3(s3, ck)

    # 4. PC 推理验证
    run_stage("技能4：PC 端推理验证", "s4_verify_pc.py", [
        "--backend", "surrogate", "--data-dir", s2, "--model-dir", s3,
        "--out", s4, "--split", "test",
    ], HERE)
    verify_s4(s4, test_n, ck)

    # 5. 量化/部署产物
    run_stage("技能5：量化与部署产物", "s5_quant_deploy.py", [
        "--dry-run", "--model-dir", s3, "--data-dir", s2, "--out", s5,
    ], HERE)
    verify_s5(s5, calib_n, ck)

    # 6. 格式化推理输出（无训练产物时只能用 surrogate 验证链路）
    ref_wav = os.path.join(s2, "ref", "ref.wav")
    run_stage("技能6：格式化推理输出", "s6_infer.py", [
        "--backend", "surrogate", "--allow-surrogate", "--quiet",
        "--model-dir", s3, "--format", "json", "--topk", "2",
        "--out", os.path.join(s6, "infer.json"), ref_wav,
    ], HERE)
    verify_s6(s6, ref_wav, ck)

    passed, total = ck.summary()
    common.banner(f"验证结果：{passed}/{total} 项通过，用时 {time.time() - t0:.1f} 秒")
    common.write_json(os.path.join(work, "verify_report.json"), {
        "passed": passed,
        "total": total,
        "ok": ck.ok(),
        "elapsed_sec": round(time.time() - t0, 2),
        "results": ck.results,
        "artifacts": {"s1": s1, "audit": audit_dir, "s2": s2, "s3": s3,
                      "s4": s4, "s5": s5, "s6": s6},
    })
    print(f"  详细报告: {os.path.join(work, 'verify_report.json')}")
    return 0 if ck.ok() else 1


if __name__ == "__main__":
    sys.exit(main())

