# -*- coding: utf-8 -*-
"""pilot 对照评测：固定真实评测集上多模型 × TTA1/TTA3 对比。

与 ``eval_real.py`` 的区别：
  * 固定跑 TTA=1（部署口径）与 TTA=3（上限）两档；
  * 除三头 argmax 准确率外，额外报阈值 0.55 拒识率与阈值后端到端正确率；
  * 多模型同尺对比，输出可落 JSON 备查。

用法
----
  python pipeline/eval_pilot.py \
      --csv pipeline/build/real_quota/real_eval.csv \
      --models baseline=pipeline/build/s3_base \
      --models mixed=pipeline/build/s3_mixed \
      --out pipeline/build/real_quota/pilot_eval.json

指标口径（对齐 README）
  * joint_valid : argmax 三头全对（不卡阈值）；
  * room/action/param : 各头准确率；
  * reject_rate : 被判无效（无效类或任一置信度低于阈值）的比例；
  * e2e_valid   : 阈值通过且三头全对；
  * mean_conf   : 三头最小置信度均值。
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audio_io          # noqa: E402
import common            # noqa: E402
import config            # noqa: E402
import features          # noqa: E402
import slots             # noqa: E402
import s6_infer          # noqa: E402


def load_model(model_dir):
    ns = argparse.Namespace(
        backend="auto", model_dir=os.path.abspath(model_dir),
        param="", bin="", torch_model="", device="cpu",
        input_blob="", output_blobs="", allow_surrogate=False, quiet=True,
    )
    backend, desc = s6_infer.load_backend(ns)
    return backend, desc


def probs_tta(backend, wav, tta):
    """与 s6_infer.infer_one 同一套 TTA：对数域几何平均。"""
    if tta and tta > 1:
        factors = s6_infer.TTA_FACTORS[: int(tta)]
        acc = None
        for f in factors:
            w = wav if abs(f - 1.0) < 1e-6 else audio_io.time_stretch(wav, f)
            p = s6_infer._first_probs(
                backend.predict_proba(features.extract_input(w)[None, None, :, :]))
            lp = [np.log(np.clip(a, 1e-12, None)) for a in p]
            acc = lp if acc is None else [a + b for a, b in zip(acc, lp)]
        probs = []
        for a in acc:
            q = np.exp(a / float(len(factors)))
            s = float(q.sum())
            probs.append(q / s if s > 0 else np.full_like(q, 1.0 / q.size))
        return probs
    feat = features.extract_input(wav)
    return s6_infer._first_probs(
        backend.predict_proba(feat[None, None, :, :]))


def evaluate(model_dir, csv_path, tta, thresholds):
    rows = common.read_csv(csv_path)
    base = os.path.dirname(os.path.abspath(csv_path))
    backend, desc = load_model(model_dir)

    n = joint = room_ok = act_ok = par_ok = valid = e2e = 0
    conf_sum = 0.0
    misses = []

    for r in rows:
        truth = (int(r["room_id"]), int(r["action_id"]), int(r["param_id"]))
        rel = r["audio_path"].replace("/", os.sep)
        path = rel if os.path.isabs(rel) else os.path.join(base, rel)
        wav, _sr, _ = s6_infer.load_audio(path)
        probs = probs_tta(backend, wav, tta)
        dec = slots.decode_result(probs[0], probs[1], probs[2],
                                  thresholds=thresholds)
        pred = (dec["room_id"], dec["action_id"], dec["param_id"])

        n += 1
        room_ok += int(pred[0] == truth[0])
        act_ok += int(pred[1] == truth[1])
        par_ok += int(pred[2] == truth[2])
        joint += int(pred == truth)
        valid += int(dec["valid"])
        e2e += int(dec["valid"] and pred == truth)
        conf_sum += float(dec["confidence"])
        if pred != truth:
            misses.append({
                "quota_id": r.get("quota_id", ""), "text": r.get("text", ""),
                "truth": slots.describe(*truth), "pred": slots.describe(*pred),
                "valid": dec["valid"], "reason": dec["reason"],
                "confidence": round(dec["confidence"], 4),
            })

    return {
        "model_dir": model_dir,
        "backend": desc,
        "tta": tta,
        "n": n,
        "joint_valid_acc": round(joint / max(1, n), 4),
        "room_acc": round(room_ok / max(1, n), 4),
        "action_acc": round(act_ok / max(1, n), 4),
        "param_acc": round(par_ok / max(1, n), 4),
        "reject_rate": round(1.0 - valid / max(1, n), 4),
        "e2e_valid_acc": round(e2e / max(1, n), 4),
        "mean_conf": round(conf_sum / max(1, n), 4),
        "misses": misses,
    }


def main():
    ap = argparse.ArgumentParser(description="pilot 固定真实集多模型对照评测")
    ap.add_argument("--csv", required=True, help="real_eval.csv（含三头真值标签）")
    ap.add_argument("--models", action="append", default=[],
                    help="name=model_dir，可重复多个")
    ap.add_argument("--tta", default="1,3", help="逗号分隔，默认 1,3")
    ap.add_argument("--thr", type=float, default=None,
                    help="覆盖三头拒识阈值（默认取 config.THRESHOLDS，0.55）")
    ap.add_argument("--out", default="", help="结果落 JSON")
    args = ap.parse_args()

    thresholds = dict(config.THRESHOLDS)
    if args.thr is not None:
        thresholds = {k: args.thr for k in thresholds}
    ttas = [int(x) for x in args.tta.split(",") if x.strip()]

    results = {}
    for spec in args.models:
        name, mdir = spec.split("=", 1)
        results[name] = {"model_dir": mdir, "runs": []}
        for tta in ttas:
            print(f"\n[{name}] TTA={tta}  {mdir}")
            res = evaluate(mdir, args.csv, tta, thresholds)
            results[name]["runs"].append(res)
            print(
                f"  joint={res['joint_valid_acc']:.3f} room={res['room_acc']:.3f} "
                f"act={res['action_acc']:.3f} par={res['param_acc']:.3f} | "
                f"拒识={res['reject_rate']:.3f} e2e={res['e2e_valid_acc']:.3f} "
                f"mean_conf={res['mean_conf']:.3f}"
            )

    print("\n" + "=" * 78)
    print(f"{'模型':<12}{'TTA':<5}{'joint':<8}{'room':<8}{'action':<8}"
          f"{'param':<8}{'拒识':<8}{'e2e':<8}")
    for name, blob in results.items():
        for r in blob["runs"]:
            print(f"{name:<12}{r['tta']:<5}{r['joint_valid_acc']:<8.3f}"
                  f"{r['room_acc']:<8.3f}{r['action_acc']:<8.3f}"
                  f"{r['param_acc']:<8.3f}{r['reject_rate']:<8.3f}"
                  f"{r['e2e_valid_acc']:<8.3f}")

    if args.out:
        common.write_json(args.out, {"thresholds": thresholds, "results": results})
        print(f"\n结果已写: {args.out}")


if __name__ == "__main__":
    main()
