# -*- coding: utf-8 -*-
"""技能1：TTS 批量语料生成。

输入：槽位定义 + 合法绑定规则 + 音色/语速配置
输出：16 kHz / 16 bit / 单声道 WAV + labels.csv（音频 -> 三头标签）

用法：
    python pipeline/s1_gen_tts.py --dry-run
    python pipeline/s1_gen_tts.py --backend synthetic          # 离线跑通链路
    python pipeline/s1_gen_tts.py --backend edge               # 真实中文 TTS
    python pipeline/s1_gen_tts.py --voices v_f1,v_m1 --rates 1.0 --limit 40

真实 TTS（edge）需要：
    pip install edge-tts
    ffmpeg 在 PATH 中（edge-tts 输出 mp3，需要转成 16 kHz wav）
"""

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import time
import zlib

import audio_io
import common
import config
import slots
import textgen


# ==========================================================================
# 后端探测
# ==========================================================================
def _edge_ready():
    return common.has_module("edge_tts") and shutil.which("ffmpeg") is not None


def _resolve_backend(requested):
    requested = (requested or "auto").lower()
    if requested == "synthetic":
        return "synthetic", ""
    if requested == "edge":
        if not common.has_module("edge_tts"):
            raise SystemExit("edge 后端缺少 edge-tts：pip install edge-tts")
        if shutil.which("ffmpeg") is None:
            raise SystemExit("edge 后端需要 ffmpeg 转 16 kHz wav，请先安装并加入 PATH")
        return "edge", ""
    if requested == "auto":
        if _edge_ready():
            return "edge", ""
        reason = []
        if not common.has_module("edge_tts"):
            reason.append("edge-tts 未安装")
        if shutil.which("ffmpeg") is None:
            reason.append("ffmpeg 不在 PATH")
        return "synthetic", "；".join(reason)
    raise SystemExit(f"未知后端: {requested}（可选 auto/edge/synthetic）")


# ==========================================================================
# 合成
# ==========================================================================
def _rate_tag(rate):
    return f"r{rate:.1f}".replace(".", "p")


def _edge_rate(rate):
    return f"{int(round((float(rate) - 1.0) * 100)):+d}%"


async def _edge_synthesize(text, voice, rate, wav_path, work_dir):
    import edge_tts

    os.makedirs(work_dir, exist_ok=True)
    tag = zlib.crc32(f"{text}|{voice}|{rate}".encode("utf-8"))
    mp3_path = os.path.join(work_dir, f"tmp_{os.getpid()}_{tag}.mp3")
    communicate = edge_tts.Communicate(text, voice, rate=_edge_rate(rate))
    await communicate.save(mp3_path)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", mp3_path,
                "-ar", str(config.SAMPLE_RATE),
                "-ac", str(config.CHANNELS),
                "-sample_fmt", "s16",
                wav_path,
            ],
            check=True,
            capture_output=True,
        )
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)


def _synthetic_synthesize(text, voice, rate, wav_path):
    seed = zlib.crc32(f"{text}|{voice['id']}|{rate}".encode("utf-8")) & 0x7FFFFFFF
    wav = audio_io.synth_speech(
        text,
        pitch=float(voice.get("pitch", 1.0)),
        rate=float(rate),
        seed=seed,
    )
    audio_io.write_wav(wav_path, wav, config.SAMPLE_RATE)


# ==========================================================================
# 计划
# ==========================================================================
def build_plan(args):
    voices = [v for v in config.TTS_VOICES if v["id"] in args.voice_ids]
    missing = set(args.voice_ids) - {v["id"] for v in voices}
    if missing:
        raise SystemExit(f"未知音色: {sorted(missing)}；可选: {[v['id'] for v in config.TTS_VOICES]}")

    texts = list(textgen.iter_text_items(with_fillers=None if not args.no_fillers else False))
    if args.variants > 0:
        texts = [t for t in texts if t["variant_idx"] < args.variants]

    items = []
    for t in texts:
        for voice in voices:
            for rate in args.rates:
                items.append({
                    "text": t["text"],
                    "room_id": t["room_id"],
                    "action_id": t["action_id"],
                    "param_id": t["param_id"],
                    "variant_idx": t["variant_idx"],
                    "voice_id": voice["id"],
                    "voice": voice,
                    "rate": float(rate),
                })

    if args.limit > 0 and len(items) > args.limit:
        # 均匀抽取，保证每个类别都能被覆盖
        step = len(items) / float(args.limit)
        items = [items[min(int(i * step), len(items) - 1)] for i in range(args.limit)]

    for item in items:
        item["audio_path"] = (
            f"wav/{item['room_id']}_{item['action_id']}_{item['param_id']}/"
            f"{item['variant_idx']:02d}_{item['voice_id']}_{_rate_tag(item['rate'])}.wav"
        )
    return items


# ==========================================================================
# 主流程
# ==========================================================================
def run(args):
    backend, backend_note = _resolve_backend(args.backend)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    plan = build_plan(args)
    common.banner(
        f"技能1 TTS 批量生成 | backend={backend} | 音频 {len(plan)} 条 | "
        f"组合 {slots.num_legal_combos()} | 文本 {len({p['text'] for p in plan})}"
    )
    if backend_note:
        print(f"[提示] 已回退到 synthetic：{backend_note}")
        print("       synthetic 只用于验证链路，精度无意义；生产请用 --backend edge。")

    if args.dry_run:
        for p in plan[: min(8, len(plan))]:
            print(
                f"  {p['audio_path']:60s} | {slots.describe(p['room_id'], p['action_id'], p['param_id'])}"
                f" | {p['text']}"
            )
        common.write_json(os.path.join(out_dir, "plan.json"), {
            "backend": backend,
            "backend_note": backend_note,
            "items": [{k: v for k, v in p.items() if k != "voice"} for p in plan],
        })
        print(f"[dry-run] 计划已写入 {os.path.join(out_dir, 'plan.json')}")
        return 0

    rows = []
    failures = []
    made = 0
    reused = 0
    t0 = time.time()

    for idx, item in enumerate(plan):
        wav_path = os.path.join(out_dir, item["audio_path"].replace("/", os.sep))
        try:
            if os.path.exists(wav_path) and not args.overwrite:
                reused += 1
            else:
                os.makedirs(os.path.dirname(wav_path), exist_ok=True)
                if backend == "edge":
                    asyncio.run(_edge_synthesize(
                        item["text"], item["voice"]["edge"], item["rate"],
                        wav_path, os.path.join(out_dir, "_tmp"),
                    ))
                else:
                    _synthetic_synthesize(item["text"], item["voice"], item["rate"], wav_path)
                made += 1

            info = audio_io.check_canonical_wav(wav_path)
            rows.append({
                "audio_path": item["audio_path"],
                "text": item["text"],
                "room_id": item["room_id"],
                "action_id": item["action_id"],
                "param_id": item["param_id"],
                "voice": item["voice_id"],
                "rate": f"{item['rate']:.1f}",
                "variant_idx": item["variant_idx"],
                "backend": backend,
                "duration_sec": f"{info['duration']:.3f}",
            })
        except Exception as exc:  # 单条失败不拖垮整批
            failures.append({"audio_path": item["audio_path"], "text": item["text"], "error": str(exc)})

        if (idx + 1) % max(1, len(plan) // 10) == 0 or idx + 1 == len(plan):
            print(f"  进度 {idx + 1}/{len(plan)}  新合成 {made}  复用 {reused}  失败 {len(failures)}")

    labels_path = os.path.join(out_dir, "labels.csv")
    if not rows:
        if failures:
            common.write_csv(os.path.join(out_dir, "failed.csv"), failures)
        print("[错误] 没有任何音频生成成功，请查看 failed.csv")
        return 1
    common.write_csv(labels_path, rows)

    total_dur = sum(float(r["duration_sec"]) for r in rows)
    per_class = {}
    for r in rows:
        key = f"{r['room_id']}_{r['action_id']}_{r['param_id']}"
        per_class[key] = per_class.get(key, 0) + 1

    stats = {
        "backend": backend,
        "backend_note": backend_note,
        "total": len(rows),
        "synthesized": made,
        "reused": reused,
        "failed": len(failures),
        "total_duration_sec": round(total_dur, 2),
        "avg_duration_sec": round(total_dur / max(1, len(rows)), 3),
        "voices": sorted({r["voice"] for r in rows}),
        "rates": sorted({r["rate"] for r in rows}),
        "num_combos": len(per_class),
        "per_combo": per_class,
        "feature_config": config.FEATURE,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    common.write_json(os.path.join(out_dir, "stats.json"), stats)
    if failures:
        common.write_csv(os.path.join(out_dir, "failed.csv"), failures)

    common.banner(
        f"完成：{len(rows)} 条 wav，{stats['total_duration_sec']} 秒音频，"
        f"失败 {len(failures)} 条，用时 {stats['elapsed_sec']} 秒"
    )
    print(f"  labels : {labels_path}")
    print(f"  stats  : {os.path.join(out_dir, 'stats.json')}")
    if failures:
        print(f"  失败清单: {os.path.join(out_dir, 'failed.csv')}")
        return 1
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="技能1：TTS 批量语料生成（零人工标注）")
    p.add_argument("--out", default=config.S1_OUT, help="输出目录")
    p.add_argument("--backend", default=config.TTS_BACKEND,
                   choices=["auto", "edge", "synthetic"], help="TTS 后端")
    p.add_argument("--voices", default="v_f1,v_m1",
                   help="音色 id，逗号分隔；默认两男两女中的一男一女")
    p.add_argument("--rates", default="1.0",
                   help="基础语速，逗号分隔，如 1.0,0.9,1.1")
    p.add_argument("--variants", type=int, default=0, help="每个组合最多取几种句式，0=全部")
    p.add_argument("--limit", type=int, default=0, help="最多生成多少条（均匀抽样）")
    p.add_argument("--no-fillers", action="store_true", help="不生成带口头词的变体")
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在的 wav")
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不合成")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    args.voice_ids = [v.strip() for v in args.voices.split(",") if v.strip()]
    args.rates = common.parse_float_list(args.rates) or [1.0]
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
