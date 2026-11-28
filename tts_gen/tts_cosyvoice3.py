#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tts_cosyvoice3.py —— 把 CSV 里的短句扩增成多条不同语气/语调的 wav。

本文件只属于 TTS 阶段：读 ../data/ 上游文本产物，写 tts_gen/wav_cosyvoice3/，
不 import text_gen 下的任何模块。所有路径锚定到文件自身位置，从哪个目录启动都能跑。

用法（先看过 README 再跑）：

    # 1) 只打印计划，不加载模型，检查扩增策略是否合理
    python tts_gen/tts_cosyvoice3.py --dry-run --limit 50

    # 2) 真跑，先小样本试水
    python tts_gen/tts_cosyvoice3.py --limit 5

    # 3) 全量（2585 条 × 3~5 = 10370 条）
    python tts_gen/tts_cosyvoice3.py

    # 4) 多卡/多进程分片：4 个进程各跑 1/4
    python tts_gen/tts_cosyvoice3.py --shard 0/4

产物（都在 tts_gen/wav_cosyvoice3/ 下）：
    <桶号>/<行号>_v<序号>_<音色>_<指令标签>.wav
    manifest.csv   每行一条音频，文本→音频的权威对照表
    failed.csv     合成失败的条目（可单独重跑）
    stats.json     分布与耗时统计

设计要点（为什么不这么做会更差）：
1) 一条文本 → 多条音频，文本本身不改。这样 manifest 里 text 是稳定的标签，
   wav 是它在语气维度上的多个实现，正好是 ASR 泛化要的那种样本对。
2) 语气指令只在 CosyVoice3 官方训练过的指令族里抽（详见 instruct_pool.py），
   自由发挥的指令模型没见过，容易被忽略。
3) 每条文本单独播种（seed 由文本 hash 派生），所以同一份 csv 重跑结果一致，
   中断后能 --resume 接着跑，不会重复也不会错位。
4) 每条结果立刻落盘 + 立刻写 manifest，单条失败不影响整批。
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import traceback

# 允许从项目根、从 tts_gen 内部、从任何目录启动：先把本文件所在目录放进 sys.path，
# 否则 python ..\tts_gen\tts_cosyvoice3.py 之外的调用方式会 import 不到 tts_config。
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import tts_config as cfg
import instruct_pool as ip


# ========== CSV 读写 ==========

def read_rows(path, text_column):
    """读取输入 csv。用 stdlib csv 而不是 pandas：room_mask 这类 '1.0;0.0' 字段
    被 pandas 读进来容易变成 float/NaN，原样保留最安全。"""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"{path} 没有表头")
        if text_column not in reader.fieldnames:
            raise SystemExit(f"{path} 缺少列 {text_column!r}，实际列：{reader.fieldnames}")
        rows = [dict(r) for r in reader]
    if not rows:
        raise SystemExit(f"{path} 是空的")
    return rows


def build_unique_texts(rows, text_column):
    """按文本去重。同一句话只合成一次，扩增而不是重复生产。"""
    seen = {}
    unique = []
    for idx, row in enumerate(rows):
        text = (row.get(text_column) or "").strip()
        if not text:
            continue
        if text in seen:
            seen[text]["dup_rows"].append(idx)
            continue
        rec = {"row_id": len(unique), "text": text, "src": row, "dup_rows": [idx]}
        seen[text] = rec
        unique.append(rec)
    if not unique:
        raise SystemExit("没有任何有效文本")
    return unique


def text_seed_tag(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


# ========== 任务计划 ==========

def pick_spk(rng, used_ids):
    """挑音色：优先挑这条文本还没用过的，再按 weight 加权。

    两层是有意的：
      1) 优先未用过 —— 一条文本扩 4 条、如果正好配了男女两个音色，就该 2:2 覆盖，
         而不是随机撒得 4 条全是女声（那这条文本在训练里就没有男声样本了）。
      2) 加权 —— 允许你按需配比（例如男 0.3 / 女 0.7），别名用 weight 控制。
    音色用完了再回到全池加权，不改变整体比例太多。
    """
    pool = cfg.SPK_POOL
    if getattr(cfg, "SPK_STRATEGY", "coverage") == "weight":
        # 严格按 weight 配比：同一条文本里可能 4 条全给同一个音色
        weights = [float(s.get("weight", 1.0)) for s in pool]
        return rng.choices(pool, weights=weights or [1.0] * len(pool), k=1)[0]
    fresh = [s for s in pool if s["id"] not in used_ids]
    cand = fresh or pool
    weights = [float(s.get("weight", 1.0)) for s in cand]
    if sum(weights) <= 0:
        weights = [1.0] * len(cand)
    return rng.choices(cand, weights=weights, k=1)[0]


def plan_jobs(items, weights, pools, variant_weights):
    """为每条文本生成 (instruct, spk, speed) 组合。纯计算，不需要模型。"""
    jobs = []
    for item in items:
        rng = random.Random(f"{cfg.SEED}:{text_seed_tag(item['text'])}")
        n = rng.choices(list(variant_weights.keys()),
                        weights=list(variant_weights.values()), k=1)[0]
        instructs = ip.sample_variants(rng, n, weights, pools)
        used_ids = set()
        for v_idx, ins in enumerate(instructs):
            spk = pick_spk(rng, used_ids)
            used_ids.add(spk["id"])
            speed = cfg.SPEED
            # SPEED_JITTER 是可选的：配置里删掉它、只用 --speed-jitter 也能跑
            jitter = getattr(cfg, "SPEED_JITTER", 0.0)
            if jitter > 0:
                speed = round(rng.uniform(cfg.SPEED - jitter, cfg.SPEED + jitter), 3)
                speed = min(max(speed, 0.5), 2.0)
            jobs.append({
                "row_id": item["row_id"],
                "text": item["text"],
                "variant_idx": v_idx,
                "instruct": ins,
                "spk": spk,
                "speed": speed,
                "src": item["src"],
                "seed_tag": text_seed_tag(item["text"]),
            })
    return jobs


def job_basename(job):
    bucket = job["row_id"] // cfg.FILES_PER_SUBDIR
    return (f"{bucket:04d}/"
            f"{job['row_id']:06d}_v{job['variant_idx']}_"
            f"{job['spk']['id']}_{job['instruct'].tag}.wav")


# ========== manifest ==========

BASE_FIELDS = [
    "wav_relpath", "text", "duration_sec", "rms", "status",
    "variant_idx", "instruct_tag", "instruct_group", "instruct_text",
    "spk_id", "spk_gender", "prompt_wav", "speed", "row_id", "seed_tag",
]


class Manifest:
    """逐条 append 写盘。任何一条合成完就立刻可见，崩溃也不丢已完成的部分。"""

    def __init__(self, path, extra_source_fields, root_dir):
        self.path = path
        self.root_dir = root_dir
        self.fields = BASE_FIELDS + [f"src_{f}" for f in extra_source_fields]

        # 注意：不能直接用 "a" + utf-8-sig 打开。utf-8-sig 的编码器会在写入流的第一笔
        # 数据前吐一个 BOM，追加模式就意味着 BOM 被插到文件中间，Excel/pandas 都会读坏。
        # 所以新建文件时用 utf-8-sig 写表头（让 Excel 认得出 UTF-8），之后一律用 utf-8 追加。
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore").writeheader()
        self._f = open(path, "a", encoding="utf-8", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction="ignore")

    def write(self, job, relpath, duration, rms, status):
        row = {
            "wav_relpath": relpath,
            "text": job["text"],
            "duration_sec": "" if duration is None else f"{duration:.3f}",
            "rms": "" if rms is None else f"{rms:.6f}",
            "status": status,
            "variant_idx": job["variant_idx"],
            "instruct_tag": job["instruct"].tag,
            "instruct_group": job["instruct"].group,
            "instruct_text": job["instruct"].text,
            "spk_id": job["spk"]["id"],
            "spk_gender": job["spk"].get("gender", ""),
            "prompt_wav": job["spk"]["prompt_wav"],
            "speed": job["speed"],
            "row_id": job["row_id"],
            "seed_tag": job["seed_tag"],
        }
        for f in self.fields:
            if f.startswith("src_"):
                row[f] = job["src"].get(f[4:], "")
        self._w.writerow(row)
        self._f.flush()

    def done_keys(self):
        """已在 manifest 里且 wav 真实存在的条目，用于 --resume 跳过。"""
        if not os.path.exists(self.path):
            return set()
        done = set()
        with open(self.path, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rel = r.get("wav_relpath") or ""
                if rel and os.path.exists(os.path.join(self.root_dir, rel.replace("/", os.sep))):
                    done.add(rel)
        return done

    def close(self):
        self._f.close()


# ========== 模型 ==========

def load_model():
    root = cfg.COSYVOICE_ROOT or os.environ.get("COSYVOICE_ROOT", "")
    if root:
        sys.path.insert(0, root)
        sys.path.append(os.path.join(root, "third_party", "Matcha-TTS"))
    try:
        from cosyvoice.cli.cosyvoice import AutoModel
    except ImportError as e:
        raise SystemExit(
            "import cosyvoice 失败。请先克隆 https://github.com/FunAudioLLM/CosyVoice ，"
            "在仓库根目录或通过 COSYVOICE_ROOT / tts_config.COSYVOICE_ROOT 指定位置；"
            f"原始报错：{e}")

    model_dir = cfg.resolve_model_dir()
    print(f"[load] 模型：{model_dir}（首次加载 0.5B 大约 30~90 秒）")
    model = AutoModel(model_dir=model_dir,
                      fp16=cfg.FP16,
                      load_vllm=cfg.LOAD_VLLM,
                      load_trt=cfg.LOAD_TRT)
    print(f"[load] 完成，采样率 {model.sample_rate} Hz")
    check_spk_pool()
    return model


def resolve_spk_pool():
    """把 SPK_POOL 复制一份，另存 prompt_wav_abs 供推理使用。

    关键：**不覆盖 prompt_wav**。manifest 里要写的是配置原值（"refs/spk_a.wav" 这种相对路径），
    绝对路径只在运行时内部用，不进任何产物 —— 否则换个机器、换个挂载点，manifest 就废了。
    必须在 plan_jobs 之前调用，jobs 才会持有带 prompt_wav_abs 的 dict。
    """
    resolved = []
    for spk in cfg.SPK_POOL:
        item = dict(spk)
        item["prompt_wav_abs"] = cfg.resolve_path(spk["prompt_wav"])
        resolved.append(item)
    cfg.SPK_POOL = resolved


def check_spk_pool():
    """参考音频是 zero-shot 的唯一条件，出错要在这里就炸，而不是跑到第 500 条。"""
    try:
        import torchaudio
    except ImportError:
        print("[warn] 未装 torchaudio，跳过参考音频体检")
        return
    for spk in cfg.SPK_POOL:
        p = spk["prompt_wav_abs"]
        if not os.path.exists(p):
            raise SystemExit(f"参考音频不存在：{p}（配置里写的是 {spk['prompt_wav']}）")
        info = torchaudio.info(p)
        dur = info.num_frames / info.sample_rate
        note = ""
        if dur > 30:
            raise SystemExit(f"{p} 时长 {dur:.1f}s > 30s，CosyVoice 的 speech token 提取会 assert 失败")
        if dur < 1.5:
            note = "  偏短，音色/韵律参考可能不稳，建议 3~10s"
        elif dur > 10:
            note = "  偏长，每次推理都要重算特征，建议裁到 3~10s"
        print(f"[spk] {spk['id']}: {dur:.2f}s  {info.sample_rate}Hz  ch={getattr(info, 'channels', '?')}{note}")


def _patch_frontend_for_cache(model):
    """让 zero_shot 命中 spk2info 缓存时，仍用当前 prompt_text 重新 token 化。

    背景：frontend_instruct2 把「指令文本」当 prompt_text 传给 frontend_zero_shot。
    CosyVoice 原版命中缓存时直接复用注册时存的 prompt_text，会导致运行时的指令被
    覆盖、所有句子都说成同一条指令。这里缓存只复用语音特征（speech_feat /
    speech_token / embedding，这才是每次重算 ~180ms 的慢部分），prompt_text 每次
    重新 token 化（tokenizer.encode 很快），既省时间又保留指令的逐条变化。
    """
    fe = model.frontend
    orig = fe.frontend_zero_shot

    def patched(tts_text, prompt_text, prompt_wav, resample_rate, zero_shot_spk_id):
        if zero_shot_spk_id and zero_shot_spk_id in fe.spk2info:
            tts_text_token, tts_text_token_len = fe._extract_text_token(tts_text)
            model_input = {**fe.spk2info[zero_shot_spk_id]}
            prompt_text_token, prompt_text_token_len = fe._extract_text_token(prompt_text)
            model_input["prompt_text"] = prompt_text_token
            model_input["prompt_text_len"] = prompt_text_token_len
            model_input["text"] = tts_text_token
            model_input["text_len"] = tts_text_token_len
            return model_input
        return orig(tts_text, prompt_text, prompt_wav, resample_rate, zero_shot_spk_id)

    fe.frontend_zero_shot = patched


def register_cached_speakers(model):
    """把每个参考音的语音特征预计算进 model.frontend.spk2info，推理时按 id 复用。

    只缓存语音特征（campplus 声纹 + speech_tokenizer + feat_extractor），
    不缓存文本 token —— 后者由 _patch_frontend_for_cache 保证每次重新生成。
    某个音色缓存失败时打印警告并跳过，synthesize 会自动退化为每次重算，不影响产出。
    """
    for spk in cfg.SPK_POOL:
        sid = spk["id"]
        try:
            model.add_zero_shot_spk("", spk["prompt_wav_abs"], sid)
            print(f"[cache] 参考音特征已缓存: {sid}（{spk['prompt_wav']}）")
        except Exception as e:
            print(f"[cache] 跳过 {sid} 特征缓存（将退化为每次重算）：{type(e).__name__}: {e}")


def synthesize(model, job):
    """一次 instruct2 合成 → 单条 wav。

    inference_instruct2 是生成器：文本若被切句会 yield 多个 chunk，
    必须按时间轴拼回一条完整音频，否则一条文本会散成好几个文件。
    """
    import torch

    pieces = []
    # 命中缓存（register_cached_speakers 注册过）则按 id 复用语音特征，否则传空串退化为重算
    spk_id = job["spk"].get("id", "")
    fe = getattr(model, "frontend", None)
    if not (fe is not None and hasattr(fe, "spk2info") and spk_id in fe.spk2info):
        spk_id = ""
    for out in model.inference_instruct2(
            job["text"],
            job["instruct"].text,
            job["spk"]["prompt_wav_abs"],
            zero_shot_spk_id=spk_id,
            stream=False,
            speed=job["speed"],
            text_frontend=cfg.TEXT_FRONTEND):
        speech = out["tts_speech"]
        if speech.dim() == 1:
            speech = speech.unsqueeze(0)
        pieces.append(speech.detach().cpu())

    if not pieces:
        raise RuntimeError("模型没有返回任何音频")

    wav = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
    duration = wav.shape[1] / model.sample_rate
    rms = float(wav.pow(2).mean().sqrt())
    return wav, duration, rms


# ========== GPU 显存缓存策略 ==========
# CosyVoice 的 tts() 每合成一条都会 torch.cuda.empty_cache() + 当前流同步。
# 1 万条就是 1 万次分配器清空：cudaFree 之后再 cudaMalloc，纯属固定损耗。
# 24G 卡实测峰值只有 5G 左右，这里默认把它降成"跑完全程再清"（EMPTY_CACHE_EVERY=0
# 表示模型内部的逐条清空也一起禁用），需要时可以每 N 条主动清一次。
EMPTY_CACHE_EVERY = 0


def install_empty_cache_policy(every):
    """把 torch.cuda.empty_cache 换成受控版本。

    every <= 0：全局置空（含 CosyVoice 内部调用），只在 OOM 重试时手动清；
    every > 0 ：模型内部不再逐条清，改成我们每 N 条主动清一次。
    """
    global EMPTY_CACHE_EVERY
    EMPTY_CACHE_EVERY = max(0, int(every))
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    if not hasattr(torch.cuda, "_wiz_orig_empty_cache"):
        torch.cuda._wiz_orig_empty_cache = torch.cuda.empty_cache
    if EMPTY_CACHE_EVERY == 0:
        torch.cuda.empty_cache = lambda *a, **k: None
        print("[perf] 已禁用逐条 torch.cuda.empty_cache（显存充足时建议保持）")
    else:
        torch.cuda.empty_cache = torch.cuda._wiz_orig_empty_cache
        print(f"[perf] 模型内部不再逐条清显存，改为每 {EMPTY_CACHE_EVERY} 条主动清一次")


def _empty_cache():
    """调用未被 patch 的原始 empty_cache（OOM 重试 / 周期性清理用）。"""
    try:
        import torch
    except ImportError:
        return
    fn = getattr(torch.cuda, "_wiz_orig_empty_cache", None)
    if fn is not None:
        fn()


# ========== 单条结果记账 ==========

def record_failure(job, rel, reason, stats, fw, ff):
    stats["fail"] += 1
    fw.writerow({"wav_relpath": rel, "row_id": job["row_id"],
                 "variant_idx": job["variant_idx"],
                 "instruct_tag": job["instruct"].tag,
                 "text": job["text"], "reason": reason})
    ff.flush()


def record_success(job, rel, wav, duration, rms, sample_rate, out_dir, stats, mf, fw, ff):
    """质检 → 落盘 → 写 manifest。只记录不丢弃（DROP_OUT_OF_RANGE 可改）。"""
    flags = []
    if duration < cfg.MIN_DURATION:
        flags.append(f"too_short({duration:.2f}s)")
    if duration > cfg.MAX_DURATION:
        flags.append(f"too_long({duration:.2f}s)")
    if rms < cfg.MIN_RMS:
        flags.append(f"silent(rms={rms:.2e})")

    if flags and cfg.DROP_OUT_OF_RANGE:
        record_failure(job, rel, "|".join(flags), stats, fw, ff)
        return

    abs_path = os.path.join(out_dir, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    try:
        import torchaudio
        torchaudio.save(abs_path, wav, sample_rate)
    except Exception as e:
        record_failure(job, rel, f"save: {e}", stats, fw, ff)
        return

    status = "ok" if not flags else "warn"
    mf.write(job, rel, duration, rms, status)
    stats["ok"] += 1
    if flags:
        stats["warn"] += 1
        print(f"[warn] {rel} -> {'|'.join(flags)}")
    stats["group_counter"][job["instruct"].group] = stats["group_counter"].get(job["instruct"].group, 0) + 1
    stats["tag_counter"][job["instruct"].tag] = stats["tag_counter"].get(job["instruct"].tag, 0) + 1


def run_parallel(model, jobs, out_dir, skip, stats, mf, fw, ff, concurrency):
    """多线程并发合成 + 单线程有序写盘。

    为什么要并发：model.tts 里 LLM 在独立 CUDA stream 上解码，token2wav 在默认流上跑，
    单线程时两段是串行的；开 N 个线程能让"这一条的 LLM"和"上一条的 flow/hift"重叠。
    开了 vLLM 后，多个线程同时投请求，才能让引擎真正合批。
    为什么写盘要单线程：wav 落盘 + manifest 追加必须串行，且要保持 manifest 行序
    与 jobs 顺序一致（下游按行号对账），所以结果先在 writer 里按 idx 排队。
    """
    import threading
    from queue import Queue, Empty

    n_jobs = len(jobs)
    skipped = [job_basename(job) in skip for job in jobs]
    stats["skip"] = sum(skipped)

    # 同一 (音色, 指令) 连续派发：并发时在飞的请求共享长指令前缀，
    # vLLM 的前缀缓存更容易命中，frontend 的 prompt 特征也一致。
    work = Queue()
    for i in sorted(range(n_jobs), key=lambda i: (jobs[i]["spk"]["id"],
                                                  jobs[i]["instruct"].tag)):
        if not skipped[i]:
            work.put(i)

    results = Queue(maxsize=max(8, concurrency * 2))
    end_token = (None,) * 7

    def worker():
        try:
            while True:
                try:
                    idx = work.get_nowait()
                except Empty:
                    break
                job = jobs[idx]
                rel = job_basename(job)
                wav, duration, rms, last_err = None, None, None, ""
                for attempt in range(cfg.MAX_RETRY + 1):
                    try:
                        wav, duration, rms = synthesize(model, job)
                        break
                    except Exception as e:  # 单条失败不能拖垮整批
                        last_err = f"{type(e).__name__}: {e}"
                        if attempt < cfg.MAX_RETRY:
                            print(f"[retry {attempt + 1}] row {job['row_id']} "
                                  f"{job['instruct'].tag}: {last_err}")
                            _empty_cache()
                            time.sleep(1.0)
                        else:
                            wav = None
                            if "out of memory" in last_err.lower():
                                print(f"[fatal] 显存不足：row {job['row_id']}，"
                                      f"建议调低 --concurrency 或加 --fp16")
                results.put((idx, rel, job, wav, duration, rms,
                             "" if wav is not None else last_err))
        finally:
            results.put(end_token)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()

    t0 = time.time()
    pending = {}
    next_idx = 0
    finished = 0
    ended = 0
    total_todo = n_jobs - stats["skip"]

    def flush_ready():
        nonlocal next_idx, finished
        while True:
            while next_idx < n_jobs and skipped[next_idx]:
                next_idx += 1
            if next_idx not in pending:
                return
            idx, rel, job, wav, duration, rms, err = pending.pop(next_idx)
            if wav is None:
                record_failure(job, rel, err, stats, fw, ff)
            else:
                record_success(job, rel, wav, duration, rms, model.sample_rate,
                               out_dir, stats, mf, fw, ff)
            next_idx += 1
            finished += 1
            if EMPTY_CACHE_EVERY > 0 and finished % EMPTY_CACHE_EVERY == 0:
                _empty_cache()
            if finished % 50 == 0 or finished == total_todo:
                elapsed = time.time() - t0
                rate = finished / elapsed if elapsed > 0 else 0
                eta = (total_todo - finished) / rate if rate > 0 else 0
                print(f"[{finished}/{total_todo}] ok={stats['ok']} fail={stats['fail']} "
                      f"skip={stats['skip']} {rate:.2f} 条/s 剩余约 {eta / 60:.1f} 分钟",
                      flush=True)

    while ended < concurrency:
        item = results.get()
        if item[0] is None:
            ended += 1
            continue
        pending[item[0]] = item
        flush_ready()
    flush_ready()
    if pending:
        # 正常不会走到：只可能是某个 idx 的 worker 没投递结果
        raise SystemExit(f"还有 {len(pending)} 条结果没按序写出，检查并发是否异常退出")


# ========== 主流程 ==========

def main(argv=None):
    ap = argparse.ArgumentParser(description="用 CosyVoice3 把 CSV 短句扩增成多语气 wav")
    ap.add_argument("--csv", default=cfg.INPUT_CSV)
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条唯一文本（0 表示全部）")
    ap.add_argument("--offset", type=int, default=0, help="从第 N 条唯一文本开始")
    ap.add_argument("--shard", default="", help="分片，形如 0/4：只处理 row_id %% 4 == 0 的文本")
    ap.add_argument("--resume", action="store_true", help="跳过 manifest 里已有且 wav 存在的条目")
    ap.add_argument("--dry-run", action="store_true", help="只输出计划与统计，不加载模型、不合成")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--variants", default="", help="覆盖扩增条数范围，如 3-5 或 4")
    ap.add_argument("--include-dialect", action="store_true", help="打开方言族（默认关）")
    ap.add_argument("--dialect-weight", type=float, default=0.15)
    ap.add_argument("--extra-instruct-file", default="",
                    help="自定义指令文件，一行一条（不带 You are a helpful assistant. 前缀）")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--speed-jitter", type=float, default=None)
    ap.add_argument("--text-frontend", action="store_true",
                    help="启用文本规整（会把数字/符号读化，可能让 wav 与 csv 文本不一致）")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--vllm", action="store_true",
                    help="用 vLLM 引擎跑 LLM 段（合批解码；首次会把 LLM 导出到 <model>/vllm，耗时数分钟）")
    ap.add_argument("--trt", action="store_true",
                    help="flow decoder 走 TensorRT（首次现场构建 engine，很慢；需要装 tensorrt）")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="并发合成线程数，1 表示原来的串行路径；建议配合 --vllm 用 4~8")
    ap.add_argument("--empty-cache-every", type=int, default=0,
                    help="每 N 条主动清一次显存缓存；0 表示全程不清（含模型内部的逐条清空）")
    ap.add_argument("--shutdown-after", action="store_true",
                    default=getattr(cfg, "SHUTDOWN_AFTER", False),
                    help="全部跑完后延迟关机（离线批处理机用）；--dry-run 时自动忽略")
    ap.add_argument("--shutdown-delay", type=int,
                    default=getattr(cfg, "SHUTDOWN_DELAY_SEC", 60),
                    help="延迟多少秒再关机，留出取消时间（Windows 可 shutdown /a 撤销）")
    args = ap.parse_args(argv)

    # ---- 配置覆盖 ----
    cfg.OUT_DIR = args.out_dir or cfg.OUT_DIR
    if args.seed is not None:
        cfg.SEED = args.seed
    if args.speed is not None:
        cfg.SPEED = args.speed
    if args.speed_jitter is not None:
        cfg.SPEED_JITTER = args.speed_jitter
    if args.text_frontend:
        cfg.TEXT_FRONTEND = True
    if args.fp16:
        cfg.FP16 = True
    if args.vllm:
        cfg.LOAD_VLLM = True
    if args.trt:
        cfg.LOAD_TRT = True
    if args.concurrency < 1:
        raise SystemExit(f"--concurrency 必须 >= 1，收到 {args.concurrency}")
    cfg.SHUTDOWN_AFTER = args.shutdown_after
    cfg.SHUTDOWN_DELAY_SEC = args.shutdown_delay
    if args.dry_run and cfg.SHUTDOWN_AFTER:
        print("[shutdown] --dry-run 不做真实合成，忽略关机选项")
        cfg.SHUTDOWN_AFTER = False
    if args.include_dialect:
        cfg.GROUP_WEIGHTS["dialect"] = args.dialect_weight
    if args.variants:
        if "-" in args.variants:
            lo, hi = args.variants.split("-", 1)
            cfg.VARIANT_MIN, cfg.VARIANT_MAX = int(lo), int(hi)
        else:
            cfg.VARIANT_MIN = cfg.VARIANT_MAX = int(args.variants)
        cfg.VARIANT_WEIGHTS = {k: v for k, v in cfg.VARIANT_WEIGHTS.items()
                               if cfg.VARIANT_MIN <= k <= cfg.VARIANT_MAX}
        if not cfg.VARIANT_WEIGHTS:
            cfg.VARIANT_WEIGHTS = {cfg.VARIANT_MIN: 1.0}

    cfg.validate()
    resolve_spk_pool()

    # ---- 指令池 ----
    extras = []
    if args.extra_instruct_file:
        with open(args.extra_instruct_file, "r", encoding="utf-8-sig") as f:
            extras = [l.strip() for l in f if l.strip()]
        cfg.GROUP_WEIGHTS["extra"] = cfg.GROUP_WEIGHTS.get("extra", 0) or 0.1
    pools = ip.build_pools(extras)
    weights = ip.normalize_weights(cfg.GROUP_WEIGHTS, pools)

    # 指令总量不够时，n 会被压到池容量（sample_variants 里 budget 那道限制），
    # 结果就是"每条文本的扩增条数少于预期"，而且不报错。这里提前把话说清楚。
    budget = sum(len(pools[g]) for g in weights)
    if budget < cfg.VARIANT_MIN:
        print(f"[warn] 可用指令只有 {budget} 条（{list(weights)}），少于 VARIANT_MIN="
              f"{cfg.VARIANT_MIN}，每条文本实际只会生成 {budget} 条。"
              f"想保留多样性请打开更多指令族，或调低 VARIANT_MIN。")

    # ---- 输入 ----
    rows = read_rows(args.csv, cfg.TEXT_COLUMN)
    items = build_unique_texts(rows, cfg.TEXT_COLUMN)

    if args.shard:
        si, sn = args.shard.split("/")
        si, sn = int(si), int(sn)
        items = [it for it in items if it["row_id"] % sn == si]
    items = items[args.offset:]
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("筛选后没有待处理文本，检查 --limit/--offset/--shard")

    jobs = plan_jobs(items, weights, pools, cfg.resolve_variant_weights())

    # ---- 输出目录 ----
    out_dir = cfg.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    extra_fields = [f for f in rows[0].keys() if f != cfg.TEXT_COLUMN]

    def _shown(p):
        """日志里优先显示相对项目根的路径，别在外面贴整条绝对路径。"""
        try:
            rel = os.path.relpath(p, cfg.PROJECT_ROOT)
        except ValueError:  # Windows 跨盘符
            return p
        return p if rel.startswith("..") else rel

    print(f"[plan] csv={_shown(args.csv)}  原始行={len(rows)}  唯一文本={len(items)}")
    genders = {}
    for s in cfg.SPK_POOL:
        g = s.get("gender") or "未标注"
        genders[g] = genders.get(g, 0) + 1
    print(f"[plan] 待合成音频={len(jobs)}  参考音色={len(cfg.SPK_POOL)}"
          f"（{ '，'.join(f'{k}×{v}' for k, v in genders.items()) }）"
          f"  选色策略={getattr(cfg, 'SPK_STRATEGY', 'coverage')}  "
          f"指令族权重={ {k: round(v, 3) for k, v in weights.items()} }")

    # 计划里的音色分布 vs 音色池配置：这两个数对不上，就是"配了三个音色但只出一种声"的现场。
    plan_spk = {}
    for job in jobs:
        plan_spk[job["spk"]["id"]] = plan_spk.get(job["spk"]["id"], 0) + 1
    total = len(jobs) or 1
    print("[plan] 计划内音色分布：" + "  ".join(
        f"{k}={v}({v / total * 100:.1f}%)" for k, v in sorted(plan_spk.items())))
    print("[plan] 前 8 条计划：" + "  ".join(
        f"{j['row_id']}#{j['variant_idx']}:{j['spk']['id']}" for j in jobs[:8]))
    if len(plan_spk) < len(cfg.SPK_POOL):
        unused = sorted({s["id"] for s in cfg.SPK_POOL} - set(plan_spk))
        print(f"[warn] 有音色一条都没排上：{unused}（检查 SPK_STRATEGY / weight 是否为 0）")
    for s in cfg.SPK_POOL:
        if s.get("prompt_wav") and not os.path.exists(s.get("prompt_wav_abs") or s["prompt_wav"]):
            print(f"[warn] 参考音频不存在：{s['id']} -> {s['prompt_wav']}")

    if args.dry_run:
        plan_path = os.path.join(out_dir, "manifest_dryrun.csv")
        if os.path.exists(plan_path):
            os.remove(plan_path)  # dry-run 每次覆盖，避免多次试策略时行数被叠加
        mf = Manifest(plan_path, extra_fields, out_dir)
        counters = {}
        for job in jobs:
            mf.write(job, job_basename(job), None, None, "dry_run")
            key = (job["instruct"].group, job["instruct"].tag)
            counters[key] = counters.get(key, 0) + 1
        mf.close()
        print(f"[dry-run] 计划已写入 {plan_path}")
        print("[dry-run] 指令分布：")
        for (g, t), c in sorted(counters.items(), key=lambda kv: -kv[1]):
            print(f"    {g:<8} {t:<14} {c:>6}  ({c / len(jobs) * 100:.1f}%)")
        print("[dry-run] 未加载模型、未生成音频。确认策略后去掉 --dry-run 再跑。")
        return 0

    # ---- 模型 ----
    install_empty_cache_policy(args.empty_cache_every)
    if cfg.LOAD_VLLM:
        print("[load] 已启用 vLLM（LLM 段合批解码）；首次运行会导出 <model>/vllm，耗时数分钟")
    if args.concurrency > 1:
        print(f"[run] 并发 {args.concurrency} 线程：LLM 解码与该批的 flow/hift 重叠执行，"
              f"manifest 仍按计划顺序写出")
    model = load_model()
    _patch_frontend_for_cache(model)
    register_cached_speakers(model)

    mf = Manifest(os.path.join(out_dir, cfg.MANIFEST_NAME), extra_fields, out_dir)
    failed_path = os.path.join(out_dir, cfg.FAILED_NAME)
    if not os.path.exists(failed_path) or os.path.getsize(failed_path) == 0:
        with open(failed_path, "w", encoding="utf-8-sig", newline="") as f0:
            csv.DictWriter(f0, fieldnames=["wav_relpath", "row_id", "variant_idx",
                                           "instruct_tag", "text", "reason"]).writeheader()
    ff = open(failed_path, "a", encoding="utf-8", newline="")
    fw = csv.DictWriter(ff, fieldnames=["wav_relpath", "row_id", "variant_idx",
                                        "instruct_tag", "text", "reason"], extrasaction="ignore")

    skip = mf.done_keys() if args.resume else set()

    stats = {"total": len(jobs), "ok": 0, "skip": 0, "fail": 0,
             "warn": 0, "start": time.time(), "group_counter": {}, "tag_counter": {}}
    t0 = time.time()

    print(f"[run] 开始合成，resume 跳过 {len(skip)} 条")
    if args.concurrency > 1:
        run_parallel(model, jobs, out_dir, skip, stats, mf, fw, ff, args.concurrency)
    else:
        for n, job in enumerate(jobs, 1):
            rel = job_basename(job)
            if rel in skip:
                stats["skip"] += 1
                continue

            wav, duration, rms, last_err = None, None, None, ""
            for attempt in range(cfg.MAX_RETRY + 1):
                try:
                    wav, duration, rms = synthesize(model, job)
                    break
                except Exception as e:  # 单条失败不能拖垮整批
                    last_err = f"{type(e).__name__}: {e}"
                    if attempt < cfg.MAX_RETRY:
                        print(f"[retry {attempt + 1}] row {job['row_id']} "
                              f"{job['instruct'].tag}: {last_err}")
                        _empty_cache()
                        time.sleep(1.0)
                    else:
                        wav = None
                        if "out of memory" in last_err.lower():
                            print("[fatal] 显存不足，建议 --fp16 或调低 --concurrency")
                            traceback.print_exc()

            if wav is None:
                record_failure(job, rel, last_err, stats, fw, ff)
            else:
                record_success(job, rel, wav, duration, rms, model.sample_rate,
                               out_dir, stats, mf, fw, ff)
                if EMPTY_CACHE_EVERY > 0 and (stats["ok"] + stats["fail"]) % EMPTY_CACHE_EVERY == 0:
                    _empty_cache()

            if n % 50 == 0 or n == len(jobs):
                done = stats["ok"] + stats["fail"] + stats["skip"]
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (len(jobs) - done) / rate if rate > 0 else 0
                print(f"[{n}/{len(jobs)}] ok={stats['ok']} fail={stats['fail']} "
                      f"skip={stats['skip']} {rate:.2f} 条/s 剩余约 {eta / 60:.1f} 分钟")

    mf.close()
    ff.close()

    stats["elapsed_sec"] = round(time.time() - stats.pop("start"), 1)
    stats["weights"] = weights
    stats["config"] = {
        # 只写配置原值：模型目录不写解析后的绝对路径，音色池也不带 prompt_wav_abs，
        # 否则 stats.json 里就混进了 D:\... 这种换台机器就读不对的路径。
        "model_dir": cfg.MODEL_DIR, "text_frontend": cfg.TEXT_FRONTEND,
        "speed": cfg.SPEED, "seed": cfg.SEED,
        "spk_pool": [{k: s.get(k) for k in ("id", "gender", "weight", "prompt_wav")}
                     for s in cfg.SPK_POOL],
        "spk_strategy": getattr(cfg, "SPK_STRATEGY", "coverage"),
        "variant_weights": cfg.VARIANT_WEIGHTS,
        "concurrency": args.concurrency, "vllm": cfg.LOAD_VLLM,
        "trt": cfg.LOAD_TRT, "empty_cache_every": EMPTY_CACHE_EVERY,
    }
    with open(os.path.join(out_dir, cfg.STATS_NAME), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n完成：ok={stats['ok']} warn={stats['warn']} fail={stats['fail']} "
          f"skip={stats['skip']} 用时 {stats['elapsed_sec']}s")
    print(f"manifest: {os.path.join(out_dir, cfg.MANIFEST_NAME)}")
    return 0 if stats["fail"] == 0 else 1


def schedule_shutdown(delay_sec):
    """延迟关机。只由 main() 正常返回后的入口代码调用。

    语义刻意收紧：中途异常（模型加载失败、Ctrl+C）不会走到这里，机器不会被关掉——
    否则一次配置错误就把机器带走了，连日志都没法查。
    """
    delay_sec = int(delay_sec)
    if delay_sec < 0:
        print("[shutdown] 延迟为负，忽略")
        return
    if os.name == "nt":
        # Windows 的 /t 单位是秒
        cmd = f'shutdown /s /t {delay_sec}'
        print(f"[shutdown] {delay_sec} 秒后关机；要取消请执行：shutdown /a")
    else:
        # POSIX 的 shutdown 只支持分钟粒度，向上取整
        minutes = max(1, (delay_sec + 59) // 60)
        cmd = f'shutdown -h +{minutes}'
        print(f"[shutdown] {minutes} 分钟后关机；要取消请执行：shutdown -c")
    rc = os.system(cmd)
    if rc != 0:
        print(f"[shutdown] 关机命令执行失败（返回码 {rc}），可能需要管理员/root 权限")
    else:
        print("[shutdown] 关机已排入计划")


if __name__ == "__main__":
    code = main()
    # 放在 sys.exit 之前：sys.exit 会抛 SystemExit 立刻终止，写在它后面就是死代码。
    if getattr(cfg, "SHUTDOWN_AFTER", False):
        schedule_shutdown(getattr(cfg, "SHUTDOWN_DELAY_SEC", 60))
    sys.exit(code)
