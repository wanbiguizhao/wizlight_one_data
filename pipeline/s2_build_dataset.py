# -*- coding: utf-8 -*-
"""技能2：数据集构建与增强。

输入：技能1 的 wav + labels.csv
输出：train/val/test 的 fbank 特征与三头标签、int8 量化校准集、
      数据统计、C 侧特征查找表。

关键点
------
* 特征参数与 ESP32 C 代码严格同参，并导出 fbank_tables.h；
* 数据增强在「波形域」做（加噪/混响/音量/变速）再做 Fbank，
  比直接往 Fbank 上加高斯噪声更接近真实信道；
* 按「文本」分组划分 8:1:1，避免同一句话的不同音色/语速同时进训练和测试；
* 负样本 = 白噪/粉噪/静音/无关人声（babble），三头都标 INVALID；
* 校准集从训练集分层随机抽取，默认 300 条（200~500 均可）；
* 特征逐条写进 .npy 的 memmap，不在内存里堆 list，峰值内存与样本数无关
  （8930 条 + 2 份增强在 2 GB 的容器里也能跑完，实测 300 条约 64 MB）。
"""

import argparse
import collections
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import audio_io
import common
import config
import features
import slots
import textgen


# ==========================================================================
# 读取 / 校验
# ==========================================================================
def load_label_rows(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"标签文件不存在: {path}\n"
            f"先运行技能1，例如: python pipeline/s1_gen_tts.py --backend synthetic"
        )
    rows = common.read_csv(path)
    if not rows:
        raise SystemExit(f"标签文件为空: {path}")
    for r in rows:
        for key in ("room_id", "action_id", "param_id"):
            r[key] = int(r[key])
        if not slots.is_binding_valid(r["action_id"], r["param_id"]):
            raise SystemExit(
                f"标签文件存在非法绑定: {r['audio_path']} "
                f"action={r['action_id']} param={r['param_id']}"
            )
    return rows


def _audio_abspath(labels_dir, audio_path):
    return os.path.join(labels_dir, audio_path.replace("/", os.sep))


def probe_audio(path):
    """计划阶段探测一条音频是否可用，返回 (ok, reason)。

    只读不写。损坏的 wav 不应该让整批数据集构建失败，所以这里提前把
    「读不出来 / 格式不对 / 短于一个分析窗 / 采样点含 NaN」的文件挑出来。
    """
    if not os.path.exists(path):
        return False, "文件不存在"
    try:
        audio_io.check_canonical_wav(path)
        wav, _ = audio_io.read_wav(path)
        if wav.size < config.FEATURE["win_length"]:
            return False, f"音频过短（{wav.size} 点，至少需要 {config.FEATURE['win_length']} 点）"
        if not np.isfinite(wav).all():
            return False, "采样点含 NaN/Inf"
        return True, ""
    except Exception as exc:       # 损坏/截断/格式异常都走这里
        return False, f"{type(exc).__name__}: {exc}"


# ==========================================================================
# 划分：按文本分组
# ==========================================================================
def assign_text_splits(rows, rng, ratios=None, locked=None):
    """同一句文本的所有音色/语速/增强版本只进同一个 split。

    ``locked``（text -> split）是上一次构建留下的划分表。新增数据时如果
    重新洗牌，同一句话可能从 test 挪进 train：测试集整体换了一批句子，
    前后两次的指标就不再有可比性（看起来变好/变差一半来自换卷子）。
    所以已有文本一律沿用旧划分，只给**新文本**分配名额。
    """
    ratios = ratios or config.SPLIT
    locked = locked or {}
    by_class = collections.defaultdict(dict)   # key -> {text: None}
    for r in rows:
        key = (r["room_id"], r["action_id"], r["param_id"])
        by_class[key].setdefault(r["text"], None)

    split_of_text = dict(locked)               # 先继承旧划分
    for key in sorted(by_class):
        texts = sorted(by_class[key].keys())
        fresh = [t for t in texts if t not in locked]
        if not fresh:
            continue
        rng.shuffle(fresh)
        n = len(texts)
        want_val = want_test = 0
        if n >= 3:
            want_val = max(1, int(round(n * ratios["val"])))
            want_test = max(1, int(round(n * ratios["test"])))
            if want_val + want_test > n - 1:    # 至少给训练集留 1 句
                want_val = want_test = 1
        have_val = sum(1 for t in texts if split_of_text.get(t) == "val")
        have_test = sum(1 for t in texts if split_of_text.get(t) == "test")
        for text in fresh:
            if have_val < want_val:
                split_of_text[text], have_val = "val", have_val + 1
            elif have_test < want_test:
                split_of_text[text], have_test = "test", have_test + 1
            else:
                split_of_text[text] = "train"
    return split_of_text


def select_calibration_indices(y, n_calib, rng):
    """从训练集按类别分层抽取校准样本，尽量让每个类别都被覆盖。"""
    groups = collections.defaultdict(list)
    for idx, label in enumerate(map(tuple, np.asarray(y).tolist())):
        groups[label].append(idx)
    keys = sorted(groups)
    total = len(y)
    n_calib = min(n_calib, total)

    if n_calib >= len(keys):
        alloc = {}
        for key in keys:
            alloc[key] = max(1, int(round(n_calib * len(groups[key]) / float(total))))
        # 修正总数：超了就按类别从大到小减，少了就随机补
        while sum(alloc.values()) > n_calib:
            key = max(alloc, key=lambda k: alloc[k] if alloc[k] > 1 else -1)
            if alloc[key] <= 1:
                break
            alloc[key] -= 1
        picked = []
        for key in keys:
            take = min(alloc[key], len(groups[key]))
            if take > 0:
                picked.extend(rng.choice(groups[key], size=take, replace=False).tolist())
    else:
        chosen = rng.choice(len(keys), size=n_calib, replace=False)
        picked = [int(rng.choice(groups[keys[i]])) for i in chosen]

    picked = list(dict.fromkeys(picked))
    if len(picked) < n_calib:
        pool = [i for i in range(total) if i not in set(picked)]
        extra = rng.choice(pool, size=min(n_calib - len(picked), len(pool)), replace=False)
        picked.extend(int(i) for i in extra)
    return np.sort(np.asarray(picked[:n_calib], dtype=np.int64))


# ==========================================================================
# 负样本
# ==========================================================================
def _make_babble(rng, duration):
    """几句无关人声叠在一起，模拟背景交谈。"""
    n = int(duration * config.SAMPLE_RATE)
    mix = np.zeros(n, dtype=np.float32)
    texts = [t["text"] for t in textgen.iter_text_items()]
    for k in range(3):
        text = texts[int(rng.integers(0, len(texts)))]
        speech = audio_io.synth_speech(
            text,
            pitch=float(rng.uniform(0.8, 1.25)),
            rate=float(rng.uniform(0.85, 1.15)),
            seed=int(rng.integers(0, 2 ** 31 - 1)),
        )
        start = int(rng.uniform(0, max(0, n - len(speech))))
        end = min(n, start + len(speech))
        mix[start:end] += speech[: end - start] * float(rng.uniform(0.25, 0.6))
    mix += audio_io.synth_noise("pink", duration, seed=int(rng.integers(0, 10 ** 6))) * 0.15
    return audio_io.peak_normalize(mix, 0.6)


def ensure_negatives(out_dir, count, rng, reuse=True):
    """生成/复用负样本 wav，返回 [{audio_path, text, kind}]。

    复用前要逐条校验文件本身：清单（negatives.csv）在、wav 却是 0 字节或
    被截断时，直接复用等于把负样本整批丢光（probe 阶段会全部跳过），
    所以这里发现任何一条不可用就整批重新生成。
    """
    neg_dir = os.path.join(out_dir, "negatives")
    manifest = os.path.join(neg_dir, "negatives.csv")
    if reuse and os.path.exists(manifest):
        rows = common.read_csv(manifest)
        if len(rows) >= count:
            broken = 0
            for r in rows[:count]:
                ok, _ = probe_audio(os.path.join(neg_dir, r["audio_path"]))
                if not ok:
                    broken += 1
            if broken == 0:
                return rows[:count]
            print(f"  [负样本] 清单里有 {broken} 个文件不可用，整批重新生成")

    os.makedirs(neg_dir, exist_ok=True)
    kinds = ["white", "pink", "silence", "babble"]
    rows = []
    for i in range(count):
        kind = kinds[i % len(kinds)]
        duration = float(rng.uniform(0.8, 1.8))
        if kind == "babble":
            wav = _make_babble(rng, duration)
        else:
            wav = audio_io.synth_noise(kind, duration, seed=int(rng.integers(0, 10 ** 6)))
        rel = f"neg_{i:04d}_{kind}.wav"
        path = os.path.join(neg_dir, rel)
        audio_io.write_wav(path, wav, config.SAMPLE_RATE)
        rows.append({
            "audio_path": rel,
            "text": "",
            "kind": kind,
            "room_id": slots.INVALID_ROOM,
            "action_id": slots.INVALID_ACTION,
            "param_id": slots.INVALID_PARAM,
        })
    if rows:
        common.write_csv(manifest, rows)
    return rows


# ==========================================================================
# 增强（波形域）
# ==========================================================================
def _aug_rng(seed, seed_key, aug_idx):
    """每条增强副本一个独立随机源。

    老实现用一条全局 rng 顺序消费，增强结果依赖遍历顺序；现在特征要打乱后
    逐条重算，顺序不再稳定，所以改成由 (seed, 样本序号, 增强序号) 派生种子。
    同一条样本、同一份增强在任何顺序下都得到完全一样的波形（可复现）。
    """
    return np.random.default_rng([int(seed), int(seed_key), int(aug_idx)])


def _channel_freqs():
    """Mel 滤波器的中心频率（Hz），用来把 40 维 LTAS 曲线映射到连续频点。"""
    _, center, _ = features.mel_bin_table()
    return center * config.SAMPLE_RATE / float(config.FEATURE["n_fft"])


def channel_eq(wav, rng):
    """按实测的真实麦克风 LTAS 倾斜改频响，带整体缩放 + 逐带抖动。"""
    cfg = config.CHANNEL
    base = np.asarray(cfg["ltas_db"], dtype=np.float64)
    curve = base * float(rng.uniform(*cfg["ltas_scale"]))
    curve += rng.normal(0.0, cfg["ltas_jitter_db"], size=curve.size)
    # 再造一条宽带倾斜（低频 <-> 高频此消彼长），覆盖不同摆位
    tilt = float(rng.uniform(-cfg["ltas_tilt_db"], cfg["ltas_tilt_db"]))
    ramp = np.linspace(-1.0, 1.0, curve.size)
    curve += tilt * ramp
    return audio_io.apply_spectral_eq(wav, _channel_freqs(), curve)


def capture_sim(wav, rng):
    """模拟真实采集链路：裁掉 TTS 首尾静音 -> 低电平预录 + 尾窗 -> 频响修正。"""
    cfg = config.CHANNEL
    wav = audio_io.trim_edge_silence(wav)
    wav = audio_io.add_capture_padding(
        wav, rng,
        pre_roll=cfg["pre_roll_sec"],
        tail=cfg["tail_sec"],
        floor_db=cfg["silence_floor_db"],
    )
    return channel_eq(wav, rng)


def augment_wave(wav, rng, kind=None):
    """波形域增强，七选一；每条训练样本可重复调用多次得到多个增强副本。

    0 加噪  1 混响  2 音量  3 变速 —— 与信道无关的老增广，负责泛化；
    4 频响  5 采集链路 —— 针对实测的 sim-real 差异（LTAS 倾斜 / 预录静音）；
    6 句中停顿 —— 针对真实说话带换气/断句（实测「打开餐厅的灯」中有 0.58 s），
    这一类只给短句的额外副本用，所以允许调用方指定 kind。
    """
    cfg = config.CHANNEL
    if kind is None:
        kind = int(rng.integers(0, 7))
    if kind == 0:      # 加噪（白噪/粉噪，真实底噪很干净，不低于 12 dB）
        noise = audio_io.synth_noise(
            "white" if rng.random() < 0.5 else "pink",
            len(wav) / config.SAMPLE_RATE,
            seed=int(rng.integers(0, 10 ** 6)),
        )
        return audio_io.mix_at_snr(wav, noise, snr_db=float(rng.uniform(*cfg["noise_snr_db"])))
    if kind == 1:      # 混响（DRR 参数化）
        return audio_io.add_room_reverb(
            wav, rng,
            sr=config.SAMPLE_RATE,
            rt60=float(rng.uniform(*cfg["rt60_sec"])),
            drr_db=float(rng.uniform(*cfg["drr_db"])),
        )
    if kind == 2:      # 音量
        gain_db = float(rng.uniform(-6.0, 6.0))
        return audio_io.peak_normalize(wav * (10.0 ** (gain_db / 20.0)), 0.95)
    if kind == 3:      # 变速（真实语速比合成慢约 20%）
        factor = float(rng.uniform(*cfg["stretch"]))
        return audio_io.time_stretch(wav, factor)
    if kind == 4:      # 麦克风频响 + 混响（真实录音的主要差异）
        return audio_io.add_room_reverb(
            channel_eq(wav, rng), rng,
            sr=config.SAMPLE_RATE,
            rt60=float(rng.uniform(*cfg["rt60_sec"])),
            drr_db=float(rng.uniform(*cfg["drr_db"])),
        )
    if kind == 6:      # 句中停顿 + 采集链路（真实短句最常见的形态）
        return capture_sim(
            audio_io.insert_pauses(wav, rng, dur=cfg["pause_sec"]), rng)
    return capture_sim(wav, rng)   # 采集窗口 + 频响


def _load_wave(path):
    wav, sr = audio_io.read_wav(path)
    if sr != config.SAMPLE_RATE:
        wav = audio_io.resample_linear(wav, sr, config.SAMPLE_RATE)
    return wav


# ==========================================================================
# 特征提取（可多进程）
# 同一条音频的多个增强副本在计划里已被打乱到不同位置，所以块内先按路径排序，
# 让它们重新聚在一起，LRU 缓存才有意义；进程只返回数组，写 memmap 在父进程做。
# ==========================================================================
def _probe_chunk(paths):
    """worker 入口：批量校验 wav，返回 [(ok, reason)]。"""
    return [probe_audio(p) for p in paths]


_WORKER_STATE = {"seed": 0, "wav": collections.OrderedDict()}


def _init_worker(seed):
    _WORKER_STATE["seed"] = int(seed)
    _WORKER_STATE["wav"].clear()


def _load_wave_cached(path, cap=8):
    """带 LRU 的解码缓存：同一 wav 的多个增强副本只解码一次。"""
    cache = _WORKER_STATE["wav"]
    if path in cache:
        cache.move_to_end(path)
        return cache[path]
    wav = _load_wave(path)
    cache[path] = wav
    if len(cache) > cap:
        cache.popitem(last=False)
    return wav


def _extract_chunk(rows):
    """worker 入口：rows=[(wav_path, aug_idx, seed_key, kind)]，按入参顺序返回
    [(feat, n_valid, pad_value, err)]。

    块内按路径排序再算，让同一条 wav 的增强副本落在相邻位置；返回顺序仍是入参顺序。
    增强的随机源由 (seed, seed_key, aug_idx) 派生，与遍历顺序无关，结果可复现。
    """
    out = [None] * len(rows)
    for k in sorted(range(len(rows)), key=lambda j: rows[j][0]):
        path, aug_idx, seed_key, kind = rows[k]
        try:
            wav = _load_wave_cached(path).copy()      # 防增强/特征就地改写缓存
            if aug_idx > 0:
                wav = augment_wave(
                    wav, _aug_rng(_WORKER_STATE["seed"], seed_key, aug_idx), kind=kind)
            feat, n_valid, pad_value = features.extract_fixed_with_len(wav)
            if not np.isfinite(feat).all():
                raise ValueError("特征含 NaN/Inf")
            out[k] = (feat, int(n_valid), pad_value, None)
        except Exception as exc:
            out[k] = (None, 0, 0.0, f"{path} | {type(exc).__name__}: {exc}")
    return out


def _resolve_workers(n):
    """--workers 0 表示自动：留 1 个核给父进程，最多 16。

    父进程要写 memmap + 收特征，占 1 个核；再往上加 worker 的收益被
    磁盘读和进程间搬数据吃掉，所以封顶 16。
    """
    if n and n > 0:
        return max(1, int(n))
    return max(1, min(16, (os.cpu_count() or 1) - 1))


def _bounded_map(pool, items, fn, chunk, workers, label="", step=None):
    """按块并行执行 fn，按原顺序产出每块结果。

    * 块数远多于 worker：尾块自动均衡，个别慢样本不会拖住整条流水线；
    * 在飞任务只保留 ``workers*3`` 块，父进程内存与样本总数无关
      （全部特征约 63000*62KB = 4GB，一次性返回必然 OOM）；
    * pool 为 None 时退化为串行，结果与并行逐字节一致。
    """
    if not items:
        return
    chunk = max(1, int(chunk))
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    total = len(items)
    step = max(1, int(step or max(1, total // 20)))

    def report(done, n):
        if label and (done == total or done % step < n):
            print(f"{label} {done}/{total}")

    if pool is None:
        done = 0
        for part in chunks:
            res = fn(part)
            done += len(part)
            report(done, len(part))
            yield res
        return

    pending = collections.deque()
    window = max(1, workers * 3)
    idx = 0
    done = 0
    while idx < len(chunks) or pending:
        while idx < len(chunks) and len(pending) < window:
            pending.append(pool.submit(fn, chunks[idx]))
            idx += 1
        res = pending.popleft().result()
        done += len(res)
        report(done, len(res))
        yield res


# ==========================================================================
# 主流程
# ==========================================================================
def run(args, pool=None, workers=1):
    t0 = time.time()
    source = os.path.abspath(args.labels)
    labels_dir = os.path.dirname(source)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    rows = load_label_rows(source)
    if args.max_samples > 0 and len(rows) > args.max_samples:
        step = len(rows) / float(args.max_samples)
        rows = [rows[min(int(i * step), len(rows) - 1)] for i in range(args.max_samples)]

    rng = np.random.default_rng(args.seed)
    split_map_path = os.path.join(out_dir, "split_texts.csv")
    locked = {}
    if args.reuse_split and os.path.exists(split_map_path):
        locked = {r["text"]: r["split"] for r in common.read_csv(split_map_path)}
        print(f"[技能2] 沿用上次划分 {len(locked)} 句文本（{split_map_path}）")
    split_of_text = assign_text_splits(rows, rng, locked=locked)
    common.write_csv(split_map_path, [{"text": t, "split": s}
                                      for t, s in sorted(split_of_text.items())])
    if locked:
        moved = sum(1 for t, s in split_of_text.items() if locked.get(t, s) != s)
        print(f"[技能2] 新增文本 {len(split_of_text) - len(locked)} 句，"
              f"旧文本改判 {moved} 句（应为 0）")
    print(f"[技能2] 读取 {len(rows)} 条正样本，覆盖 {len({r['text'] for r in rows})} 句文本")

    valid_total = len(rows)
    neg_target = int(round(valid_total * args.neg_ratio / max(1e-6, 1.0 - args.neg_ratio)))
    neg_rows = ensure_negatives(out_dir, max(0, neg_target), rng, reuse=not args.regenerate_negatives)
    print(f"[技能2] 负样本 {len(neg_rows)} 条（目标占比 {args.neg_ratio:.0%}）")

    # ---------- 采样计划（只放元信息，特征逐条写 memmap） ----------
    # 原实现把全部特征堆在 list 里，最后 np.stack + astype 又各复制一份，
    # 峰值约是数据量的 3 倍：8930 条正样本 + 2 份增强在 2 GB 的机器上必然被
    # OOM killer 杀掉（exit=137）。这里先算「要哪些样本」并打乱，再逐条提特征
    # 直接写进 .npy 的 memmap，内存占用与样本数无关。
    plan = {"train": [], "val": [], "test": []}

    skipped = []

    def mark_skipped(path, text, reason, source):
        rel = common.relpath(path, out_dir)
        skipped.append({
            "audio_path": rel,
            "text": text,
            "reason": reason,
            "source": source,
        })
        if len(skipped) <= 10:
            print(f"  [跳过] {rel} | {reason}")
        if args.strict:
            raise SystemExit(f"音频损坏（--strict）: {rel} | {reason}")

    def push_item(split, wav_path, label, meta, aug_idx, seed_key, kind=None):
        plan[split].append({
            "wav_path": wav_path,
            "label": (int(label[0]), int(label[1]), int(label[2])),
            "aug_idx": int(aug_idx),
            "seed_key": int(seed_key),
            "kind": kind,
            "meta": meta,
        })

    # ---------- 正样本 ----------
    # 校验（解一遍 wav）与提特征（再解一遍）都按块并行：6 万条时这两趟各占
    # 几十秒到几分钟，串行是「特征 200/62984」那种慢的主因。
    valid_added = 0
    pos_paths = [_audio_abspath(labels_dir, r["audio_path"]) for r in rows]
    probes = [p for part in _bounded_map(
        pool, pos_paths, _probe_chunk, max(64, args.chunk * 8), workers,
        "  正样本排计划", step=2000) for p in part]
    for i, r in enumerate(rows):
        split = split_of_text[r["text"]]
        wav_path = pos_paths[i]
        ok, reason = probes[i]
        if not ok:
            mark_skipped(wav_path, r["text"], reason, "positive")
            continue
        valid_added += 1
        label = (r["room_id"], r["action_id"], r["param_id"])
        base_meta = {
            "split": split, "audio_path": common.relpath(wav_path, out_dir),
            "text": r["text"], "room_id": label[0], "action_id": label[1],
            "param_id": label[2], "is_negative": 0,
        }
        push_item(split, wav_path, label, dict(base_meta, aug_idx=0), 0, i)
        if split == "train" and args.aug > 0:
            for k in range(args.aug):
                push_item(split, wav_path, label,
                          dict(base_meta, aug_idx=k + 1), k + 1, i)
        # 短句补偿：真实「打开X的灯」只有 1.3~1.8 s，样本最容易被长句稀释，
        # 这里额外造几份「带停顿」和「放慢」的副本，强制覆盖真实的说话方式。
        if split == "train" and args.short_aug > 0:
            duration = audio_io.inspect_wav(wav_path)["duration"]
            if duration < args.short_sec:
                for k in range(args.short_aug):
                    idx = args.aug + k + 1
                    push_item(split, wav_path, label, dict(base_meta, aug_idx=idx),
                              idx, i, kind=6 if k % 2 == 0 else 3)

    if valid_added == 0:
        raise SystemExit(
            "所有正样本都不可用（损坏/格式不对），请检查 labels.csv 指向的 wav。"
        )

    # ---------- 负样本（按 split 大小等比例分配，训练集同样做增强） ----------
    split_counts = collections.Counter(split_of_text[r["text"]] for r in rows)
    total_pos = sum(split_counts.values())
    quota = {}
    assigned = 0
    for split in ("train", "val", "test"):
        quota[split] = int(round(len(neg_rows) * split_counts[split] / max(1, total_pos)))
        assigned += quota[split]
    # 四舍五入的零头补到训练集
    quota["train"] += len(neg_rows) - assigned
    quota["train"] = max(0, quota["train"])

    neg_cursor = {"train": 0, "val": 0, "test": 0}
    neg_paths = [os.path.join(out_dir, "negatives", r["audio_path"]) for r in neg_rows]
    neg_ok = [p for part in _bounded_map(
        pool, neg_paths, _probe_chunk, max(64, args.chunk * 8), workers,
        "  负样本校验", step=2000) for p in part]
    for j, r in enumerate(neg_rows):
        path = neg_paths[j]
        ok, reason = neg_ok[j]
        if not ok:
            mark_skipped(path, "", reason, "negative")
            continue
        label = (int(r["room_id"]), int(r["action_id"]), int(r["param_id"]))
        split = "train"
        for cand in ("train", "val", "test"):
            if neg_cursor[cand] < quota[cand]:
                split = cand
                break
        neg_cursor[split] += 1
        base_meta = {
            "split": split, "audio_path": common.relpath(path, out_dir),
            "text": "", "room_id": label[0], "action_id": label[1],
            "param_id": label[2], "is_negative": 1,
        }
        push_item(split, path, label, dict(base_meta, aug_idx=0), 0, 1000000 + j)
        if split == "train" and args.aug > 0:
            for k in range(args.aug):
                push_item(split, path, label,
                          dict(base_meta, aug_idx=k + 1), k + 1, 1000000 + j)

    # ---------- 打乱（在计划层做，不碰特征） ----------
    for split in ("train", "val", "test"):
        if not plan[split]:
            raise SystemExit(f"{split} 集为空，请增加数据量或调整划分比例")
        order = rng.permutation(len(plan[split]))
        plan[split] = [plan[split][int(j)] for j in order]
        print(f"  计划 {split}: {len(plan[split])} 条")

    # ---------- 逐条提特征，直接写 .npy 的 memmap ----------
    shape = config.input_shape()
    max_frames = int(config.FEATURE["max_frames"])
    band_cmvn = str(config.FEATURE.get("cmvn", "global")).lower() == "band"
    n_mels = int(config.FEATURE["n_mels"])
    arrays = {}
    ys = {}
    lengths = {}
    pads = {}
    truncated = {}
    for split in ("train", "val", "test"):
        items = plan[split]
        n = len(items)
        x_path = os.path.join(out_dir, f"{split}_x.npy")
        xm = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.float32, shape=(n,) + shape)
        y = np.empty((n, 3), dtype=np.int64)
        lens = np.empty(n, dtype=np.int32)
        pad_values = (np.empty((n, n_mels), dtype=np.float32) if band_cmvn
                      else np.empty(n, dtype=np.float32))
        n_trunc = 0
        light = [(it["wav_path"], it["aug_idx"], it["seed_key"], it.get("kind"))
                 for it in items]
        done = 0
        for part in _bounded_map(pool, light, _extract_chunk, args.chunk, workers,
                                 f"  {split} 特征"):
            for feat, n_valid, pad_value, err in part:
                if err:
                    raise SystemExit(
                        f"特征提取失败: {err}\n"
                        f"计划阶段已校验过音频；若仍失败，请删除该文件后重跑。"
                    )
                xm[done, 0] = feat
                y[done] = items[done]["label"]
                lens[done] = n_valid
                pad_values[done] = pad_value
                n_trunc += int(n_valid >= max_frames)
                done += 1
        xm.flush()
        del xm

        # 校验分块扫，避免把整份数组再读回内存（这是老实现被杀的地方）
        check = np.load(x_path, mmap_mode="r")
        if check.shape[1:] != shape:
            raise SystemExit(f"{split} 特征形状错误: {check.shape[1:]} != {shape}")
        for s in range(0, n, 2000):
            if not np.isfinite(np.asarray(check[s:s + 2000])).all():
                raise SystemExit(f"{split} 特征含 NaN/Inf")
        del check
        if y.min() < 0 or any(
            y[:, i].max() >= slots.NUM_CLASSES[i] for i in range(3)
        ):
            raise SystemExit(f"{split} 标签越界")
        np.save(os.path.join(out_dir, f"{split}_y.npy"), y)
        # 有效帧数与静音填充值：训练/变长推理裁剪用，ESP32 也按这个长度算
        np.save(os.path.join(out_dir, f"{split}_len.npy"), lens)
        np.save(os.path.join(out_dir, f"{split}_pad.npy"), pad_values)
        arrays[split] = n
        ys[split] = y
        lengths[split] = lens
        pads[split] = pad_values
        truncated[split] = n_trunc

    plan_meta = {s: [it["meta"] for it in plan[s]] for s in ("train", "val", "test")}

    # ---------- 校准集：从训练集分层随机抽取（只读需要的 300 条） ----------
    n_calib = min(args.calib, arrays["train"])
    calib_idx = select_calibration_indices(ys["train"], n_calib, rng)
    train_mm = np.load(os.path.join(out_dir, "train_x.npy"), mmap_mode="r")
    calib_x = np.stack([np.asarray(train_mm[i]) for i in calib_idx]).astype(np.float32)
    del train_mm

    np.save(os.path.join(out_dir, "calib_x.npy"), calib_x)

    # 样本清单（含 split / 标签 / 路径，技能4 定位错误样例用）
    for split in ("train", "val", "test"):
        for i, m in enumerate(plan_meta[split]):
            m["sample_id"] = i
        common.write_csv(
            os.path.join(out_dir, f"{split}_samples.csv"),
            plan_meta[split],
        )
    common.write_csv(
        os.path.join(out_dir, "calib_meta.csv"),
        [{**plan_meta["train"][i], "calib_id": k} for k, i in enumerate(calib_idx)],
    )

    # ---------- 特征查找表 + 参考样本 ----------
    features.export_c_tables(os.path.join(out_dir, "fbank_tables.h"))
    ref_dir = os.path.join(out_dir, "ref")
    os.makedirs(ref_dir, exist_ok=True)
    ref_meta = plan_meta["test"][0]
    ref_src = os.path.join(out_dir, ref_meta["audio_path"])
    ref_wav = _load_wave(ref_src)
    ref_path = os.path.join(ref_dir, "ref.wav")
    audio_io.write_wav(ref_path, ref_wav)
    # 从写出的 ref.wav 重新读一遍再提特征：保证参考特征与文件严格一致
    ref_wav, _ = audio_io.read_wav(ref_path)
    ref_feat, ref_len, _ = features.extract_fixed_with_len(ref_wav)
    np.save(os.path.join(ref_dir, "ref_feat.npy"), ref_feat)
    common.write_json(os.path.join(ref_dir, "ref.json"), {
        "source": ref_meta["audio_path"],
        "label": [ref_meta["room_id"], ref_meta["action_id"], ref_meta["param_id"]],
        "feature_shape": list(ref_feat.shape),
        "valid_frames": int(ref_len),
        "note": "ESP32 端用 ref.wav 走同一套 Fbank，输出应与 ref_feat.npy[:valid_frames] 对齐"
                "（允许 1e-3 量级浮点误差）；valid_frames 之后是静音填充，不是 0",
    })

    # ---------- meta ----------
    def class_counts(y):
        cnt = collections.Counter(map(tuple, y.tolist()))
        return {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in sorted(cnt.items())}

    if skipped:
        common.write_csv(os.path.join(out_dir, "skipped.csv"), skipped)

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_labels": source,
        "seed": args.seed,
        "parallel": {"workers": int(workers), "chunk": int(args.chunk)},
        "input_shape": list(shape),
        "feature": config.FEATURE,
        "labels": slots.labels_for_json(),
        "thresholds": config.THRESHOLDS,
        "splits": arrays,
        "split_rule": "按文本分组后近似 8:1:1（小类别保底 1 句验证/测试），"
                      "同一文本的所有音色/语速只进一个 split",
        "augment": {
            "per_sample": args.aug,
            "domain": "waveform",
            "types": ["noise", "reverb_drr", "gain", "time_stretch",
                      "channel_eq", "capture_sim", "pause"],
            "short": {"sec": args.short_sec, "extra": args.short_aug,
                      "kinds": ["pause", "time_stretch"]},
            "channel": config.CHANNEL,
        },
        "negatives": {
            "count": len(neg_rows),
            "target_ratio": args.neg_ratio,
            "types": ["white", "pink", "silence", "babble"],
        },
        "skipped": {
            "count": len(skipped),
            "file": "skipped.csv" if skipped else "",
            "detail": "损坏/截断/格式不对的 wav 默认跳过；--strict 可改为立即失败",
        },
        "calib_count": int(n_calib),
        "class_counts": {s: class_counts(ys[s]) for s in ("train", "val", "test")},
        "lengths": {
            "files": {s: f"{s}_len.npy" for s in ("train", "val", "test")},
            "pad_files": {s: f"{s}_pad.npy" for s in ("train", "val", "test")},
            # band CMVN 下每个 Mel 维的静音值不同，pad 是 [N, n_mels]；global 下是 [N]
            "pad_mode": config.FEATURE.get("cmvn", "global"),
            "pad_shape": f"N x {n_mels}" if band_cmvn else "N",
            "max_frames": int(config.FEATURE["max_frames"]),
            "truncated": {s: int(truncated[s]) for s in ("train", "val", "test")},
            "percentiles_frames": {
                s: {q: int(np.percentile(lengths[s], q)) for q in (10, 50, 90)}
                for s in ("train", "val", "test")
            },
            "note": "x.npy 仍是定长 [N,1,max_frames,40]（补静音值），"
                    "真实有效帧看 *_len.npy；训练按它裁剪，推理直接喂有效帧",
        },
        "elapsed_sec": None,
    }
    meta["elapsed_sec"] = round(time.time() - t0, 2)
    common.write_json(os.path.join(out_dir, "meta.json"), meta)

    # ---------- 汇总 ----------
    common.banner("技能2 数据集构建完成")
    print(f"  输入 shape : {shape} (C,T,F)")
    print(f"  训练/验证/测试 : {arrays['train']} / {arrays['val']} / {arrays['test']}")
    print(f"  校准集 : {n_calib} 条 -> calib_x.npy")
    print(f"  负样本 : {len(neg_rows)} 条 / 全量约 "
          f"{len(neg_rows) / max(1, sum(arrays.values())):.1%}")
    if skipped:
        print(f"  跳过损坏音频 : {len(skipped)} 条 -> {os.path.join(out_dir, 'skipped.csv')}")
        if len(skipped) / max(1, len(rows)) > 0.05:
            print("  [警告] 跳过比例超过 5%，建议先检查 s1 的 TTS 输出是否稳定")
    print(f"  有效帧 P10/P50/P90 : "
          f"{meta['lengths']['percentiles_frames']['train'][10]} / "
          f"{meta['lengths']['percentiles_frames']['train'][50]} / "
          f"{meta['lengths']['percentiles_frames']['train'][90]} 帧")
    print(f"  满窗截断样本 : 训练 {truncated['train']} / 验证 {truncated['val']} / "
          f"测试 {truncated['test']} 条（>={max_frames} 帧）")
    print(f"  特征表 : {os.path.join(out_dir, 'fbank_tables.h')}")
    print(f"  元信息 : {os.path.join(out_dir, 'meta.json')}")
    print(f"  用时   : {meta['elapsed_sec']} 秒")
    return 0


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="技能2：数据集构建 / 增强 / 划分 / 校准集")
    p.add_argument("--labels", default=os.path.join(config.S1_OUT, "labels.csv"))
    p.add_argument("--out", default=config.S2_OUT)
    p.add_argument("--reuse-split", dest="reuse_split", action="store_true", default=True,
                   help="沿用 <out>/split_texts.csv 里的文本划分（默认开），保证新旧数据可比")
    p.add_argument("--no-reuse-split", dest="reuse_split", action="store_false",
                   help="丢弃旧划分，全部重新洗牌（换卷子，指标不可与之前比较）")
    p.add_argument("--aug", type=int, default=config.SPLIT["aug_per_sample"],
                   help="训练集每条样本的增强副本数，0=关闭")
    p.add_argument("--short-sec", type=float, default=config.SPLIT["short_sec"],
                   help="短于该时长(秒)的样本额外多做增强，0=关闭短句补偿")
    p.add_argument("--short-aug", type=int, default=config.SPLIT["short_aug"],
                   help="短句额外增强副本数（强制用「句中停顿 / 放慢」两类）")
    p.add_argument("--neg-ratio", type=float, default=config.SPLIT["neg_ratio"])
    p.add_argument("--calib", type=int, default=config.SPLIT["calib"])
    p.add_argument("--max-samples", type=int, default=0, help="只取前 N 条正样本（调试用）")
    p.add_argument("--seed", type=int, default=config.SPLIT["seed"])
    p.add_argument("--cmvn", choices=("global", "frame", "band"), default="",
                   help="覆盖 config.FEATURE['cmvn']，留空沿用 config（会写进 meta）")
    p.add_argument("--regenerate-negatives", action="store_true")
    p.add_argument("--workers", type=int, default=0,
                   help="特征提取进程数，0=自动（min(16, CPU-1)），1=串行")
    p.add_argument("--chunk", type=int, default=32,
                   help="单个任务的样本条数：越小越均衡，越大进程间通信越少")
    p.add_argument("--strict", action="store_true",
                   help="遇到损坏/截断的 wav 立即失败；默认跳过并记录到 skipped.csv")
    return p


def main(argv=None):
    common.setup_console()
    args = build_parser().parse_args(argv)
    if getattr(args, "cmvn", ""):
        config.FEATURE["cmvn"] = args.cmvn
    workers = _resolve_workers(args.workers)
    _init_worker(args.seed)      # 串行路径也要有种子，否则增强随机源退化成 0
    pool = None
    if workers > 1:
        # 全流程（校验 / 提特征）共用同一个池：Windows 上进程是 spawn，
        # 每个 worker 要重新 import numpy，池建一次比每阶段建一次省事。
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                   initargs=(args.seed,))
        print(f"[技能2] 并行：{workers} 进程（chunk={args.chunk}）")
    try:
        return run(args, pool=pool, workers=workers)
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    import sys
    sys.exit(main())
