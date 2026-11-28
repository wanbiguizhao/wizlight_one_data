#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench.py —— CosyVoice3 合成性能的唯一测量入口（合并了原来四个测量脚本）。

合并来源与保留理由：
  bench_phases.py         → 分段计时（prep/llm/token2wav/flow/hift/save）+ GPU 采样，主体保留
  measure_inference_v2.py → 方法包装 + 每次 cuda.synchronize、结构/参数量探测、端到端 P50/P90
  measure_inference.py    → 形状分布（文本 token、字符数、音频样本数）保留；
                            但其 forward hook 方案在 CosyVoice3 上测到全 0（子模块走 .inference()
                            而非 forward），已弃用，不再保留那套钩子
  prob_batch.py           → 签名检查与 batch=1/vLLM 判定，并入 --probe

为什么要拆这么细：已知单条 1.7~1.8s、GPU 均值 34.6%，但"GPU 在等谁"决定方案：
  llm 占比高、GPU 利用率低 → batch=1 自回归解码，只有合批（vLLM）能摊薄
  flow / hift 占比高        → DiT 去噪/声码器是热点，走 TensorRT 或对 token2wav 合批
  frontend 占比高           → CPU 侧 ONNX 准备，做缓存（spk2info）而不是加 GPU
  prep 明细里 prompt 特征偏高 → 参考音频特征每次重算，缓存能省

分段口径（都在 model.tts 内部）：
  prep      = frontend.text_normalize + frontend.frontend_instruct2
              其中 prompt 特征 / prompt token / 音色 embedding 是它的子项（不重复相加）
  llm       = Qwen2LM.inference 生成器真正花在 next() 上的时间（不含消费端 token2wav）
  token2wav = flow.inference + hift.inference + 拼接/淡入淡出
  flow/hift = token2wav 的子项（不与 token2wav 相加）
  save      = torchaudio.save 落盘
  other     = wall - prep - llm - token2wav - save（调度/生成器/数据搬运）
  wall      = 单条端到端墙钟（含 cuda 同步）

用法（必须有 GPU，否则一条都测不出来）：

    python tts_gen/bench.py                                  # 默认 n=10, warmup=2
    python tts_gen/bench.py --n 20 --warmup 3                # 样本多一点更稳
    python tts_gen/bench.py --n 20 --nfe 6 --cfg 1.1         # 测加速参数的真实收益
    python tts_gen/bench.py --n 20 --no-empty-cache          # 对比逐条 empty_cache 的固定开销
    python tts_gen/bench.py --n 20 --vllm                    # vLLM 路径（首次会导出）
    python tts_gen/bench.py --probe                          # 只做能力探测，不合成

每次运行都会在 tts_gen/bench_out/ 下写一份 JSON（含全部分段均值、GPU 采样、形状分布），
方便用两次 JSON 直接对比 nfe=10 与 6、开/关 empty_cache、单线程与 vLLM。

注意：本脚本依赖当前 CosyVoice 源码里的 llm / flow / hift / token2wav / frontend_* 方法名
（按上游同名包装）。上游若改名，启动阶段会打印明确的 [skip] 提示，而不是悄悄算错。
"""

import argparse
import functools
import inspect
import json
import os
import statistics
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import tts_config as cfg


# ============================================================ 计时包装

def sync():
    """GPU 计时必须同步：不同步拿到的是"下发 kernel 的时间"，不是"算完的时间"。"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def wrap_timer(target, name, record, key, do_sync=True):
    """把 target.name 包一层计时，原始行为不变。"""
    fn = getattr(target, name, None)
    if fn is None or not callable(fn):
        print(f"[skip] {type(target).__name__}.{name} 不存在，跳过该分段计时")
        return False

    @functools.wraps(fn)
    def inner(*a, **kw):
        if do_sync:
            sync()
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        if do_sync:
            sync()
        record[key] = record.get(key, 0.0) + (time.perf_counter() - t0)
        return out

    setattr(target, name, inner)
    return True


def wrap_generator_timer(target, name, record, key, first_key=None, count_key=None):
    """给生成器方法计时：只累计真正花在 next() 里的时间。

    不能直接用 wrap_timer 包生成器——它一调用就返回，真正的解码发生在调用方
    for 循环里，墙钟会被算成 0。这里把 next() 单独计时，yield 出去后调用方
    （token2wav）花的时间不算进 llm，两个阶段才不会互相污染。

    这里**刻意不做 cuda.synchronize**：逐 token 同步会让 LLM 段凭空多出十几次
    同步开销，反而测不准。LLM 的真实占比靠 token2wav 边界上的同步 + 端到端对齐来保证。
    """
    fn = getattr(target, name, None)
    if fn is None or not callable(fn):
        print(f"[skip] {type(target).__name__}.{name} 不存在，跳过该分段计时")
        return False

    @functools.wraps(fn)
    def inner(*a, **kw):
        t_call = time.perf_counter()
        out = fn(*a, **kw)
        if not inspect.isgenerator(out):
            record[key] = record.get(key, 0.0) + (time.perf_counter() - t_call)
            return out

        def _timed():
            n = 0
            while True:
                t0 = time.perf_counter()
                try:
                    item = next(out)
                except StopIteration:
                    break
                dt = time.perf_counter() - t0
                record[key] = record.get(key, 0.0) + dt
                n += 1
                if n == 1 and first_key:
                    record[first_key] = record.get(first_key, 0.0) + dt
                yield item
            if count_key:
                record[count_key] = record.get(count_key, 0) + n

        return _timed()

    setattr(target, name, inner)
    return True


# ============================================================ 统计小工具

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def dist(vals, unit=""):
    """一行写完一组数的 min/P50/P90/P99/max。"""
    s = sorted(vals)
    if not s:
        return "（无数据）"
    return (f"min={s[0]:g}{unit}  P50={percentile(s, 50):.1f}{unit}  "
            f"P90={percentile(s, 90):.1f}{unit}  P99={percentile(s, 99):.1f}{unit}  "
            f"max={s[-1]:g}{unit}")


def token_count(model, text):
    """尽量用模型自己的 tokenizer 算 token 数，拿不到返回 None（调用方用字符数兜底）。"""
    for attr in ("tokenizer", "tokenizer2", "llm_tokenizer", "text_tokenizer"):
        tok = getattr(model, attr, None)
        if tok is None:
            continue
        try:
            ids = tok.encode(text)
            return len(ids) if isinstance(ids, list) else len(list(ids))
        except Exception:
            pass
    return None


# ============================================================ GPU 采样

class GpuSampler(threading.Thread):
    """后台按固定间隔采样 GPU 利用率与显存，不干扰推理。

    优先用 pynvml（开销可忽略）；没装就退回每次起一个 nvidia-smi 进程，
    间隔放宽到 200ms，避免采样本身成为负载。
    """

    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.util = []
        self.mem_mb = []
        # 这个事件**不能**叫 self._stop：threading.Thread 自己有一个 _stop() 方法，
        # Python ≥3.9 的 join() 会经 _wait_for_tstate_lock 调用 self._stop()，
        # 实例属性一覆盖就成了 "'Event' object is not callable"——bench 结尾必崩，
        # 汇总和 JSON 全都写不出来（实测就是这样丢掉整份报告的）。
        self._stop_evt = threading.Event()
        self._backend = None
        self._handle = None
        self._pynvml = None

    def _init_backend(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
            self._backend = "pynvml"
            return True
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=2)
            if out.strip():
                self._backend = "smi"
                self.interval = 0.2
                return True
        except Exception:
            pass
        return False

    def _sample(self):
        if self._backend == "pynvml":
            u = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
            m = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / 1024 ** 2
            return float(u), float(m)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=2).decode().strip().splitlines()[0]
        u, m = [x.strip() for x in out.split(",")[:2]]
        return float(u), float(m)

    def run(self):
        if not self._init_backend():
            return
        while not self._stop_evt.is_set():
            try:
                u, m = self._sample()
                self.util.append(u)
                self.mem_mb.append(m)
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)

    def report(self):
        if not self.util:
            return None
        util = sorted(self.util)
        p90 = util[int(len(util) * 0.9) - 1] if len(util) > 1 else util[0]
        return {
            "backend": self._backend,
            "samples": len(util),
            "util_mean": round(statistics.fmean(util), 2),
            "util_p90": p90,
            "util_max": util[-1],
            "idle_ratio": round(sum(1 for u in util if u < 10) / len(util), 4),
            "mem_peak_mb": round(max(self.mem_mb)),
        }


# ============================================================ 能力探测

def probe_capabilities(model):
    """合并自 prob_batch.py：打印结构、参数量、关键签名、是否 batch=1、vLLM 是否生效。

    目的很窄：以后任何人怀疑"能不能合批"，跑一次 --probe 就有证据，不用再翻源码。
    """
    info = {}
    print("\n" + "=" * 76)
    print("模型结构 / 能力探测")
    print("=" * 76)

    inner = getattr(model, "model", None)
    if inner is None:
        print("  未找到 model.model（外层对象可能不是 CosyVoice*Model）")
        info["inner"] = None
        return info

    info["inner"] = type(inner).__name__
    print(f"  实际 nn.Module: {type(inner).__name__}")
    print("  顶层子模块：")
    try:
        for name, mod in inner.named_children():
            nparams = sum(p.numel() for p in mod.parameters())
            print(f"    {name:<20} params={nparams / 1e6:>8.1f}M  type={type(mod).__name__}")
    except Exception as e:
        print(f"    （读不到子模块：{type(e).__name__}: {e}）")

    print("\n  关键签名：")
    hift = (getattr(inner, "hift", None) or getattr(inner, "hifigan", None)
            or getattr(inner, "vocoder", None))
    targets = [
        ("inference_instruct2", getattr(model, "inference_instruct2", None)),
        ("model.tts", getattr(inner, "tts", None)),
        ("model.llm_job", getattr(inner, "llm_job", None)),
        ("model.token2wav", getattr(inner, "token2wav", None)),
        ("llm.inference", getattr(getattr(inner, "llm", None), "inference", None)),
        ("flow.inference", getattr(getattr(inner, "flow", None), "inference", None)),
        ("hift.inference", getattr(hift, "inference", None)),
    ]
    sigs = {}
    for name, fn in targets:
        if fn is None:
            print(f"    {name:<22} 不存在")
            continue
        try:
            sig = str(inspect.signature(fn))
        except Exception as e:
            sig = f"<{type(e).__name__}: {e}>"
        sigs[name] = sig
        print(f"    {name:<22} {sig}")

    print("\n  batch=1 证据（源码里写死的形状/长度假设）：")
    batch_hits = []
    for name, fn in (("model.tts", getattr(inner, "tts", None)),
                     ("model.llm_job", getattr(inner, "llm_job", None))):
        if fn is None:
            continue
        try:
            src = inspect.getsource(fn)
        except Exception as e:
            print(f"    [{name}] 源码不可见：{e}")
            continue
        hits = [(i, ln.strip()) for i, ln in enumerate(src.splitlines(), 1)
                if "shape[1]" in ln or "text_len" in ln or "torch.zeros(1" in ln]
        for i, ln in hits[:6]:
            print(f"    [{name}:{i}] {ln}")
            batch_hits.append(f"{name}:{i}:{ln}")

    print("\n  vLLM：")
    llm = getattr(inner, "llm", None)
    has_vllm = hasattr(llm, "vllm") if llm is not None else False
    print(f"    hasattr(llm, 'vllm') = {has_vllm}   cfg.LOAD_VLLM = "
          f"{getattr(cfg, 'LOAD_VLLM', '未定义')}")
    print("    （hasattr=True 说明已走 vLLM 连续批处理；False 表示仍是 batch=1 自回归）")

    info.update({"signatures": sigs, "batch1_evidence": batch_hits,
                 "has_vllm": has_vllm, "load_vllm": getattr(cfg, "LOAD_VLLM", None)})
    return info


# ============================================================ 分段挂载

def install_stage_timers(model, rec):
    """把 frontend / llm / token2wav / flow / hift 挂上计时，返回成功挂载的名字。

    顺序有意义：fe 的几个 _extract_* 必须比 frontend_instruct2 先包或后包都行，
    但它们是被 frontend_instruct2 内部调用的，属于 prep 的子项，只用于明细拆分。
    """
    fe = getattr(model, "frontend", None)
    inner = getattr(model, "model", None)
    if fe is None or inner is None:
        raise SystemExit("模型没有 frontend/model.model，无法分段计时")

    plugins = []
    # CPU 侧准备（part of prep）
    plugins.append(("prep_textnorm", wrap_generator_timer(fe, "text_normalize", rec, "prep_textnorm")))
    plugins.append(("prep_frontend", wrap_timer(fe, "frontend_instruct2", rec, "prep_frontend")))
    if hasattr(fe, "frontend_zero_shot"):
        plugins.append(("prep_zero_shot", wrap_timer(fe, "frontend_zero_shot", rec, "prep_zero_shot", do_sync=False)))
    for meth, key in (("_extract_speech_feat", "prep_prompt_feat"),
                      ("_extract_speech_token", "prep_prompt_token"),
                      ("_extract_spk_embedding", "prep_spk_emb")):
        if hasattr(fe, meth):
            plugins.append((key, wrap_timer(fe, meth, rec, key, do_sync=False)))

    # GPU 侧
    llm = getattr(inner, "llm", None)
    if llm is not None and hasattr(llm, "inference"):
        plugins.append(("llm", wrap_generator_timer(llm, "inference", rec, "llm",
                                                   first_key="llm_ttft",
                                                   count_key="llm_tokens")))
    plugins.append(("token2wav", wrap_timer(inner, "token2wav", rec, "t2w")))

    flow = getattr(inner, "flow", None)
    if flow is not None and hasattr(flow, "inference"):
        plugins.append(("flow", wrap_timer(flow, "inference", rec, "flow", do_sync=False)))

    hift = (getattr(inner, "hift", None) or getattr(inner, "hifigan", None)
            or getattr(inner, "vocoder", None))
    if hift is not None and hasattr(hift, "inference"):
        plugins.append(("hift", wrap_timer(hift, "inference", rec, "hift", do_sync=False)))

    active = [name for name, ok in plugins if ok]
    print(f"[probe] 已挂载分段计时：{', '.join(active) or '（一个都没挂上）'}")
    return active


# ============================================================ 音色热启动

def warmup_speakers(model, jobs, spk_cached):
    """每个音色各空跑一条，只为了让"该音色的第一条"不再被冷启动污染。

    冷启动成本是按音色摊的，不是按进程摊的：
      campplus / speech tokenizer 的 ONNX 首次推理、CUDA EP 的首次 memcpy、
      由该音色 prompt 长度决定的 kernel autotune，都落在该音色第一次被用到的那条上。
    实测证据：spk_female 第一次出现在第 7 条，那条 prep 1.95s、墙钟 3.87s，
    而同音色稳态 prep 只有 0.08s——一个音色就凭空多出 1.9s，直接抬高了整份均值。
    """
    seen = set()
    for job in jobs:
        sid = job["spk"]["id"]
        if sid in seen:
            continue
        seen.add(sid)
        try:
            for _ in model.inference_instruct2(
                    "开灯", job["instruct"].text, job["spk"]["prompt_wav_abs"],
                    zero_shot_spk_id=sid if spk_cached else "",
                    stream=False, speed=1.0, text_frontend=cfg.TEXT_FRONTEND):
                pass
            sync()
            print(f"[warm] 音色 {sid} 已预热")
        except Exception as e:
            print(f"[warm] 音色 {sid} 预热失败（不影响测量，只是该音色首条仍含冷启动）："
                  f"{type(e).__name__}: {e}")


# ============================================================ 主流程

def build_jobs(csv_path, n):
    """每条文本只扩 1 个变体，减少测量噪声（扩增带来的指令/音色差异会污染分段对比）。"""
    import tts_cosyvoice3 as t3
    import instruct_pool as ip

    cfg.VARIANT_MIN = cfg.VARIANT_MAX = 1
    cfg.VARIANT_WEIGHTS = {1: 1.0}
    rows = t3.read_rows(csv_path, cfg.TEXT_COLUMN)
    items = t3.build_unique_texts(rows, cfg.TEXT_COLUMN)[:n]
    pools = ip.build_pools()
    weights = ip.normalize_weights(cfg.GROUP_WEIGHTS, pools)
    return items, t3.plan_jobs(items, weights, pools, cfg.resolve_variant_weights())


def main(argv=None):
    ap = argparse.ArgumentParser(description="CosyVoice3 合成性能测量（分段/GPU/形状/能力探测）")
    ap.add_argument("--csv", default=cfg.INPUT_CSV)
    ap.add_argument("--n", type=int, default=10, help="计时样本数（不含 warmup）")
    ap.add_argument("--warmup", type=int, default=2, help="热身条数，不计入统计")
    ap.add_argument("--probe", action="store_true", help="只做结构与能力探测，不合成")
    ap.add_argument("--vllm", action="store_true", help="用 vLLM 引擎（首次会导出 vllm/ 目录）")
    ap.add_argument("--trt", action="store_true", help="flow decoder 走 TensorRT（首次现场构建）")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--nfe", type=int, default=0,
                    help="flow 采样步数（0=不改，仓库默认 10）；复用 tts_fast 的注入逻辑")
    ap.add_argument("--cfg", type=float, default=None,
                    help="CFG 引导强度（留空=不改，仓库默认 0.7）")
    ap.add_argument("--no-empty-cache", action="store_true",
                    help="禁用逐条 torch.cuda.empty_cache，测它的固定开销")
    ap.add_argument("--no-spk-cache", action="store_true",
                    help="不挂 spk2info 缓存，回到每条重算参考音特征的旧口径（默认挂，与生产一致）")
    ap.add_argument("--out-json", default="",
                    help="结果 JSON 路径，默认 tts_gen/bench_out/bench_<时间>.json")
    args = ap.parse_args(argv)

    import tts_cosyvoice3 as t3

    cfg.validate()
    t3.resolve_spk_pool()
    if args.vllm:
        cfg.LOAD_VLLM = True
    if args.trt:
        cfg.LOAD_TRT = True
    if args.fp16:
        cfg.FP16 = True
    if args.no_empty_cache:
        t3.install_empty_cache_policy(0)

    items, jobs = build_jobs(args.csv, args.n + (0 if args.probe else args.warmup))
    print(f"[bench] 待测文本 {len(items)} 条（每条 1 变体）  "
          f"n={args.n} warmup={args.warmup}  fp16={cfg.FP16}  vllm={cfg.LOAD_VLLM}")

    print("[bench] 加载模型（首次 30~90s）...")
    model = t3.load_model()

    cap = probe_capabilities(model)
    if args.probe:
        print("\n[probe] 只探测，不合成。")
        return 0

    applied = {}
    if args.nfe or args.cfg is not None:
        try:
            import tts_fast as tf
            applied = tf.apply_flow_params(getattr(model, "model", model),
                                           nfe=args.nfe or None, cfg_rate=args.cfg)
        except Exception as e:
            print(f"[inject] 注入失败，按仓库默认参数继续：{type(e).__name__}: {e}")

    import torch
    import torchaudio

    # 参考音特征缓存：生产路径（tts_cosyvoice3.py）就是挂 spk2info 跑的。
    # bench 不挂的话，prep 里含的是"每条重算 campplus + speech tokenizer"的旧口径，
    # 量出来的 prep 会比实际跑批高 0.08~0.29s，和日志里的 [spk] 时长强相关。
    spk_cached = not args.no_spk_cache
    if spk_cached:
        try:
            # 这两个是 tts_cosyvoice3.py 里的私有/半私有助手：一个保证命中缓存后
            # 仍按当前指令重新 token 化，一个把参考音特征预计算进 frontend.spk2info。
            t3._patch_frontend_for_cache(model)
            t3.register_cached_speakers(model)
            print("[cache] 已挂 spk2info：prep 只剩文本侧准备（要旧口径加 --no-spk-cache）")
        except Exception as e:  # 上游改名/结构变化时不能把整份测量带崩
            spk_cached = False
            print(f"[cache] 挂载失败，退回旧口径（prep 会含每条重算的参考音特征）："
                  f"{type(e).__name__}: {e}")
    else:
        print("[cache] 未挂 spk2info：prep 仍含每条重算的参考音特征（旧口径）")

    rec = {}
    install_stage_timers(model, rec)

    tmp_dir = os.path.join(cfg.BASE_DIR, "_bench_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_wav = os.path.join(tmp_dir, "b.wav")

    rows_stat = []
    # 先按音色预热，再开 GPU 采样：否则冷启动那几条会把 util_mean 拉低一截
    warmup_speakers(model, jobs, spk_cached)

    sampler = GpuSampler()
    sampler.start()

    print("[bench] 开始测量...")
    for idx, job in enumerate(jobs):
        rec.clear()
        t_all = time.perf_counter()
        wav = None
        t_first = None
        sync()
        for out in model.inference_instruct2(
                job["text"], job["instruct"].text, job["spk"]["prompt_wav_abs"],
                zero_shot_spk_id=(job["spk"]["id"] if spk_cached else ""), stream=False,
                speed=job["speed"], text_frontend=cfg.TEXT_FRONTEND):
            if t_first is None:
                t_first = time.perf_counter()
            wav = out["tts_speech"]
        sync()

        t0 = time.perf_counter()
        if wav is not None:
            torchaudio.save(tmp_wav, wav, model.sample_rate)
        t_save = time.perf_counter() - t0
        t_wall = time.perf_counter() - t_all

        if idx < args.warmup or wav is None or wav.numel() == 0:
            continue

        r = {
            "wall": t_wall,
            "prep": rec.get("prep_textnorm", 0.0) + rec.get("prep_frontend", 0.0),
            "prep_textnorm": rec.get("prep_textnorm", 0.0),
            "prep_frontend": rec.get("prep_frontend", 0.0),
            "prep_prompt_feat": rec.get("prep_prompt_feat", 0.0),
            "prep_prompt_token": rec.get("prep_prompt_token", 0.0),
            "prep_spk_emb": rec.get("prep_spk_emb", 0.0),
            "llm": rec.get("llm", 0.0),
            "llm_ttft": rec.get("llm_ttft", 0.0),
            "llm_tokens": rec.get("llm_tokens", 0),
            "t2w": rec.get("t2w", 0.0),
            "flow": rec.get("flow", 0.0),
            "hift": rec.get("hift", 0.0),
            "save": t_save,
            "ttfa": (t_first - t_all) if t_first else 0.0,
            "dur": wav.shape[-1] / model.sample_rate,
            "text_chars": len(job["text"]),
            "text_tokens": token_count(model, job["text"]),
            "instruct_chars": len(job["instruct"].text),
            "instruct_tokens": token_count(model, job["instruct"].text),
            "n_samples": int(wav.shape[-1]),
            "spk": job["spk"]["id"],
            "tag": job["instruct"].tag,
        }
        r["other"] = max(t_wall - r["prep"] - r["llm"] - r["t2w"] - r["save"], 0.0)
        rows_stat.append(r)
        print(f"  [{len(rows_stat)}/{args.n}] {r['tag']:<12} {r['spk']:<12} "
              f"wall {t_wall:5.2f}s = prep {r['prep']:.2f} + llm {r['llm']:.2f}"
              f"({r['llm_tokens']} tok) + t2w {r['t2w']:.2f} + save {r['save']:.2f}",
              flush=True)

    sampler.stop()

    try:
        os.remove(tmp_wav)
        os.rmdir(tmp_dir)
    except OSError:
        pass

    if not rows_stat:
        raise SystemExit("没有任何成功样本，先看上面的报错")

    # ---------------- 汇总 ----------------
    def mean(k):
        return statistics.fmean(r[k] for r in rows_stat)

    wall, prep, llm, t2w, save, other = (mean("wall"), mean("prep"), mean("llm"),
                                        mean("t2w"), mean("save"), mean("other"))
    dur = mean("dur")
    flow, hift = mean("flow"), mean("hift")
    tokens = mean("llm_tokens")
    walls = [r["wall"] for r in rows_stat]

    print("\n" + "=" * 76)
    print(f"n={len(rows_stat)}  平均音频 {dur:.2f}s  平均墙钟 {wall:.3f}s  "
          f"RTF {wall / dur:.3f}  吞吐 {len(rows_stat) / sum(walls):.2f} 条/秒")
    print("-" * 76)
    for label, val in (("CPU 准备 textnorm+frontend", prep),
                       ("LLM 自回归解码", llm),
                       ("token2wav (flow+hift)", t2w),
                       ("落盘 torchaudio.save", save),
                       ("其余（调度/生成器）", other)):
        print(f"  {label:<26} {val:6.3f} s   {val / wall * 100:5.1f}%")
    print("-" * 76)
    print(f"  token2wav 明细：flow {flow:.3f}s ({flow / wall * 100:.1f}%)  "
          f"hift {hift:.3f}s ({hift / wall * 100:.1f}%)")
    print(f"  LLM 明细：{tokens:.1f} token/条  首 token {mean('llm_ttft') * 1000:.0f} ms  "
          f"{llm / tokens * 1000 if tokens else 0:.2f} ms/token")
    print(f"  CPU 准备明细：prompt 特征 {mean('prep_prompt_feat'):.3f}s  "
          f"prompt token {mean('prep_prompt_token'):.3f}s  "
          f"音色 emb {mean('prep_spk_emb'):.3f}s  （均为 prep 的子项，不重复相加）")
    print("-" * 76)
    print("  端到端分布：", dist([r["wall"] for r in rows_stat], "s"))
    print("  形状分布（决定能否静态化 / pad 到多长）：")
    ttoks = [r["text_tokens"] for r in rows_stat if r["text_tokens"]]
    print("    文本 token  : " + (dist(ttoks) if ttoks else "（拿不到 tokenizer，用字符数代替）"))
    print("    文本 chars  : " + dist([r["text_chars"] for r in rows_stat]))
    print("    指令 chars  : " + dist([r["instruct_chars"] for r in rows_stat]))
    itoks = [r["instruct_tokens"] for r in rows_stat if r["instruct_tokens"]]
    if itoks:
        print("    指令 tokens : " + dist(itoks))
    print("    音频样本数  : " + dist([r["n_samples"] for r in rows_stat]))
    print("    音频时长(s) : " + dist([r["dur"] for r in rows_stat]))
    print("-" * 76)

    gpu = sampler.report()
    if gpu:
        print(f"  GPU：均值 {gpu['util_mean']:.1f}%  P90 {gpu['util_p90']:.0f}%  "
              f"峰值 {gpu['util_max']:.0f}%  <10% 占比 {gpu['idle_ratio'] * 100:.1f}%  "
              f"显存峰 {gpu['mem_peak_mb']:.0f} MB  （采样后端 {gpu['backend']}）")
    else:
        print("  GPU：未采到数据（没装 pynvml 且 nvidia-smi 不可用）")

    # 参考音帧预算：flow 会把参考音整段过 10 步 CFG DiT，最后才切掉
    # （flow.py:386 拼接 prompt_token，:396-411 整段去噪，:412 只保留生成部分）。
    # 所以 t2w 的帧数 ≈ 2×(参考音 token + 生成 token)，参考音越长越亏，且亏的部分完全无用。
    refs_sec = {}
    for spk in cfg.SPK_POOL:
        try:
            info = torchaudio.info(spk["prompt_wav_abs"])
            refs_sec[spk["id"]] = info.num_frames / info.sample_rate
        except Exception:
            pass
    if refs_sec:
        gen_frames = dur * 50            # 24 kHz，token 25 fps → mel 50 fps
        print("  参考音帧预算（每条 t2w 实际过 DiT 的帧数）：")
        for sid, sec in sorted(refs_sec.items(), key=lambda kv: -kv[1]):
            rf = sec * 50
            share = rf / (rf + gen_frames) if (rf + gen_frames) else 0
            save = max(sec - 4.0, 0) * 0.068   # flow 50ms/秒 + prep 18ms/秒
            print(f"    {sid:<12} {sec:5.2f}s → {rf:4.0f} 帧，占总帧数 {share * 100:4.1f}%"
                  f"（生成端仅 {gen_frames:4.0f} 帧）"
                  + (f"  裁到 4s 约省 {save:.2f}s/条" if save > 0.02 else "  已在建议区间"))

    print("=" * 76)
    print("判读：")
    if llm / wall > 0.6 and (gpu is None or gpu["util_mean"] < 60):
        print("  → LLM 解码占大头且 GPU 没打满：batch=1 逐 token 的同步开销。")
        print("    首选 --vllm（合批解码），再配合多次并发喂请求；单条延迟会升，吞吐是目标。")
    if (flow + hift) / wall > 0.4:
        print("  → flow/hift 是热点：先试 --trt（flow decoder TensorRT），")
        print("    其次把同音色同指令的样本凑批过 token2wav。")
    if refs_sec:
        worst = max(refs_sec.items(), key=lambda kv: kv[1])
        if worst[1] > 8:
            print(f"  → 参考音 {worst[0]} 有 {worst[1]:.1f}s：flow 每次都把它整段过一遍 DiT 再切掉，"
                  f"白算 {worst[1] * 50:.0f} 帧。裁到 3~4s 是本次最无损的一刀。")
    if prep / wall > 0.15:
        print("  → CPU 准备占比高：prompt 特征按音色缓存（register_cached_speakers），别在这里加卡。")
    if prep > 0 and mean("prep_spk_emb") / prep > 0.5:
        print("  → prep 里音色 embedding 占了一半以上：campplus 每次都在跑，缓存收益最大。")
    if args.no_empty_cache:
        print("  → 本次已禁用逐条 empty_cache，可与默认跑法的墙钟直接对比。")
    else:
        print("  → 再跑一次加 --no-empty-cache，差值就是逐条清空分配器的固定成本。")
    if applied:
        print(f"  → 本次已注入加速参数：{applied}")
    print("=" * 76)

    # ---------------- 存档 ----------------
    out_path = args.out_json or os.path.join(
        _HERE, "bench_out", "bench_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    report = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": {k: v for k, v in vars(args).items()},
        "capability": cap,
        "injected": {k: list(v) for k, v in applied.items()},
        "stages_sec": {k: round(v, 4) for k, v in (
            ("wall", wall), ("prep", prep), ("llm", llm), ("t2w", t2w),
            ("save", save), ("other", other), ("flow", flow), ("hift", hift))},
        "stage_share": {k: round(v / wall, 4) for k, v in (
            ("prep", prep), ("llm", llm), ("t2w", t2w), ("save", save), ("other", other))},
        "summary": {
            "n": len(rows_stat),
            "mean_audio_sec": round(dur, 3),
            "mean_wall_sec": round(wall, 4),
            "rtf": round(wall / dur, 4),
            "throughput_per_sec": round(len(rows_stat) / sum(walls), 3),
            "llm_tokens": round(tokens, 1),
            "llm_ttft_ms": round(mean("llm_ttft") * 1000, 1),
            "ms_per_token": round(llm / tokens * 1000, 2) if tokens else None,
        },
        "gpu": gpu,
        "refs_sec": {k: round(v, 3) for k, v in refs_sec.items()},
        "spk_cached": spk_cached,
        "per_sample": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                       for r in rows_stat],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[bench] 结果已存：{out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
