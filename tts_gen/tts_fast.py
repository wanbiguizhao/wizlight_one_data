#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tts_fast.py —— 在 tts_cosyvoice3.py 之上加一层"推理加速控制"，不动原脚本。

定位：原脚本解决的是"生成什么"，本文件解决的是"同样的东西怎么算得更快"。
两者产物格式一致（manifest.csv / failed.csv / stats.json），默认写到
wav_cosyvoice3_fast/，不覆盖已有产物。

为什么单独一个文件而不是改原脚本：
  原脚本的扩增策略、manifest、resume 已经调通且被下游依赖；加速开关全是
  "模型内部参数注入"，属于横切关注点。混在一起会让"数据生成失败"和
  "加速注入失败"两类问题互相掩盖。

三层加速，按实测收益排序（依据 README 的 1.746s/条、GPU 34.6%）：

  L1 参数层（零风险，收益最大）
     --nfe 6      flow 的 DiT 采样步数 10→6，token2wav 段直接减半左右
     --cfg 1.1    CFG 引导强度 0.7→1.1，instruct2 的指令更容易生效
     这两项都不改仓库源码，靠运行时反射找到持有该属性的子模块再改。

  L2 输出层（省 IO，不省算力）
     --sr 16000   直接以 16kHz 落盘。意图模型输入就是 16k，省掉下游转码
                  和 1/3 的磁盘读写。40 小时音频量级下这部分很实在。

  L3 图化层（实验性，默认关）
     --graph      把 flow 里 DiT 的单步前向捕获成 CUDA Graph，消掉逐 kernel
                  launch 的开销。收益只在 flow 段，且必须和基线做一致性对比。

不做什么（说清楚，避免期待落空）：
  - 不做真 batch：CosyVoice 的 llm_job / tts 是 batch=1 硬编码，改它需要动
    仓库里的张量拼接和 per-sample 条件对齐，单文件做不到、也无法在这里验证。
    真要合批走 --vllm（官方已在 cosyvoice/cli/model.py 里接了 vLLM 连续批处理）。
  - 不做 TensorRT：CosyVoice3 的 DiT 在 TRT fp16 上有已知问题，得留 fp32，
    收益不稳定，先不做。

用法：

    # 0) 只探测：模型内部哪些属性能注入，不改任何东西
    python tts_gen/tts_fast.py --probe

    # 1) 小样本对比：先跑基线拿 RTF，再跑加速版，听 5 条确认音质没崩
    python tts_gen/tts_fast.py --limit 10 --nfe 6 --cfg 1.1 --sr 16000

    # 2) 全量
    python tts_gen/tts_fast.py --nfe 6 --cfg 1.1 --sr 16000 --concurrency 2

    # 3) 只验证图化是否真的更快、音频是否一致
    python tts_gen/tts_fast.py --limit 10 --graph

产物在 wav_cosyvoice3_fast/ 下，结构与原脚本相同。
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import tts_config as cfg
import instruct_pool as ip
import tts_cosyvoice3 as t3


# ============================================================ 属性注入

def _owners(root, attr):
    """遍历 root 下所有子模块，返回 [(限定名, 模块)] 里持有 attr 的那些。

    为什么不直接写 inner.flow.decoder.inference_cfg_rate：
    不同版本 CosyVoice 的类层级改过名字（CausalMaskedDiffWithDiT /
    MaskedDiffWithXvec / CausalConditionalCFM …），写死路径必然在某次更新后
    静默失效。反射找持有者，找不到就明确报"没有注入点"，而不是假装改成功了。
    """
    hits = []
    for name, mod in root.named_modules():
        if hasattr(mod, attr):
            hits.append((name or "<root>", mod))
    return hits


def _accepts(mod_fn, kw="n_timesteps"):
    """目标函数是否接受 kw 关键字（用于 safe 注入，避免 TypeError）。"""
    try:
        import inspect
        sig = inspect.signature(mod_fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())


def force_nfe_at_callsite(flow, nfe):
    """CosyVoice3 的 n_timesteps 是**调用点的字面量**，属性注入必然失败。

    flow.py:404-411（CausalMaskedDiffWithDiT.inference）里写死了：
        feat, _ = self.decoder(mu=..., mask=..., spks=..., cond=..., n_timesteps=10, streaming=...)
    所以 nfe 不在任何模块的属性上，反射找不到。这里改走"包一层 decoder"：
    调用时把 n_timesteps 覆盖成目标值，等价于改源码里的那个 10，但不碰仓库文件。
    同一个 decoder 只包一次（幂等），并打印里层原本的值。
    """
    dec = getattr(flow, "decoder", None)
    if dec is None or not hasattr(dec, "forward"):
        return {}

    prev = getattr(dec, "_nfe_forced", None)
    if prev == int(nfe):
        return {f"{type(dec).__name__}.forward(n_timesteps)": ("已注入", int(nfe))}

    # 始终包**原始** forward，否则二次注入会套娃：外层新值被内层旧值覆盖。
    orig = getattr(dec, "_nfe_orig_forward", None) or dec.forward
    if not _accepts(orig):
        return {}

    def patched(self, *args, **kwargs):
        kwargs["n_timesteps"] = int(nfe)
        return orig(*args, **kwargs)

    import types
    dec.forward = types.MethodType(patched, dec)
    dec._nfe_forced = int(nfe)
    dec._nfe_orig_forward = orig
    return {f"{type(dec).__name__}.forward(n_timesteps)": ("仓库默认 10", int(nfe))}


def apply_flow_params(inner, nfe=None, cfg_rate=None, verbose=True):
    """把 nfe / cfg 注入 flow 子图，返回实际生效的项。

    三条注入路径，按"离调用点由远到近"：
      1) cfm_params 字典（老版本构造参数）里的 inference_cfg_rate / n_timesteps
      2) 模块直接属性（self.inference_cfg_rate —— CosyVoice2/3 这条是真的存在）
      3) decoder 调用的字面量 n_timesteps=10 —— 反射拿不到，只能包 decoder.forward
    """
    result = {}
    flow = getattr(inner, "flow", None)
    if flow is None:
        print("[inject] 找不到 inner.flow，跳过参数注入")
        return result

    if nfe is None and cfg_rate is None:
        if verbose:
            print("[inject] 未请求注入（--nfe / --cfg 都没给）：保持仓库默认 "
                  "n_timesteps=10、inference_cfg_rate=0.7")
        return result

    if cfg_rate is not None:
        for name, mod in _owners(flow, "inference_cfg_rate"):
            old = getattr(mod, "inference_cfg_rate")
            if not isinstance(old, (int, float)):
                continue
            setattr(mod, "inference_cfg_rate", float(cfg_rate))
            result[f"{name}.inference_cfg_rate"] = (old, float(cfg_rate))
        for name, mod in _owners(flow, "cfm_params"):
            d = getattr(mod, "cfm_params")
            if isinstance(d, dict) and "inference_cfg_rate" in d:
                old = d["inference_cfg_rate"]
                d["inference_cfg_rate"] = float(cfg_rate)
                result[f"{name}.cfm_params.inference_cfg_rate"] = (old, float(cfg_rate))

    if nfe is not None:
        for name, mod in _owners(flow, "n_timesteps"):
            old = getattr(mod, "n_timesteps")
            if not isinstance(old, int):
                continue
            setattr(mod, "n_timesteps", int(nfe))
            result[f"{name}.n_timesteps"] = (old, int(nfe))
        for name, mod in _owners(flow, "cfm_params"):
            d = getattr(mod, "cfm_params")
            if isinstance(d, dict) and "n_timesteps" in d:
                old = d["n_timesteps"]
                d["n_timesteps"] = int(nfe)
                result[f"{name}.cfm_params.n_timesteps"] = (old, int(nfe))
        if not any(k.endswith(".n_timesteps") for k in result):
            result.update(force_nfe_at_callsite(flow, nfe))

    if verbose:
        if result:
            print("[inject] 已生效：")
            for k, (old, new) in result.items():
                print(f"         {k}: {old} -> {new}")
        else:
            print("[inject] 请求了注入但一处都没成功。常见原因：")
            print("         · --cfg 的目标属性不存在（该版本没接 CFG）")
            print("         · decoder.forward 不接受 n_timesteps 关键字（函数签名不同）")
            print("         用 --probe 看模块树；仍不行再去改 cosyvoice/flow/flow.py:409。")
    return result


def describe_flow(inner):
    """--probe 用：打印 flow 子图的模块树和可疑属性，确认能不能注入。"""
    flow = getattr(inner, "flow", None)
    if flow is None:
        print("[probe] 无 inner.flow")
        return
    print(f"[probe] inner.flow = {type(flow).__name__}")
    seen = 0
    for name, mod in flow.named_modules():
        if not name:
            continue
        attrs = [a for a in ("inference_cfg_rate", "n_timesteps", "cfm_params",
                             "streaming", "token_frame_rate")
                 if hasattr(mod, a)]
        mark = "  <== 可注入" if attrs else ""
        print(f"  {name:<48} {type(mod).__name__:<28} {attrs}{mark}")
        seen += 1
        if seen > 60:
            print("  ...（超过 60 个模块，截断）")
            break
    for attr in ("inference_cfg_rate", "n_timesteps"):
        hits = _owners(flow, attr)
        print(f"[probe] {attr} 持有者 {len(hits)} 个：{[n for n, _ in hits]}")

    # n_timesteps 在 CosyVoice3 里通常是 flow.py 的调用点字面量（n_timesteps=10），
    # 属性上找不到，所以单独判断 decoder.forward 能不能接关键字，这才是 --nfe 的真实注入点。
    dec = getattr(flow, "decoder", None)
    if dec is None:
        print("[probe] flow 无 decoder 子模块，--nfe 无法注入")
        return
    print(f"[probe] flow.decoder = {type(dec).__name__}")
    print(f"[probe] decoder.forward 接受 n_timesteps 关键字：{_accepts(dec.forward)}"
          f"  → --nfe {'可注入（包 forward）' if _accepts(dec.forward) else '不可注入'}")
    print(f"[probe] decoder 有 inference_cfg_rate 属性："
          f"{hasattr(dec, 'inference_cfg_rate')}"
          f"（当前 {getattr(dec, 'inference_cfg_rate', None)}）→ --cfg 走属性注入")


# ============================================================ CUDA Graph

class GraphEstimator:
    """给 flow 的 DiT estimator 包一层 CUDA Graph。

    原理：DiT 在 NFE 步里每步都是同 shape 的一次前向，形状完全一致，所以
    只需要捕获一张图，然后 replay N 次。捕获进去的是这一串 kernel 的 DAG，
    重放时 CPU 只发一条命令，消掉逐 kernel launch 的间隙。

    三个必须守住的点：
      1) 输入必须是静态 tensor。每次 replay 前把真实数据 copy_ 进静态 buffer，
         不能让图捕获到会被复用的临时内存——否则重放时数据会错乱且不报错。
      2) 输出必须 clone。图里的输出 buffer 是固定的，调用方如果延迟消费
         （比如攒完 6 步再拼），拿到的是同一块内存，后一步会覆盖前一步。
      3) torch.cuda.graph 之外要有 warmup。首次前向会触发 cudnn 选算法和
         内存池扩容，这些发生在捕获期间就被固化进图里了。

    任何一步失败都整体禁用并回退到原始 forward，不抛异常——加速不能成为
    数据生产的新故障点。
    """

    def __init__(self, mod, warmup=3, max_graphs=16, verbose=True):
        self.mod = mod
        self.orig = mod.forward
        self.warmup = warmup
        self.max_graphs = max_graphs
        self.graphs = {}
        self.enabled = True
        self.hits = 0
        self.misses = 0
        self.verbose = verbose
        mod.forward = self._call

    @staticmethod
    def _split(args, kw):
        """kwargs 按 key 排序展开成固定顺序，保证捕获与重放看到同一份布局。

        必须支持 kwargs：flow.py:404 用 self.decoder(mu=..., mask=..., spks=...,
        cond=..., n_timesteps=10, streaming=...) 关键字调用；estimator 侧
        flow_matching.py:128 也带 streaming= 关键字。只收 *args 的话，参数绑定
        阶段就抛 TypeError，try/except 根本进不去，回退保护形同虚设。
        """
        keys = sorted(kw)
        return list(args) + [kw[k] for k in keys], keys

    def _key(self, flat):
        import torch
        parts = []
        for a in flat:
            if torch.is_tensor(a):
                parts.append(("t", tuple(a.shape), str(a.dtype)))
            else:
                parts.append(("v", type(a).__name__, repr(a)))
        return tuple(parts)

    def _capture(self, args, kw):
        import torch
        sargs = [a.clone() if torch.is_tensor(a) else a for a in args]
        skw = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kw.items()}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup):
                self.orig(*sargs, **skw)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
            out = self.orig(*sargs, **skw)
        flat, _ = self._split(args, kw)
        self.graphs[self._key(flat)] = (g, sargs, sorted(kw), skw, out)

    def _call(self, *args, **kw):
        import torch
        if not self.enabled or not torch.cuda.is_available():
            return self.orig(*args, **kw)
        try:
            flat, keys = self._split(args, kw)
            key = self._key(flat)
            if key not in self.graphs:
                if len(self.graphs) >= self.max_graphs:
                    self.enabled = False
                    self.mod.forward = self.orig
                    print(f"[graph] 形状桶已满（{self.max_graphs} 个），"
                          f"为防显存累积整体回退（hits={self.hits}）")
                    return self.orig(*args, **kw)
                self._capture(args, kw)
                self.misses += 1
            g, sargs, kw_keys, skw, out = self.graphs[key]
            for s, a in zip(sargs, args):
                if torch.is_tensor(a):
                    s.copy_(a)
            for k in kw_keys:
                if torch.is_tensor(skw[k]):
                    skw[k].copy_(kw[k])
            g.replay()
            self.hits += 1
            return out.clone()
        except Exception as e:
            self.enabled = False
            self.mod.forward = self.orig
            print(f"[graph] 捕获/重放失败，已整体回退到原始 forward："
                  f"{type(e).__name__}: {e}")
            return self.orig(*args, **kw)

    def report(self):
        return {"graph_hits": self.hits, "graph_captures": self.misses,
                "graph_enabled": self.enabled}


def install_cuda_graph(inner, max_graphs=16):
    """把 flow.decoder.estimator（DiT）换成 GraphEstimator。

    **只能包叶子模块，绝不能包 decoder 容器。** 这是 11:34 那次全线失败的成因：
    decoder(CausalConditionalCFM) 和它的 estimator(DiT) 参数量完全相同（参数都
    挂在 DiT 上），而 named_modules() 先返回容器，`sort(reverse=True)` 是稳定排序
    → cands[0] 落在 decoder 上。一旦 decoder.forward 被换成只收 *args 的 _call，
    flow.py:404 的关键字调用（mu=/mask=/spks=/cond=/n_timesteps=/streaming=）
    在**参数绑定阶段**就抛 TypeError，try/except 进不去，回退保护完全失效。
    """
    flow = getattr(inner, "flow", None)
    if flow is None:
        print("[graph] 没有 inner.flow，跳过")
        return None
    dec = getattr(flow, "decoder", None)
    mod = getattr(dec, "estimator", None) if dec is not None else None
    if mod is None:
        # 兜底：找"没有带参子模块"的叶子，容器会被排除
        leaf = []
        for name, m in flow.named_modules():
            if not name or len(list(m.parameters())) == 0:
                continue
            if any(len(list(c.parameters())) > 0 for c in m.children()):
                continue
            leaf.append((sum(p.numel() for p in m.parameters()), name, m))
        if not leaf:
            print("[graph] 找不到可包装的叶子模块，跳过")
            return None
        leaf.sort(reverse=True, key=lambda x: x[0])
        _, name, mod = leaf[0]
        print(f"[graph] 未发现 decoder.estimator，兜底选中叶子：{name}")
    n = sum(p.numel() for p in mod.parameters())
    print(f"[graph] 选定 estimator：{type(mod).__name__}（{n / 1e6:.1f}M 参数，"
          f"形状桶上限 {max_graphs}）")
    if n < 50e6:
        print(f"[graph] 警告：该模块只有 {n / 1e6:.1f}M 参数，可能不是 DiT，图化收益存疑")
    return GraphEstimator(mod, max_graphs=max_graphs)


# ============================================================ 采样率

def to_rate(wav, src_sr, dst_sr):
    """只在需要时重采样；16k 落盘省 IO，也让下游不用再转一次。"""
    import torchaudio
    if not dst_sr or dst_sr == src_sr:
        return wav, src_sr
    return torchaudio.functional.resample(wav, src_sr, dst_sr), dst_sr


# ============================================================ 调度

def sort_jobs(jobs, mode="balanced"):
    """决定作业的派发顺序。三种模式：

    mode="spk"（旧行为，就是"刚开始全是 female"的成因）
        按 (音色, 指令, 文本长度) 排序。spk_id 参与首键且是字符串比较，
        spk_female < spk_male < spk_male2，于是整个任务的前 1/3 全是 female，
        接着才是 male、male2。

    mode="balanced"（默认）
        长度做首键，同长度聚一起（少切形状）；指令族与音色在组内双重轮转。

        这里踩过一个坑，必须留档：原实现把 instruct.tag 放在首键
        （key=(tag, len)），sorted() 就是字母序，于是派发变成
            emo_angry -> emo_happy -> emo_sad -> neutral
            -> spd_fast -> spd_slow -> vol_loud -> vol_soft
        的"一族跑完再下一族"。后果是任何时刻的产出分布都是偏的：跑到
        emo_sad 时目录里只有 angry/happy、neutral 一条都没有；中途崩一次
        就直接丢掉后面三族。更麻烦的是，这样"抽样失效"和"还没轮到"在只看
        产出目录时完全无法区分。所以 tag 只能当组内轮转维度，不能当排序主键。

    mode="none"  保持 plan_jobs 的原始顺序（按 row_id）。
    """
    if mode == "none":
        return list(jobs)
    if mode == "spk":
        return sorted(jobs, key=lambda j: (j["spk"]["id"], j["instruct"].tag, len(j["text"])))

    spk_ids = sorted({j["spk"]["id"] for j in jobs})
    tags = sorted({j["instruct"].tag for j in jobs})
    groups = {}
    for j in jobs:
        groups.setdefault(len(j["text"]), {}).setdefault(
            (j["instruct"].tag, j["spk"]["id"]), []).append(j)
    out = []
    for ln in sorted(groups):
        bykey = groups[ln]
        idx = {(t, s): 0 for t in tags for s in spk_ids}
        left = sum(len(v) for v in bykey.values())
        while left:
            for t in tags:          # 每轮先把所有指令族过一遍
                for s in spk_ids:   # 族内再按音色轮转
                    k = (t, s)
                    q = bykey.get(k) or []
                    if idx[k] < len(q):
                        out.append(q[idx[k]])
                        idx[k] += 1
                        left -= 1
    return out


# ============================================================ 主流程

def _fmt_sec(sec):
    """把秒数写成人看的时间：4.2s / 1分12秒 / 1小时23分。"""
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{int(sec // 60)}分{int(sec % 60):02d}秒"
    return f"{int(sec // 3600)}小时{int(sec % 3600 // 60):02d}分"


def _timing_writer(path):
    """分块计时落盘（追加）。文件不存在时写表头，之后纯追加，避免中途 BOM。"""
    new = not os.path.exists(path)
    f = open(path, "a", encoding="utf-8", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["chunk", "first_idx", "last_idx", "items", "ok", "fail", "skip",
                    "wall_sec", "sec_per_item", "audio_sec", "rtf", "finished_at"])
    return f, w


def run(model, jobs, out_dir, skip, stats, mf, fw, ff, target_sr, concurrency,
        report_every=50, live=False):
    """单线程主循环；concurrency>1 时退回复用原脚本的并发实现。

    为什么默认不并发：README 实测 2 并发 GPU 41.2%、4 并发掉到 33.4%，
    说明多线程在这个 batch=1 的实现里只是争 GIL 和 CUDA 上下文，不划算。
    真要并发，配合 --vllm 才有意义。

    计时口径（report_every 条一批，默认 50）：
      本批  = 这一批的墙钟总时长（含失败重试的等待）
      s/条  = 本批墙钟 / 本批处理条数（最直观的"一条要多久"）
      RTF   = 本批墙钟 / 本批产出的音频秒数；<1 表示比实时快
      ETA   = 用**最近一批**的速度外推剩余，比累计平均更贴近当下的机器状态
              （启动阶段含模型预热，累计平均会被早期的慢速拖住，ETA 显得偏长）
    每批同时写一行到 timing_chunks.csv，方便事后做加速参数的前后对比。
    """
    if concurrency > 1:
        print(f"[run] 并发 {concurrency}（注意：仅当 LLM 走 vLLM 时才真有效）")
        t3.run_parallel(model, jobs, out_dir, skip, stats, mf, fw, ff, concurrency)
        return

    t0 = time.time()
    total = len(jobs)
    report_every = max(1, int(report_every or 1))
    timing_f, timing_w = _timing_writer(os.path.join(out_dir, "timing_chunks.csv"))
    chunk = {"idx": 1, "n": 0, "t": t0, "ok": 0, "fail": 0, "skip": 0,
             "audio": 0.0, "first": 0}
    last_rate = 0.0   # 最近一批的 条/秒，用来做 ETA

    def _report(n):
        nonlocal last_rate
        el = time.time() - chunk["t"]
        items = chunk["n"] or 1
        spi = el / items
        rtf = el / chunk["audio"] if chunk["audio"] > 0 else 0.0
        if spi > 0:
            last_rate = 1.0 / spi
        left = total - n
        eta = left * spi
        done = stats["ok"] + stats["fail"] + stats["skip"]
        cum_el = time.time() - t0
        cum_rate = done / cum_el if cum_el > 0 else 0
        end_at = time.strftime("%H:%M:%S", time.localtime(time.time() + eta))
        print(f"[batch {chunk['idx']}] {chunk['first'] or n}-{n}/{total}  "
              f"{items} 条 用 {_fmt_sec(el)}  {spi:.2f}s/条  "
              f"音频 {chunk['audio']:.1f}s  RTF {rtf:.2f}  "
              f"ok={chunk['ok']} fail={chunk['fail']} skip={chunk['skip']}")
        print(f"           累计 {cum_rate:.2f} 条/s | 本批速率 {last_rate:.2f} 条/s | "
              f"剩 {left} 条 ETA {_fmt_sec(eta)}（约 {end_at} 结束）")
        timing_w.writerow([chunk["idx"], chunk["first"] or n, n, items, chunk["ok"],
                           chunk["fail"], chunk["skip"], round(el, 2), round(spi, 4),
                           round(chunk["audio"], 2), round(rtf, 3), end_at])
        timing_f.flush()
        chunk.update(idx=chunk["idx"] + 1, n=0, t=time.time(), ok=0, fail=0,
                     skip=0, audio=0.0, first=0)

    for n, job in enumerate(jobs, 1):
        rel = t3.job_basename(job)
        if rel in skip:
            stats["skip"] += 1
            chunk["n"] += 1
            chunk["skip"] += 1
            if not chunk["first"]:
                chunk["first"] = n
            if live:
                print(f"\r  {n}/{total} 跳过(已存在) 累计 {stats['ok']} 条 ", end="")
            if chunk["n"] >= report_every or n == total:
                _report(n)
            continue
        wav, duration, rms, last_err = None, None, None, ""
        for attempt in range(cfg.MAX_RETRY + 1):
            try:
                wav, duration, rms = t3.synthesize(model, job)
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < cfg.MAX_RETRY:
                    print(f"[retry {attempt + 1}] row {job['row_id']} "
                          f"{job['instruct'].tag}: {last_err}")
                    t3._empty_cache()
                    time.sleep(1.0)
                else:
                    if "out of memory" in last_err.lower():
                        print("[fatal] 显存不足，建议关掉 --graph 或降低并发")
                        traceback.print_exc()

        if wav is None:
            t3.record_failure(job, rel, last_err, stats, fw, ff)
            chunk["fail"] += 1
        else:
            out_wav, out_sr = to_rate(wav, model.sample_rate, target_sr)
            duration = out_wav.shape[-1] / out_sr
            rms = float(out_wav.pow(2).mean().sqrt())
            t3.record_success(job, rel, out_wav, duration, rms, out_sr,
                              out_dir, stats, mf, fw, ff)
            chunk["ok"] += 1
            chunk["audio"] += float(duration)

        chunk["n"] += 1
        if not chunk["first"]:
            chunk["first"] = n
        if live:
            el = time.time() - t0
            spi = el / n
            print(f"\r  {n}/{total} ok={stats['ok']} {spi:.2f}s/条 "
                  f"剩约 {_fmt_sec((total - n) * spi)}   ", end="", flush=True)
        if chunk["n"] >= report_every or n == total:
            _report(n)

    timing_f.close()
    if live:
        print()  # 收尾换行，别让最后一行状态粘在后续输出上


def main(argv=None):
    ap = argparse.ArgumentParser(description="CosyVoice3 批量合成的加速控制层")
    ap.add_argument("--csv", default=cfg.INPUT_CSV)
    ap.add_argument("--out-dir", default=os.path.join(cfg.BASE_DIR, "wav_cosyvoice3_fast"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--variants", default="", help="如 3-5 或 2，覆盖扩增条数")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--nfe", type=int, default=0,
                    help="flow 采样步数，0=不改（建议 6；10 是默认，4 以下音质开始掉）")
    ap.add_argument("--cfg", type=float, default=None,
                    help="CFG 引导强度，留空=不改（建议 1.0~1.2；太低会让 instruct 失效）")
    ap.add_argument("--sr", type=int, default=0,
                    help="输出采样率，0=模型原生（24k）；16000 适合意图识别数据")
    ap.add_argument("--graph", action="store_true", help="给 flow 的 DiT 单步前向开 CUDA Graph")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--vllm", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--probe", action="store_true", help="只探测可注入点，不合成")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不加载模型")
    ap.add_argument("--empty-cache-every", type=int, default=0)
    ap.add_argument("--sort", choices=["balanced", "spk", "none"], default="balanced",
                    help="派发顺序：balanced=音色轮转（默认）；spk=按音色分块（旧行为，"
                         "会导致前 1/3 全是同一个音色）；none=按 row_id")
    ap.add_argument("--report-every", type=int, default=50,
                    help="每多少条打一批汇总（墙钟/每条约时/产出音频秒数/RTF/ETA），"
                         "默认 50；每批同时追加一行到 timing_chunks.csv")
    ap.add_argument("--live", action="store_true",
                    help="每处理完一条就原地刷新一行倒计时（\\r 覆盖），适合盯着终端看实时进度")
    args = ap.parse_args(argv)

    cfg.OUT_DIR = args.out_dir or cfg.OUT_DIR
    if args.vllm:
        cfg.LOAD_VLLM = True
    if args.fp16:
        cfg.FP16 = True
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
    t3.resolve_spk_pool()

    pools = ip.build_pools()
    weights = ip.normalize_weights(cfg.GROUP_WEIGHTS, pools)
    rows = t3.read_rows(args.csv, cfg.TEXT_COLUMN)
    items = t3.build_unique_texts(rows, cfg.TEXT_COLUMN)[args.offset:]
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("筛选后没有待处理文本")

    jobs = sort_jobs(t3.plan_jobs(items, weights, pools, cfg.resolve_variant_weights()),
                    getattr(args, "sort", "balanced"))
    out_dir = cfg.OUT_DIR
    extra_fields = [f for f in rows[0].keys() if f != cfg.TEXT_COLUMN]

    print(f"[plan] 待合成 {len(jobs)} 条  输出 {out_dir}")
    print(f"[plan] nfe={args.nfe or '不改'}  cfg={args.cfg if args.cfg is not None else '不改'}  "
          f"sr={args.sr or '模型原生'}  graph={'on' if args.graph else 'off'}  "
          f"concurrency={args.concurrency}  vllm={cfg.LOAD_VLLM}  sort={getattr(args, 'sort', 'balanced')}")

    # 派发顺序的音色分布：这段直接回答"为什么一开头全是同一个声音"。
    plan_spk = {}
    for j in jobs:
        plan_spk[j["spk"]["id"]] = plan_spk.get(j["spk"]["id"], 0) + 1
    total = len(jobs) or 1
    print("[plan] 音色总量：" + "  ".join(
        f"{k}={v}({v / total * 100:.1f}%)" for k, v in sorted(plan_spk.items())))
    print("[plan] 前 8 条派发顺序：" + "  ".join(
        f"{j['row_id']}#{j['variant_idx']}:{j['spk']['id']}" for j in jobs[:8]))
    print("[plan] 前 200 条内音色分布：" + "  ".join(
        f"{k}={v}" for k, v in sorted(
            __import__("collections").Counter(j["spk"]["id"] for j in jobs[:200]).items())))

    if args.dry_run:
        print("[dry-run] 已规划，未加载模型")
        return 0

    os.makedirs(out_dir, exist_ok=True)
    t3.install_empty_cache_policy(args.empty_cache_every)
    model = t3.load_model()
    t3._patch_frontend_for_cache(model)
    t3.register_cached_speakers(model)

    inner = getattr(model, "model", model)
    if args.probe:
        describe_flow(inner)
        print("[probe] 只探测，不合成。确认可注入点后再加 --nfe/--cfg 正式跑")
        return 0

    applied = apply_flow_params(inner, nfe=args.nfe or None,
                                cfg_rate=args.cfg if args.cfg is not None else None)
    graph = install_cuda_graph(inner) if args.graph else None

    mf = t3.Manifest(os.path.join(out_dir, cfg.MANIFEST_NAME), extra_fields, out_dir)
    failed_path = os.path.join(out_dir, cfg.FAILED_NAME)
    if not os.path.exists(failed_path) or os.path.getsize(failed_path) == 0:
        with open(failed_path, "w", encoding="utf-8-sig", newline="") as f0:
            csv.DictWriter(f0, fieldnames=["wav_relpath", "row_id", "variant_idx",
                                           "instruct_tag", "text", "reason"]).writeheader()
    ff = open(failed_path, "a", encoding="utf-8", newline="")
    fw = csv.DictWriter(ff, fieldnames=["wav_relpath", "row_id", "variant_idx",
                                        "instruct_tag", "text", "reason"],
                        extrasaction="ignore")
    skip = mf.done_keys() if args.resume else set()

    stats = {"total": len(jobs), "ok": 0, "skip": 0, "fail": 0, "warn": 0,
             "start": time.time(), "group_counter": {}, "tag_counter": {}}
    print(f"[run] 开始，resume 跳过 {len(skip)} 条")
    run(model, jobs, out_dir, skip, stats, mf, fw, ff, args.sr, args.concurrency,
        report_every=args.report_every, live=args.live)

    mf.close()
    ff.close()

    stats["elapsed_sec"] = round(time.time() - stats.pop("start"), 1)
    stats["weights"] = weights
    stats["perf"] = {
        "nfe": args.nfe, "cfg": args.cfg, "target_sr": args.sr or model.sample_rate,
        "concurrency": args.concurrency, "vllm": cfg.LOAD_VLLM,
        "injected": {k: list(v) for k, v in applied.items()},
        **(graph.report() if graph else {}),
    }
    with open(os.path.join(out_dir, cfg.STATS_NAME), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    done_audio = sum(1 for _ in open(os.path.join(out_dir, cfg.MANIFEST_NAME),
                                     encoding="utf-8-sig")) - 1
    print(f"\n完成：ok={stats['ok']} warn={stats['warn']} fail={stats['fail']} "
          f"skip={stats['skip']} 用时 {stats['elapsed_sec']}s")
    if stats["elapsed_sec"] > 0:
        print(f"[perf] 吞吐 {done_audio / stats['elapsed_sec']:.2f} 条/s")
    if applied:
        print("[perf] 生效的注入：")
        for k, (old, new) in applied.items():
            print(f"  {k}: {old} -> {new}")
    return 0 if stats["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
