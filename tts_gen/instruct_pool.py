# instruct_pool.py
"""语气 / 语调指令池与分层随机抽样。

为什么不是"随便写一句中文当指令"：
CosyVoice3 的 instruct 能力是在一个固定的指令集合上训练出来的，集合就在源码
cosyvoice/utils/common.py 的 instruct_list 里（方言 17 条、音量 2 条、语速 2 条、
情绪 3 条、风格 2 条）。指令文本必须带 "You are a helpful assistant. " 前缀并以
"<|endofprompt|>" 结尾。超出这个集合的自由文本（例如"用慵懒沙哑的语调"）模型没有
见过，大概率被忽略，甚至让韵律崩掉。所以这里的策略是：只在官方指令族内随机，
通过"抽族 + 抽条目"两级随机拿到多样性，而不是靠自由文本。

另外注意：instruct2 模式下 instruct_text 会被当成 LLM 的 prompt_text 送进模型，
它不参与 text_normalize，所以这里必须保留原始字面，不要清洗。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

SYSTEM_PREFIX = "You are a helpful assistant. "
EOS = "<|endofprompt|>"


@dataclass(frozen=True)
class Instruct:
    tag: str        # 英文短标签，用于文件名与统计
    group: str      # 指令族
    text: str       # 送进模型的完整指令字面

    @property
    def body(self) -> str:
        """去掉系统前缀和结束符后的用户可读指令。"""
        return self.text.replace(SYSTEM_PREFIX, "").replace(EOS, "")


def _mk(tag: str, group: str, body: str) -> Instruct:
    return Instruct(tag=tag, group=group, text=SYSTEM_PREFIX + body + EOS)


# ========== 官方指令族 ==========
NEUTRAL = [_mk("neutral", "neutral", "")]

EMOTION = [
    _mk("emo_happy", "emotion", "请非常开心地说一句话。"),
    _mk("emo_sad", "emotion", "请非常伤心地说一句话。"),
    _mk("emo_angry", "emotion", "请非常生气地说一句话。"),
]

VOLUME = [
    _mk("vol_loud", "volume", "Please say a sentence as loudly as possible."),
    _mk("vol_soft", "volume", "Please say a sentence in a very soft voice."),
]

SPEED = [
    _mk("spd_fast", "speed", "请用尽可能快地语速说一句话。"),
    _mk("spd_slow", "speed", "请用尽可能慢地语速说一句话。"),
]

STYLE = [
    _mk("style_peppa", "style", "我想体验一下小猪佩奇风格，可以吗？"),
    _mk("style_robot", "style", "你可以尝试用机器人的方式解答吗？"),
]

_DIALECTS = [
    ("yue", "广东"), ("dongbei", "东北"), ("gansu", "甘肃"), ("guizhou", "贵州"),
    ("henan", "河南"), ("hubei", "湖北"), ("hunan", "湖南"), ("jiangxi", "江西"),
    ("minnan", "闽南"), ("ningxia", "宁夏"), ("shanxi", "山西"), ("shaanxi", "陕西"),
    ("shandong", "山东"), ("shanghai", "上海"), ("sichuan", "四川"), ("tianjin", "天津"),
    ("yunnan", "云南"),
]
DIALECT = [_mk(f"dia_{k}", "dialect", f"请用{v}话表达。") for k, v in _DIALECTS]


def build_pools(extra_instructs: Optional[List[str]] = None) -> Dict[str, List[Instruct]]:
    """返回 {族名: [指令...]}。extra_instructs 是自定义补充（不带前缀，函数内补）。"""
    pools = {
        "neutral": NEUTRAL,
        "emotion": EMOTION,
        "volume": VOLUME,
        "speed": SPEED,
        "style": STYLE,
        "dialect": DIALECT,
    }
    if extra_instructs:
        extras = [_mk(f"x{idx:02d}", "extra", s.strip()) for idx, s in enumerate(extra_instructs) if s.strip()]
        if extras:
            pools["extra"] = extras
    return pools


def _weighted_groups(rng, n: int, weights: Dict[str, float]) -> List[str]:
    """先按权重轮流覆盖不同族（去重），族取完后再允许重复。

    这样 5 条扩增出来通常是 4~5 个不同维度，而不是 5 条全是情绪，
    比纯独立抽样更稳地覆盖到语速/音量这些真正影响泛化的维度。
    """
    names = list(weights)
    chosen: List[str] = []
    unused = list(names)
    while len(chosen) < n:
        if not unused:
            unused = list[str](names)
        w = [weights[g] for g in unused]
        g = rng.choices(unused, weights=w, k=1)[0]
        unused.remove(g)
        chosen.append(g)
    return chosen


def sample_variants(rng, n: int, weights: Dict[str, float],
                    pools: Dict[str, List[Instruct]]) -> List[Instruct]:
    """为一条文本抽 n 条互不相同的指令。rng 决定可复现性，由调用方按文本种子构造。"""
    active = {g: float(w) for g, w in weights.items() if w > 0 and pools.get(g)}
    if not active:
        raise ValueError("GROUP_WEIGHTS 里没有任何可用的指令族")

    budget = sum(len(pools[g]) for g in active)
    if n > budget:
        n = budget  # 指令池不够就别硬凑，避免出现重复指令

    want = _weighted_groups(rng, n, active)
    picked: List[Instruct] = []
    for g in want:
        cand = [i for i in pools[g] if i not in picked]
        if not cand:
            pool_all = [i for g2 in active for i in pools[g2] if i not in picked]
            if not pool_all:
                break
            picked.append(rng.choice(pool_all))
            continue
        picked.append(rng.choice(cand))
    return picked


def normalize_weights(weights: Dict[str, float], pools: Dict[str, List[Instruct]]) -> Dict[str, float]:
    """只保留有指令可用、权重>0 的族，并归一化到和为 1。"""
    kept = {g: w for g, w in weights.items() if w > 0 and pools.get(g)}
    total = sum(kept.values())
    if total <= 0:
        raise ValueError("没有可用指令族")
    return {g: w / total for g, w in kept.items()}


def describe(pools: Dict[str, List[Instruct]]) -> str:
    lines = []
    for g, items in pools.items():
        lines.append(f"  [{g}] {len(items)} 条")
        for i in items:
            lines.append(f"    - {i.tag:<14} {i.body or '(无风格指令)'}")
    return "\n".join(lines)


if __name__ == "__main__":
    import pprint
    pools = build_pools()
    print(describe(pools))
    print("\n抽样演示（seed=1，n=4）：")
    import random
    rng = random.Random(1)
    w = normalize_weights({"neutral": .15, "emotion": .3, "volume": .2, "speed": .25, "style": .1}, pools)
    for _ in range(3):
        pprint.pprint([i.tag for i in sample_variants(rng, 4, w, pools)])
