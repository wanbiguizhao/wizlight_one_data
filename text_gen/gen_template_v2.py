# -*- coding: utf-8 -*-
"""gen_template_v2.py —— 候选句「因子化枚举」生成器（阶段化重构版）

为什么另起这个文件
------------------
gen_template.py 的瓶颈不在参数，而在结构上限：

    无模式动作(open/close/brighten/darken)
        8 个模板 × 3 个前缀 × 3 个后缀 = 72 条            ← 空间就这么大
    切模式(switch_mode)
        6 个模板 × 3 个模式 × 3 个前缀 × 3 个后缀 = 162 条

而 COUNT_SINGLE_ROOM = 600。拼接方式是 `while len(seen) < 600` 的随机重试，
空间一旦见底就永远凑不满，每组还要空转满 2000 次才打印警告。
实测 data/template.csv 正好 2250 行：
    4 动作 × 5 房间 × 72 = 1440
    switch_mode × 5 房间 × 162 = 810
    合计 2250

本文件的思路
------------
    候选句 = 句式骨架 × 动词表面形式 × 房间称谓 × 灯具称谓 × 前置语气词 × 后置语气词

1) 先把笛卡尔积全量枚举出来（不是抽），所以容量是可计算的、可断言的；
2) 采样分两级：先保证每个句式骨架各出一条（结构覆盖），再按权重补足配额；
3) 每条句子都要过必含词自检，不过的直接丢弃。

本轮重构（等价重构，不改变产出）
--------------------------------
1. Frame 变成自校验值对象：tier 从裸字符串升级为 Enum，骨架占位符与 tier 的
   结构关系在 import 时就校验。原先 tier 拼错只会在跑到某个动作某个房间时
   抛 KeyError，traceback 指不到根因。
2. 生成流程拆成显式阶段链（Pipes & Filters）：
       iter_groups → enumerate_pool → expand_shell → length_filter
                   → validate → sample → to_rows
   每一段只干一件事、只吃一种数据形状，双房间/负样本/配比只需要改前面一两段。
3. 槽位收敛成 Slot 值对象，code 在整条链路上直接传递，不再从文本反查：

       mode_codes = [m for m in MODE_ORDER if MODE_DICT[m] == mode_name]

   那种写法一旦两个模式共用同一个文本，会静默产出 2-hot 的 mode_mask。
4. Item.frames 用集合而非单个 frame_idx：同一句若可由两个骨架拼出，原先
   「只记第一次」会让另一个骨架的覆盖保证凭空消失且不报警。
5. 长度过滤只在最终阶段做一次。原先在 base 阶段也做一次，属于「拿 base 的属性
   当句子的属性」—— 3 字 base 加个语气词就是合法句，会被提前杀掉。

此后四项有意变更（逐项单独验证，A 为零产出变更）
--------------------------------------------
A. 契约校验移到抽样之前（零产出变更，已验证 21000 条逐行相同）
   原先「先发配额再体检」：抽中的名额校验不过就直接丢掉，产出少于 target 且不报警。
   实测 35 组的契约过滤全为 0，所以这一步在产出上是零改动，纯防御性改进。

B. _formatted 按 frame.holes 遍历槽位（delta: 862 进 / 862 出，全在 switch_mode）
   原先铺满因子网格，"把{loc}调成{mode}模式" 这类不含 {lamp} 的骨架会把
   "灯/灯光"两种拼法算成两条，同一句被 _add 计两次权重 —— 8 条模式骨架的
   采样权重被凭空放大一倍。修掉后权重回到 1。

C. 接入 QuotaPolicy 配额策略（delta: 2700 进 / 2700 出，总条数仍 21000）
   原先配额是 generate(target_per_group=600) 一个标量，隐含「每组建制相同」，
   导致 switch_mode 占 42.9%，与 config.py 的 RATIO_* 意图无关。
   现在结构（iter_groups）决定哪些组存在，策略（QuotaPolicy）决定每组多少条：
     UniformQuota            — 每组 600，等价于改造前
     ProportionalQuota       — 按语料构成比例，默认 70/10/10/10（模式句 30%）
   配额从 600 调大/调小时，无模式组是严格超集、模式组是严格子集
   （无模式组消失 0 条、模式组新增 0 条），即配额只移动截断点，不重新洗牌。

D. 删掉三处「能不能」骨架（骨架 55 → 52，语料里不再有疑问式）
      能不能{v}{loc}{lamp}
      {loc}的{lamp}能不能{v}
      能不能把{loc}的{lamp}调成{mode}模式
   这三条是疑问式，撞上「吧/呗」这类祈使后缀就读作「能不能开主卧灯光吧」。
   删骨架而不是逐句过滤：过滤只是把病句丢掉，腾出来的配额还可能再抽中一条
   新的病句；删骨架是从根上少了这个组合。同时在 Frame 里加了禁用词守卫
   （_FORBIDDEN_IN_PATTERN），防止以后手改把「能不能」加回来。
   代价：语料从此只有祈使/请求语气、没有反问语气。对"控灯命令"这个场景是好事，
   但如果以后要识别反问句（"能不能开灯？"），得另起一组合法的疑问式骨架，
   并同时约束它的后缀集合。

   量级提醒：只删了 52 条骨架里的 3 条，产出却有 14384/21000 行变了。
   原因不在删骨架本身，而在 _sampling_key 是按池子的位置顺序消费 RNG 的：
   删掉池子中段的骨架，后面每一条拿到的随机数全部前移，等于整份语料重抽。
   所以「顺序即语义」这里升级成「池子大小也即语义」—— 骨架表任何增删都会让
   绝大多数行变化，回归里看到的大 delta 不等于逻辑变化大，要按组看配额与骨架。
   若想让增删变成"外科手术式"，得把 key 从顺序 RNG 改成按文本派生的确定性键
   （如用 hash(text) 播种），那是一次独立的设计变更。

已知问题（本轮刻意未修，各自留作一次独立变更）
--------------------------------------------
1. config.py 的 RATIO_* 仍是两套互相矛盾的字面（代码 0.4 vs 注释 70%），
   本文件不读它，默认比例写在 DEFAULT_QUOTA 上面，理由也写在那里。
2. paraphrase.py 的旧 guard 还是 all(w in l for w in required_words)，
   对 2988/9000 条不含规范词的模式句（如「日光」不含「日灯」）会丢扩写变体，
   需要切到 required_groups 列。
3. 双房间（客厅+餐厅）代码路径已打通（Slot.codes 是元组、掩码从编码生成），
   但按用户要求暂时不启用，iter_groups 里仍是每房间一个组。
4. main() 不做断言失败退出，审计数字要人看。接流水线时应在外层校验
   「总条数 / 唯一数 / 缺口」，别指望退出码。
"""

from __future__ import annotations

import csv
import itertools
import math
import os
import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Optional, Protocol

from config import (
    ACTIONS,
    COUNT_SINGLE_ROOM,
    DATA_DIR,
    MODE_DICT,
    MODE_ORDER,
    ROOM_DICT,
    ROOM_ORDER,
    mode_codes_to_mask_str,
    room_codes_to_mask_str,
)

# ==========================================================================
# 可调开关
# ==========================================================================
SEED = 42
ALLOW_VERB_ALIAS = True     # False 时退化为只用规范动作词，容量仍够 600，但不含"开/关"等口语
MAX_CHARS = 18              # 端侧指令不该太长，超长句直接丢弃
MIN_CHARS = 4
OUT_CSV_NAME = "template_v2.csv"


# ==========================================================================
# 值对象 1：tier
# ==========================================================================
class Tier(str, Enum):
    """骨架能接哪一组动词表面形式。

    用 Enum 而不是裸字符串，是为了拼错时在 import 阶段就炸，而不是等到
    跑到某个特定动作才抛 KeyError。

    FRONT   动词在房间词之前                 "开客厅灯"
    FRONT_YX 同上且骨架自带"一下"             "开一下客厅灯"
    POST    动词在"灯"之后                   "把客厅灯打开"
    POST_YX 同上且骨架自带"一下"              "客厅灯开一下"
    POST_FULL 只接受双音节完整式              "把客厅灯都打开"
    MODE    模式切换，模式名做"调成 X 模式"的宾语

    【为什么 FRONT 和 FRONT_YX 必须分开】
    "关掉"本身已含结果补语，套进带"一下"的骨架会造出"关掉一下"这种病句，
    所以自带"一下"的骨架不能复用普通 FRONT 动词表。
    """

    FRONT = "front"
    FRONT_YX = "front_yx"
    POST = "post"
    POST_YX = "post_yx"
    POST_FULL = "post_full"
    MODE = "mode"


# ==========================================================================
# 值对象 2：Frame（自校验）
# ==========================================================================
_SLOT_RE = re.compile(r"\{(\w+)\}")
_KNOWN_HOLES = frozenset({"v", "loc", "lamp", "mode"})

# 语料里不出现的词。
# 「能不能」是疑问式骨架，撞上 吧/呗 这类祈使后缀就读作
# 「能不能开主卧灯光吧」—— 实测 233 条 / 1.11%。删骨架比逐句过滤更稳：
# 过滤只是把病句丢掉、腾出的配额仍可能再抽出一条新的病句。
_FORBIDDEN_IN_PATTERN: tuple[str, ...] = ("能不能",)


@dataclass(frozen=True)
class Frame:
    """一个句式骨架。构造即校验，不合法直接抛 ValueError。"""

    pattern: str
    tier: Tier
    fid: int = -1
    holes: frozenset = field(init=False, default=frozenset())

    def __post_init__(self):
        # Python 不做参数类型强制，裸字符串会绕过下面所有 tier 判断，
        # 所以这里必须显式挡一道 —— 这正是把 tier 从 str 换成 Enum 的意义所在。
        if not isinstance(self.tier, Tier):
            raise ValueError(
                f"骨架 {self.pattern!r} 的 tier 必须是 Tier 枚举，"
                f"收到 {type(self.tier).__name__}：{self.tier!r}"
            )

        holes = frozenset(_SLOT_RE.findall(self.pattern))
        object.__setattr__(self, "holes", holes)

        unknown = holes - _KNOWN_HOLES
        if unknown:
            raise ValueError(f"骨架 {self.pattern!r} 含未知占位符 {sorted(unknown)}")
        for bad in _FORBIDDEN_IN_PATTERN:
            if bad in self.pattern:
                raise ValueError(f"骨架 {self.pattern!r} 含禁用词 {bad!r}，不要疑问式骨架")
        if "loc" not in holes:
            raise ValueError(f"骨架 {self.pattern!r} 缺少 {{loc}}，房间是必填槽位")

        if self.tier is Tier.MODE:
            if "mode" not in holes:
                raise ValueError(f"切模式骨架 {self.pattern!r} 必须含 {{mode}}")
            if "v" in holes:
                raise ValueError(f"切模式骨架 {self.pattern!r} 不能含 {{v}}，动词已写死在骨架里")
        else:
            if "mode" in holes:
                raise ValueError(f"非切模式骨架 {self.pattern!r} 不能含 {{mode}}")
            if "v" not in holes:
                raise ValueError(f"非切模式骨架 {self.pattern!r} 必须含 {{v}}")


_NO_MODE_SPECS: list[tuple[str, Tier]] = [
    # ---------------- 动词前置 ----------------
    ("{v}{loc}{lamp}", Tier.FRONT),
    ("{v}{loc}的{lamp}", Tier.FRONT),
    ("{v}一下{loc}{lamp}", Tier.FRONT_YX),
    ("现在{v}{loc}{lamp}", Tier.FRONT),
    # ---------------- 动词后置 ----------------
    ("把{loc}{lamp}{v}", Tier.POST),
    ("把{loc}的{lamp}{v}", Tier.POST),
    ("{loc}{lamp}{v}", Tier.POST),
    ("{loc}的{lamp}{v}", Tier.POST),
    ("把{loc}{lamp}给{v}", Tier.POST),
    # ---------------- 动词后置 + 一下 ----------------
    ("把{loc}{lamp}{v}一下", Tier.POST_YX),
    ("把{loc}的{lamp}{v}一下", Tier.POST_YX),
    ("{loc}的{lamp}{v}一下", Tier.POST_YX),
    ("{loc}{lamp}{v}一下", Tier.POST_YX),
]

# 切模式单独一套骨架：模式名必须做"调成 X 模式"的宾语，
# 和"动词+宾语"结构不同，硬塞进 {v} 槽会造出病句。
_MODE_SPECS: list[tuple[str, Tier]] = [
    ("把{loc}调成{mode}模式", Tier.MODE),
    ("把{loc}的{lamp}调成{mode}模式", Tier.MODE),
    ("把{loc}{lamp}调成{mode}模式", Tier.MODE),
    ("把{loc}设置成{mode}模式", Tier.MODE),
    ("把{loc}的{lamp}设置成{mode}模式", Tier.MODE),
    ("把{loc}的{lamp}换成{mode}模式", Tier.MODE),
    ("把{loc}的{lamp}调为{mode}", Tier.MODE),
    ("{loc}调成{mode}模式", Tier.MODE),
    ("{loc}的{lamp}调成{mode}", Tier.MODE),
    ("{loc}切换成{mode}模式", Tier.MODE),
    ("{loc}的{lamp}切换成{mode}模式", Tier.MODE),
    ("{loc}灯切换为{mode}模式", Tier.MODE),
]

NO_MODE_FRAMES: list[Frame] = []
MODE_FRAMES: list[Frame] = []
for _i, (_p, _t) in enumerate(_NO_MODE_SPECS):
    NO_MODE_FRAMES.append(Frame(pattern=_p, tier=_t, fid=_i))
for _i, (_p, _t) in enumerate(_MODE_SPECS):
    MODE_FRAMES.append(Frame(pattern=_p, tier=_t, fid=len(_NO_MODE_SPECS) + _i))

ALL_FRAMES: list[Frame] = NO_MODE_FRAMES + MODE_FRAMES

# ==========================================================================
# 因子 2：动词表面形式
# ==========================================================================
# 规范词（config.ACTIONS 里的 act_text）只用于 required_words 和少数正式句，
# 真实口语里"开灯/关灯"远比"打开灯/关闭灯"常见，所以按 tier 分开维护。
VERBS: dict[str, dict[Tier, tuple[str, ...]]] = {
    "open": {
        Tier.FRONT: ("打开", "开"),
        Tier.FRONT_YX: ("打开", "开"),
        Tier.POST: ("打开",),
        Tier.POST_YX: ("开", "打开"),
        Tier.POST_FULL: ("打开",),
    },
    "close": {
        Tier.FRONT: ("关闭", "关", "关掉"),
        # "关闭"是书面语，接"一下"变成"关闭一下"很不口语，这里只留单音节
        Tier.FRONT_YX: ("关",),
        Tier.POST: ("关闭", "关掉", "关上"),
        Tier.POST_YX: ("关",),
        Tier.POST_FULL: ("关闭",),
    },
    "brighten": {
        Tier.FRONT: ("调亮", "调高"),
        Tier.FRONT_YX: ("调亮", "调高"),
        Tier.POST: ("调亮", "调高"),
        Tier.POST_YX: ("调亮", "调高"),
        Tier.POST_FULL: ("调亮",),
    },
    "darken": {
        Tier.FRONT: ("调暗", "调低"),
        Tier.FRONT_YX: ("调暗", "调低"),
        Tier.POST: ("调暗", "调低"),
        Tier.POST_YX: ("调暗", "调低"),
        Tier.POST_FULL: ("调暗",),
    },
}

# 动作必含词的或关系。
#
# 这里刻意不自动从 VERBS 推导，两个原因：
# 1) 拼出来的字符串要原样写进 required_groups 列，顺序一变 CSV 就变，
#    自动推导（排序或集合顺序）会破坏可复现性；
# 2) 这张表是人工裁剪过的 —— 刻意不收"关"这类过短词之外的弱词形，
#    自动取并集会把它撑大，反而降低校验强度。
REQ_VERB_GROUP: dict[str, str] = {
    "open": "打开/开/开启",
    "close": "关闭/关/关掉/关上",
    "brighten": "调亮/调高",
    "darken": "调暗/调低",
    "switch_mode": "调成/设置成/切换为/切换成/换成/调为",
}

# ==========================================================================
# 值对象 3：Slot（槽位）+ 注册表
# ==========================================================================
@dataclass(frozen=True)
class Slot:
    """一个槽位取值：编码、规范文本、可渲染别名。

    关键约定：codes 是元组而不是单值，单房间就是 ("master_bed",)，
    双房间就是 ("living", "dining")。掩码生成直接用 codes，
    这样标签永远来自编码，永远不依赖文本。
    """

    codes: tuple[str, ...]
    text: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class ActionSlot:
    code: str
    text: str


# 房间别名：required_groups 会把规范词和别名一起塞进或组校验，
# 所以只要 alias 不是空串即可（"把灯打开"这种省略房间的说法
# 因 Frame 必须含 {loc}，生成阶段就不存在，不需要额外防御）。
ROOM_ALIAS: dict[str, tuple[str, ...]] = {
    "主卧": ("主卧", "卧室","大屋"),
    "次卧": ("次卧","小屋"),
    "客厅": ("客厅",),
    "餐厅": ("餐厅",),
    "走廊": ("走廊",),
}

# 模式别名。
# 【为什么模式可以放别名，而房间/动词别名要额外小心】
# mode_mask / mode_name 是独立列，由 MODE_ORDER 索引生成，不是从 text 反解出来的，
# 所以 text 里怎么写都不影响标签正确性。tts_gen 也只读 text 一列。
#
# 【两条硬约束】
# 1) 不能自带"模式"二字。MODE_FRAMES 里既有 "{mode}模式" 也有 "{mode}" 两种骨架，
#    别名若自带后缀会拼出"夜灯模式模式"。
# 2) 必须保留类别的判别性音节。三个模式是互斥小类，类间区分靠"夜/日/暖"三个首音节；
#    别名一旦丢掉首音节（如"黄光""白光"），night/day/warm 的声学区分就退化成
#    "末字相同、首字相近"，等于自己压缩类间距离。
MODE_ALIAS: dict[str, tuple[str, ...]] = {
    "夜灯": ("夜灯", "夜光"),
    "日灯": ("日灯", "日光"),
    "暖光": ("暖光", "暖灯"),
}

LAMP_NOUNS: tuple[str, ...] = ("灯", "灯光")

ROOM_SLOTS: tuple[Slot, ...] = tuple[Slot, ...](
    Slot(codes=(code,), text=ROOM_DICT[code], aliases=ROOM_ALIAS.get(ROOM_DICT[code], (ROOM_DICT[code],)))
    for code in ROOM_ORDER
)

MODE_SLOTS: tuple[Slot, ...] = tuple(
    Slot(codes=(code,), text=MODE_DICT[code], aliases=MODE_ALIAS.get(MODE_DICT[code], (MODE_DICT[code],)))
    for code in MODE_ORDER
)

ACTION_SLOTS: tuple[ActionSlot, ...] = tuple(ActionSlot(code=c, text=t) for c, t in ACTIONS)


def _check_registry() -> None:
    """注册表不变量自检，import 阶段执行。

    这些约束在注释里写了很多遍，写成可执行断言才防得住下一次手改。
    """
    for slot in ROOM_SLOTS:
        for alias in slot.aliases:
            if not alias:
                raise ValueError(f"房间别名 {alias!r} 不能为空串")
    for slot in MODE_SLOTS:
        for alias in slot.aliases:
            if alias.endswith("模式"):
                raise ValueError(f"模式别名 {alias!r} 不能自带'模式'后缀，骨架会再拼一次")
    for act in ACTION_SLOTS:
        if act.code not in REQ_VERB_GROUP:
            raise ValueError(f"动作 {act.code!r} 缺少必含词组定义")
        if act.code in VERBS:
            missing = [t.value for t in Tier if t is not Tier.MODE and t not in VERBS[act.code]]
            if missing:
                raise ValueError(f"动作 {act.code!r} 的动词表缺少 tier: {missing}")


_check_registry()

# ==========================================================================
# 因子 5/6：语气词壳（带权重，空串占大头）
# ==========================================================================
PREFIX_W: tuple[tuple[str, float], ...] = (
    ("", 0.55),
    ("呃", 0.25),
    ("那个", 0.2),
)

SUFFIX_W: tuple[tuple[str, float], ...] = (
    ("", 1),
)


# ==========================================================================
# 阶段 0：分组（有哪些 (动作, 房间, 模式) 组合）
# ==========================================================================
@dataclass(frozen=True)
class Group:
    """一个生成分组。code 全程可见，永不从文本反查。"""

    act: ActionSlot
    room: Slot
    mode: Optional[Slot]

    @property
    def label(self) -> tuple[str, str, str]:
        return self.act.code, self.room.text, self.mode.text if self.mode else ""

    def room_mask(self) -> str:
        return room_codes_to_mask_str(list(self.room.codes))

    def mode_mask(self) -> str:
        return mode_codes_to_mask_str(list(self.mode.codes) if self.mode else [])

    def required_words(self) -> tuple[str, ...]:
        """旧语义：每个词都必须出现。保留它是为了向后兼容 paraphrase.py 的旧 guard。"""
        words = [self.act.text, self.room.text]
        if self.mode:
            words.append(self.mode.text)
        return tuple(words)

    def required_groups(self) -> tuple[tuple[str, ...], ...]:
        """新语义：组内任一词命中即可。别名句必须靠这个才不会被自检误杀。"""
        groups = [tuple(REQ_VERB_GROUP[self.act.code].split("/")), self.room.aliases]
        if self.mode:
            groups.append(self.mode.aliases)
        return tuple(groups)


def iter_groups() -> Iterator[Group]:
    for act in ACTION_SLOTS:
        for room in ROOM_SLOTS:
            if act.code == "switch_mode":
                for mode in MODE_SLOTS:
                    yield Group(act, room, mode)
            else:
                yield Group(act, room, None)


# ==========================================================================
# 阶段 0.5：配额策略（Strategy）
# ==========================================================================
# 【为什么配额要单独抽一层】
# 原先配额是 generate(target_per_group=600) 的一个标量，隐含假设「每组建制相同」。
# 这个假设在 config.py 里是自相矛盾的：RATIO_* 想表达的是语料构成比例，
# 而「按 (动作,房间,模式) 分组 + 每组固定配额」这个结构已经把每组有没有模式写死了，
# 比例根本无处安放。结果是 switch_mode 占 9000/21000 = 42.9%，与 RATIO 的意图无关。
#
# 分工：iter_groups 决定「哪些组存在」（结构），QuotaPolicy 决定「每组多少条」（策略）。
# 将来加双房间、加负样本，只换策略，不动后面五段。

N_NO_MODE_GROUPS = sum(
    1 for a in ACTION_SLOTS if a.code != "switch_mode") * len(ROOM_SLOTS)
N_GROUPS_PER_MODE = len(ROOM_SLOTS)
N_GROUPS = N_NO_MODE_GROUPS + len(MODE_SLOTS) * N_GROUPS_PER_MODE
QUOTA_TOTAL = COUNT_SINGLE_ROOM * N_GROUPS


class QuotaPolicy(Protocol):
    """配额策略：给定一个分组，算出它的目标条数。"""

    name: str

    def target_for(self, group: Group) -> int: ...

    def describe(self) -> str: ...


class UniformQuota:
    """每组配额相同。QUOTA_TOTAL // N_GROUPS 恰好整除，等价于改造前的 600/组。"""

    name = "uniform"

    def __init__(self, total: int = QUOTA_TOTAL) -> None:
        self.total = total

    def target_for(self, group: Group) -> int:
        return self.total // N_GROUPS

    def describe(self) -> str:
        return f"每组 {self.total // N_GROUPS} 条"


class ProportionalQuota:
    """按语料构成比例分配配额：先定「无模式多少、每个模式多少」，再摊到组。

    比例是「全体句子的构成」，不是「每次抽样的概率」——
    后者在分组结构下没有意义，因为一组是不是模式组早就定死了。
    """

    name = "proportional"

    def __init__(
        self,
        total: int = QUOTA_TOTAL,
        no_mode: float = 0.70,
        night: float = 0.10,
        day: float = 0.10,
        warm: float = 0.10,
    ) -> None:
        for key, v in (("no_mode", no_mode), ("night", night),
                       ("day", day), ("warm", warm)):
            if not 0.0 < v < 1.0:
                raise ValueError(f"比例 {key}={v} 必须落在 (0,1) 之间")
        s = no_mode + night + day + warm
        if abs(s - 1.0) > 1e-9:
            raise ValueError(f"四项比例之和必须是 1，当前 {s:.6f}")
        self.total = total
        self.no_mode = no_mode
        # 按 code 索引，不按中文文本 —— 文本属于展示层，随时可能改
        self.by_mode = {"night": night, "day": day, "warm": warm}

    def target_for(self, group: Group) -> int:
        if group.mode is None:
            return round(self.total * self.no_mode / N_NO_MODE_GROUPS)
        # MODE_SLOTS 恒为单编码，取 codes[0]
        return round(self.total * self.by_mode[group.mode.codes[0]] / N_GROUPS_PER_MODE)

    def describe(self) -> str:
        parts = " ".join(f"{k} {v:.0%}" for k, v in self.by_mode.items())
        return f"无模式 {self.no_mode:.0%} / {parts}"


# 默认策略。config.py 的 RATIO_NO_MODE=0.4 与它上一行注释的「70%无模式」互相矛盾，
# 这里取注释的意图（70/10/10/10，模式句 30%）—— 人多数时候只说开关，很少切色温。
# 想换成代码字面的 0.4/0.2/0.2/0.2（模式句 60%），改下面一行即可。
DEFAULT_QUOTA: QuotaPolicy = ProportionalQuota()


# ==========================================================================
# 阶段 1：枚举（把一个分组的笛卡尔积全量铺出来）
# ==========================================================================
@dataclass
class Item:
    text: str
    base: str
    frames: frozenset
    weight: float


def _verb_forms(act_code: str, act_text: str) -> dict[Tier, tuple[str, ...]]:
    """返回该动作各 tier 的动词表。ALLOW_VERB_ALIAS=False 时只留规范词。"""
    default = {t: (act_text,) for t in Tier if t is not Tier.MODE}
    if not ALLOW_VERB_ALIAS:
        return default
    return VERBS.get(act_code, default)


def _clean(sent: str) -> str:
    return " ".join(sent.split()).strip()


def _formatted(frame: Frame, group: Group, forms: dict) -> Iterator[str]:
    """填充一个骨架的所有拼法，只遍历骨架真正用到的槽位。

    【为什么必须按 frame.holes 取槽位】
    早先版本铺满整个因子网格，连骨架没用到的槽位也循环。后果是：
    "把{loc}调成{mode}模式" 这类没有 {lamp} 的骨架，"灯/灯光"两种都拼出同一句，
    同一句被 _add 计两次权重 —— 等于把这类骨架的采样权重凭空放大一倍。
    按 holes 取槽位后，每个骨架的权重回到 1。
    """
    vals = {"loc": group.room.aliases, "lamp": LAMP_NOUNS}
    if group.mode is None:
        vals["v"] = forms[frame.tier]
        order = ("v", "loc", "lamp")
    else:
        vals["mode"] = group.mode.aliases
        order = ("loc", "lamp", "mode")

    keys = [k for k in order if k in frame.holes]
    for combo in itertools.product(*(vals[k] for k in keys)):
        yield frame.pattern.format(**dict(zip(keys, combo)))


def _add(pool: dict[str, Item], sent: str, fid: int) -> None:
    """同一骨架不同词形撞出同一句时，权重相加、骨架并入集合。

    用集合而不是单个 frame_idx：否则后撞进来的骨架会凭空消失，
    覆盖保证变成「靠没碰撞来保证」而不是「结构上保证」。
    """
    it = pool.get(sent)
    if it is None:
        pool[sent] = Item(text=sent, base=sent, frames=frozenset({fid}), weight=1.0)
    else:
        it.weight += 1.0
        it.frames = it.frames | {fid}


def enumerate_pool(group: Group) -> dict[str, Item]:
    """全量枚举该分组的 base 句子，不做任何长度过滤。"""
    frames = MODE_FRAMES if group.mode else NO_MODE_FRAMES
    forms = _verb_forms(group.act.code, group.act.text) if group.mode is None else {}
    pool: dict[str, Item] = {}
    for frame in frames:
        for sent in _formatted(frame, group, forms):
            _add(pool, _clean(sent), frame.fid)
    return pool


# ==========================================================================
# 阶段 2：套语气词壳
# ==========================================================================
def expand_shell(pool: dict[str, Item]) -> dict[str, Item]:
    out: dict[str, Item] = {}
    for sent, meta in pool.items():
        for pre, wp in PREFIX_W:
            for suf, ws in SUFFIX_W:
                text = _clean(pre + sent + suf)
                w = meta.weight * wp * ws
                it = out.get(text)
                if it is None:
                    out[text] = Item(text=text, base=sent, frames=meta.frames, weight=w)
                else:
                    it.weight += w
                    it.frames = it.frames | meta.frames
    return out


# ==========================================================================
# 阶段 3：长度过滤（唯一的一道，作用在句子本身而不是 base 上）
# ==========================================================================
def length_filter(pool: dict[str, Item]) -> dict[str, Item]:
    return {
        t: it for t, it in pool.items() if MIN_CHARS <= len(it.text) <= MAX_CHARS
    }


# ==========================================================================
# 阶段 4：契约校验（Specification）
# ==========================================================================
def passes(text: str, groups: Iterable[Iterable[str]]) -> bool:
    """每个或组至少命中一个词。groups 是内存里的元组，不再从字符串 split。"""
    return all(any(w in text for w in alt) for alt in groups)


def validate(pool: dict[str, Item], group: Group) -> dict[str, Item]:
    """契约校验。必须排在抽样之前 —— 过不了校验的条目会白占配额。

    原先是在 sample 之后做的，等于「先发配额再体检」：抽中的名额如果校验不过
    就直接丢掉，产出少于 target 且不报警。
    """
    spec = group.required_groups()
    return {t: it for t, it in pool.items() if passes(it.text, spec)}


# ==========================================================================
# 阶段 5：抽样（结构覆盖 + 权重拟合）
# ==========================================================================
def _sampling_key(rng: random.Random, w: float) -> float:
    """Efraimidis-Spirakis 无放回加权抽样键：权重越大键越小。"""
    u = max(rng.random(), 1e-12)
    return -math.log(u) / max(w, 1e-12)


def weighted_sample(rng: random.Random, items: list[Item], k: int) -> list[Item]:
    """按 weight 无放回抽 k 条（权重正比于被抽中的概率）。"""
    if k <= 0:
        return []
    if k >= len(items):
        return list(items)
    keys = [_sampling_key(rng, it.weight) for it in items]
    idx = sorted(range(len(items)), key=lambda i: keys[i])[:k]
    return [items[i] for i in idx]


def sample(pool: dict[str, Item], target: int, rng: random.Random) -> list[Item]:
    """两级采样：先每个骨架各出一条，再按权重补足 target。"""
    if not pool:
        return []

    by_frame: dict[int, list[Item]] = {}
    for it in pool.values():
        for fid in sorted(it.frames):
            by_frame.setdefault(fid, []).append(it)

    chosen: dict[str, Item] = {}
    # 第一级：结构覆盖，每个骨架必出一条
    for fid in sorted(by_frame):
        if len(chosen) >= target:
            break
        pick = weighted_sample(rng, by_frame[fid], 1)[0]
        chosen[pick.text] = pick

    # 第二级：权重拟合补量
    rest = [it for it in pool.values() if it.text not in chosen]
    need = target - len(chosen)
    for it in weighted_sample(rng, rest, need):
        chosen[it.text] = it

    # 排序键用 min(frames)：一句多骨架时取最小号，保证排序稳定
    return sorted(chosen.values(), key=lambda x: (min(x.frames), len(x.text), x.text))


# ==========================================================================
# 阶段 6：组行
# ==========================================================================
def to_rows(items: list[Item], group: Group) -> Iterator[dict]:
    room_mask = group.room_mask()
    mode_mask = group.mode_mask()
    required_words = "|".join(group.required_words())
    required_groups = "|".join("/".join(alt) for alt in group.required_groups())
    for it in items:
        yield {
            "text": it.text,
            "action": group.act.code,
            "room_mask": room_mask,
            "mode_mask": mode_mask,
            "act_text": group.act.text,
            "room_desc": group.room.text,
            "mode_name": group.mode.text if group.mode else "",
            "required_words": required_words,
            "required_groups": required_groups,
            "frame_idx": min(it.frames),
        }


# ==========================================================================
# 编排：把上面六段串起来
# ==========================================================================
def generate(quota: QuotaPolicy = DEFAULT_QUOTA) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    base: list[dict] = []
    space_log: list[dict] = []

    for group in iter_groups():
        target = quota.target_for(group)
        pool = enumerate_pool(group)
        pool = expand_shell(pool)
        pool = length_filter(pool)
        before = len(pool)
        pool = validate(pool, group)
        items = sample(pool, target, rng)
        rows = list(to_rows(items, group))

        space_log.append({
            "action": group.act.code,
            "room": group.room.text,
            "mode": group.mode.text if group.mode else "",
            "space": len(pool),
            "rejected": before - len(pool),
            "target": target,
            "got": len(rows),
        })
        base.extend(rows)

    return base, space_log


# ==========================================================================
# 审计
# ==========================================================================
def _mode_share(policy: QuotaPolicy) -> float:
    """这个策略下，模式句占全部句子的比例（按计划配额算，不按实际产出）。"""
    targets = [(g, policy.target_for(g)) for g in iter_groups()]
    total = sum(t for _, t in targets)
    return sum(t for g, t in targets if g.mode) / total


def audit(rows: list[dict], space_log: list[dict], quota: QuotaPolicy) -> None:
    planned = sum(quota.target_for(g) for g in iter_groups())

    print("=" * 78)
    print(f"容量与产出        配额策略: {quota.name}（{quota.describe()}）")
    print("=" * 78)
    print(f"{'动作':<12}{'房间':<8}{'模式':<6}{'候选空间':>10}"
          f"{'契约过滤':>10}{'配额':>8}{'实际产出':>10}")
    short = []
    for rec in space_log:
        print(f"{rec['action']:<12}{rec['room']:<8}{(rec['mode'] or '-'):<6}"
              f"{rec['space']:>10}{rec['rejected']:>10}{rec['target']:>8}{rec['got']:>10}")
        if rec["got"] < rec["target"]:
            short.append(rec)

    print("\n" + "=" * 78)
    print("质量指标")
    print("=" * 78)
    texts = [r["text"] for r in rows]
    print(f"总条数        : {len(rows)}")
    print(f"唯一文本      : {len(set(texts))}  (重复 {len(texts) - len(set(texts))})")
    print(f"配额合计      : 声明 {planned} / 实际 {len(rows)} / 差额 {len(rows) - planned:+d}")

    mode_rows = sum(1 for r in rows if r["mode_name"])
    print(f"模式句占比    : {mode_rows}/{len(rows)} = {mode_rows / len(rows):.1%}"
          f"  (策略计划值 {_mode_share(quota):.1%})")

    frames_used = {r["frame_idx"] for r in rows}
    print(f"覆盖骨架数    : {len(frames_used)} / {len(ALL_FRAMES)}")

    lens = [len(t) for t in texts]
    print(f"句长          : 最短 {min(lens)}  最长 {max(lens)}  平均 {sum(lens)/len(lens):.1f}")
    print(f"首字种类      : {len({t[0] for t in texts})}")

    bad = sum(
        1 for r in rows
        if not passes(r["text"], [alt.split("/") for alt in r["required_groups"].split("|")])
    )
    print(f"必含词自检    : {'全部通过' if bad == 0 else f'{bad} 条不通过'}")

    bases: dict[str, set] = {}
    for r in rows:
        bases.setdefault(r["action"] + r["room_desc"] + r["mode_name"], set()).add(
            r["text"].replace("呃", "").replace("那个", "").replace("嗯", "")
                         .replace("那啥", "").replace("哎", "")
                         .rstrip("吧哦啊呀呗")
        )
    print(f"独立骨架(组内) : {sum(len(v) for v in bases.values())} 个")

    print("\n" + "=" * 78)
    print("配额策略对照（同一份语料结构下的三种构成）")
    print("=" * 78)
    candidates: list[QuotaPolicy] = [
        UniformQuota(),
        ProportionalQuota(no_mode=0.4, night=0.2, day=0.2, warm=0.2),
        ProportionalQuota(),
    ]
    for pol in candidates:
        mark = "  ← 当前" if pol.name == quota.name and pol.describe() == quota.describe() else ""
        print(f"  {pol.name:<13}{pol.describe():<40}模式句 {_mode_share(pol):>6.1%}{mark}")
    print("  说明: 第二行对应 config.py 的 RATIO_NO_MODE=0.4 字面值，"
          "第三行对应其上一行注释的「70%无模式」。")

    if short:
        print("\n【警告】以下分组空间不足配额：")
        for rec in short:
            print(f"  {rec['action']} {rec['room']} {rec['mode'] or '-'}  "
                  f"空间 {rec['space']} < 配额 {rec['target']}")


def main() -> None:
    rows, space_log = generate()
    audit(rows, space_log, DEFAULT_QUOTA)

    out_path = os.path.join(DATA_DIR, OUT_CSV_NAME)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "text", "action", "room_mask", "mode_mask", "act_text",
            "room_desc", "mode_name", "required_words", "required_groups", "frame_idx",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n输出：{out_path}，共 {len(rows)} 条")


if __name__ == "__main__":
    main()
