# -*- coding: utf-8 -*-
"""技能1 的文本层：为每个合法「房间+动作+参数」组合生成多语序变体。

为什么不直接照搬示例里的 ``f"{action}{room}的灯"`` 拼接？
因为「调亮度」和「切模式」这两类动作在中文里不是「动词+宾语」结构：
    * 调亮度  : 调亮 / 调暗 本身就是动词补语 -> 「把主卧的灯调亮」
    * 切模式  : 模式名要做「调成 X 模式」的宾语 -> 「把主卧的灯调成夜灯模式」
所以这里按动作分组维护句式模板，仍然满足「同一语义、多种语序/同义词」的要求。
"""

import random

import config
import slots


# ==========================================================================
# 句式模板
# ==========================================================================
TEMPLATES = {
    # 开灯
    0: [
        "打开{room}的灯",
        "{room}的灯打开",
        "把{room}的灯打开",
        "{room}灯打开",
        "帮我打开{room}的灯",
        "请打开{room}灯",
        "麻烦打开一下{room}的灯",
    ],
    # 关灯
    1: [
        "关闭{room}的灯",
        "{room}的灯关闭",
        "把{room}的灯关掉",
        "{room}灯关掉",
        "帮我关掉{room}的灯",
        "请关闭{room}灯",
        "麻烦关一下{room}的灯",
    ],
    # 调亮度（参数：调亮 / 调暗）
    2: [
        "把{room}的灯{param}",
        "{room}的灯{param}",
        "{param}{room}的灯",
        "{room}灯{param}一点",
        "帮我把{room}的灯{param}",
        "请把{room}的灯{param}",
        "麻烦{param}一下{room}的灯",
    ],
    # 切模式（参数：夜灯 / 日灯 / 暖光）
    3: [
        "把{room}的灯调成{param}模式",
        "{room}的灯切换到{param}模式",
        "把{room}设置成{param}模式",
        "{room}的灯调成{param}",
        "帮我把{room}的灯调成{param}模式",
        "请将{room}灯切换为{param}模式",
        "麻烦把{room}的灯调成{param}模式",
    ],
}

PREFIX = ["呃", "那个", "嗯"]
SUFFIX = ["吧", "哦", "啊"]


# ==========================================================================
# 变体生成
# ==========================================================================
def generate_variants(room_id, action_id, param_id, with_fillers=None):
    """返回该组合的全部文本变体（去重、固定顺序）。

    填充词用「组合 id + 模板下标」做种子，保证多次运行结果一致，
    避免数据集无法复现。
    """
    if with_fillers is None:
        with_fillers = config.VOICE_FILLERS

    slots.label_triplet(room_id, action_id, param_id)   # 先做合法性校验

    room_text = slots.ROOM_TEXT_BY_ID[room_id]
    param_text = slots.PARAM_TEXT_BY_ID[param_id]
    templates = TEMPLATES[action_id]

    variants = []
    for idx, template in enumerate(templates):
        base = template.format(room=room_text, param=param_text)
        variants.append(base)

        if not with_fillers or not config.VOICE_FILLERS:
            continue

        rng = random.Random((room_id + 1) * 100000 + action_id * 1000 + param_id * 10 + idx)
        if rng.random() >= config.FILLER_RATE:
            continue
        prefix = rng.choice(PREFIX) if rng.random() < 0.5 else ""
        suffix = rng.choice(SUFFIX) if rng.random() < 0.7 else ""
        filled = (prefix + base + suffix).strip()
        if filled not in variants:
            variants.append(filled)

    # 保底：每个组合至少有一条文本
    return variants or [templates[0].format(room=room_text, param=param_text)]


def iter_text_items(with_fillers=None):
    """遍历所有合法组合的文本变体。

    yield: {
        "text", "room_id", "action_id", "param_id",
        "room_text", "action_text", "param_text", "variant_idx"
    }
    """
    for room_id, action_id, param_id in slots.iter_legal_combos():
        for idx, text in enumerate(generate_variants(room_id, action_id, param_id, with_fillers)):
            yield {
                "text": text,
                "room_id": room_id,
                "action_id": action_id,
                "param_id": param_id,
                "room_text": slots.ROOM_TEXT_BY_ID[room_id],
                "action_text": slots.ACTION_TEXT_BY_ID[action_id],
                "param_text": slots.PARAM_TEXT_BY_ID[param_id],
                "variant_idx": idx,
            }


def count_texts():
    return sum(len(generate_variants(rid, aid, pid)) for rid, aid, pid in slots.iter_legal_combos())
