# -*- coding: utf-8 -*-
"""槽位定义、操作-参数强绑定规则、标签编解码。

类别编号约定
------------
* 每个分类头的最后一类固定为「无效指令」（INVALID），用于负样本；
* 负样本的三个头都标为 INVALID；
* 推理时只要任一头判为 INVALID，或置信度低于阈值，就丢弃该结果。
"""

# ==========================================================================
# 槽位定义（新增房间/模式只改这里，下游全部自动跟随）
# ==========================================================================
ROOMS = [
    ("master_bed", "主卧"),
    ("living", "客厅"),
    ("dining", "餐厅"),
    ("corridor", "走廊"),
    ("second_bed", "次卧"),
]

ACTIONS = [
    ("open", "开灯"),
    ("close", "关灯"),
    ("brighten", "调亮度"),
    ("set_mode", "切模式"),
]

PARAMS = [
    ("none", "无参数"),
    ("brighter", "调亮"),
    ("dimmer", "调暗"),
    ("night", "夜灯"),
    ("day", "日灯"),
    ("warm", "暖光"),
]

# 合法绑定：动作 -> 允许的参数 id 列表（强绑定，数据生成与推理后处理共用）
VALID_BIND = {
    0: [0],           # 开灯   -> 无参数
    1: [0],           # 关灯   -> 无参数
    2: [1, 2],        # 调亮度 -> 调亮 / 调暗
    3: [3, 4, 5],     # 切模式 -> 夜灯 / 日灯 / 暖光
}

# ==========================================================================
# 派生映射（顺序即类别 id，不可打乱）
# ==========================================================================
ROOM_ID = {code: i for i, (code, _) in enumerate(ROOMS)}
ROOM_TEXT = {code: text for code, text in ROOMS}
ROOM_TEXT_BY_ID = [text for _, text in ROOMS]

ACTION_ID = {code: i for i, (code, _) in enumerate(ACTIONS)}
ACTION_TEXT = {code: text for code, text in ACTIONS}
ACTION_TEXT_BY_ID = [text for _, text in ACTIONS]

PARAM_ID = {code: i for i, (code, _) in enumerate(PARAMS)}
PARAM_TEXT = {code: text for code, text in PARAMS}
PARAM_TEXT_BY_ID = [text for _, text in PARAMS]

# 分类头类别数 = 合法类别 + 1 个 INVALID
INVALID_ROOM = len(ROOMS)
INVALID_ACTION = len(ACTIONS)
INVALID_PARAM = len(PARAMS)
NUM_CLASSES = (INVALID_ROOM + 1, INVALID_ACTION + 1, INVALID_PARAM + 1)

# Mel 特征 / 模型输入
NUM_MELS = 40


# ==========================================================================
# 合法组合
# ==========================================================================
def is_binding_valid(action_id, param_id):
    """动作与参数是否满足强绑定规则。"""
    try:
        action_id = int(action_id)
        param_id = int(param_id)
    except (TypeError, ValueError):
        return False
    return param_id in VALID_BIND.get(action_id, [])


def iter_legal_combos():
    """按固定顺序产出所有合法 (room_id, action_id, param_id)。"""
    for room_id in range(len(ROOMS)):
        for action_id in range(len(ACTIONS)):
            for param_id in VALID_BIND[action_id]:
                yield room_id, action_id, param_id


def num_legal_combos():
    return sum(len(v) for v in VALID_BIND.values()) * len(ROOMS)


def coerce_param(action_id, param_id):
    """推理后处理：动作与参数不匹配时退化为「无参数」（id=0）。"""
    return int(param_id) if is_binding_valid(action_id, param_id) else 0


def is_invalid_label(label):
    room_id, action_id, param_id = (int(v) for v in label)
    return (
        room_id == INVALID_ROOM
        or action_id == INVALID_ACTION
        or param_id == INVALID_PARAM
    )


def negative_label():
    """负样本（噪声/无关人声/静音）的三头标签。"""
    return (INVALID_ROOM, INVALID_ACTION, INVALID_PARAM)


def label_triplet(room_id, action_id, param_id):
    """生成一条合法正样本标签；非法组合直接抛错，防止脏数据进训练集。"""
    if not (0 <= room_id < len(ROOMS)):
        raise ValueError(f"room_id 越界: {room_id}")
    if action_id not in VALID_BIND:
        raise ValueError(f"action_id 非法: {action_id}")
    if not is_binding_valid(action_id, param_id):
        raise ValueError(
            f"非法绑定: action={ACTION_TEXT_BY_ID[action_id]} "
            f"param={param_id}"
        )
    return (int(room_id), int(action_id), int(param_id))


# ==========================================================================
# 标签解码（Python 侧与 C 侧语义保持一致）
# ==========================================================================
def _argmax(values):
    values = list(values)
    if not values:
        return -1, 0.0
    best = max(range(len(values)), key=lambda i: values[i])
    return best, float(values[best])


def _argmax_subset(values, allowed):
    """只在 allowed 子集里挑最大值；置信度仍然用原始 softmax 概率。

    例：动作=亮度调节 时参数只可能是「调亮/调暗/无参数/无效」，
    把「色温/模式」直接排除，等价于把结构先验写进解码器（零算力）。
    注意这里不对子集重新归一化：阈值是在原始概率刻度上调的，
    重归一化会让 param_conf 系统性变大，等于偷偷放松了阈值。
    """
    values = list(values)
    idx = [int(i) for i in allowed if 0 <= int(i) < len(values)]
    if not idx:
        return _argmax(values)
    best = max(idx, key=lambda i: float(values[i]))
    return best, float(values[best])


def decode_result(room_logits, action_logits, param_logits,
                  thresholds=None, apply_binding=True, structured=None):
    """把三个头的 logits 解码成业务结果。

    参数
    ----
    room_logits / action_logits / param_logits : 长度分别为
        NUM_CLASSES 中对应值的序列（已 softmax 或未 softmax 均可，
        这里只做 argmax；置信度需要传 softmax 后的概率）。
    thresholds : {"room":0.55,"action":0.55,"param":0.55}，None 表示不卡阈值。
    apply_binding : 是否对「动作-参数」做后处理纠正（结构化关闭时才需要）。
    structured : True 时动作确定后只在 VALID_BIND[action] ∪ {无效} 内挑参数
        （置信度仍用原始概率，阈值刻度不变）。默认取 config.DECODE["structured"]。

    返回 dict：
        valid / room_id / action_id / param_id / confidence /
        reason / binding_fixed
    """
    if structured is None:
        # 延迟导入：slots 要能独立被 C 侧工具/测试 import，不硬依赖 config
        try:
            import config
            structured = bool(config.DECODE.get("structured", True))
        except Exception:
            structured = True

    room_id, room_p = _argmax(room_logits)
    action_id, action_p = _argmax(action_logits)

    if structured and action_id in VALID_BIND:
        candidates = list(VALID_BIND[action_id]) + [INVALID_PARAM]
        param_id, param_p = _argmax_subset(param_logits, candidates)
    else:
        param_id, param_p = _argmax(param_logits)

    confidence = min(room_p, action_p, param_p)

    result = {
        "valid": False,
        "room_id": room_id,
        "action_id": action_id,
        "param_id": param_id,
        "confidence": confidence,
        "room_conf": room_p,
        "action_conf": action_p,
        "param_conf": param_p,
        "reason": "",
        "binding_fixed": False,
        "structured": bool(structured),
    }

    if (
        room_id == INVALID_ROOM
        or action_id == INVALID_ACTION
        or param_id == INVALID_PARAM
    ):
        result["reason"] = "invalid_class"
        return result

    if thresholds:
        if room_p < thresholds.get("room", 0.0):
            result["reason"] = "low_room_conf"
            return result
        if action_p < thresholds.get("action", 0.0):
            result["reason"] = "low_action_conf"
            return result
        if param_p < thresholds.get("param", 0.0):
            result["reason"] = "low_param_conf"
            return result

    if apply_binding and not is_binding_valid(action_id, param_id):
        result["param_id"] = 0            # 退化为「无参数」
        result["binding_fixed"] = True

    result["valid"] = True
    return result


def labels_for_json():
    """给 meta.json / C 头文件用的标签表。"""
    return {
        "rooms": ROOM_TEXT_BY_ID,
        "actions": ACTION_TEXT_BY_ID,
        "params": PARAM_TEXT_BY_ID,
        "num_classes": list(NUM_CLASSES),
        "invalid_ids": [INVALID_ROOM, INVALID_ACTION, INVALID_PARAM],
        "valid_bind": {str(k): list(v) for k, v in VALID_BIND.items()},
    }


def describe(room_id, action_id, param_id):
    """人类可读的三元组描述，日志/错误样例用。"""
    def name(table, idx, invalid_id):
        if idx == invalid_id:
            return "<无效>"
        return table[idx] if 0 <= idx < len(table) else f"<越界:{idx}>"

    return (
        f"{name(ROOM_TEXT_BY_ID, room_id, INVALID_ROOM)}/"
        f"{name(ACTION_TEXT_BY_ID, action_id, INVALID_ACTION)}/"
        f"{name(PARAM_TEXT_BY_ID, param_id, INVALID_PARAM)}"
    )
