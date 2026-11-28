# config.py
import random
from itertools import combinations

random.seed(42)

# ========== 动作 ==========
# open/close：电源开关；brighten/darken：亮度调节；switch_mode：切换灯光模式
ACTIONS = [
    ("open", "打开"),
    ("close", "关闭"),
    ("brighten", "调亮"),
    ("darken", "调暗"),
    ("switch_mode", "调成"),
]

# ========== 房间【顺序固定！】 ==========
ROOM_ORDER = ["master_bed", "living", "dining", "corridor", "second_bed"]
ROOM_DICT = {
    "master_bed": "主卧",
    "living": "客厅",
    "dining": "餐厅",
    "corridor": "走廊",
    "second_bed": "次卧",
}

# ========== 灯光模式【顺序固定！互斥，一条指令最多一个模式】 ==========
MODE_ORDER = ["night", "day", "warm"]
MODE_DICT = {
    "night": "夜灯",
    "day": "日灯",
    "warm": "暖光",
}

# ========== 样本配额 ==========
COUNT_SINGLE_ROOM = 600
COUNT_DOUBLE_ROOM = 300

# 模式比例：70%无模式，10%夜灯，10%日灯，10%暖光
RATIO_NO_MODE = 0.4
RATIO_NIGHT = 0.2
RATIO_DAY = 0.2
RATIO_WARM = 0.2

PREFIX = ["", "呃", "那个"]
SUFFIX = ["", "吧", "哦"]

# ========== 句式模板 ==========
# 【A类：open/close/brighten/darken 无模式句式，只有普通灯】
TEMPLATES_SINGLE_NO_MODE = [
    "{act}{loc}灯",
    "把{loc}的灯{act}",
    "{loc}灯{act}",
    "请{act}{loc}灯",
    "帮我{act}{loc}灯",
    "麻烦{act}{loc}灯",
    "{loc}的灯{act}一下",
    "{act}一下{loc}灯",
]

# 【B类：switch_mode 模式切换句式，只在有模式时启用，和开关完全隔离】
TEMPLATES_SINGLE_SET_MODE = [
    "把{loc}调成{mode_name}模式",
    "{loc}变成{mode_name}模式",
    "把{loc}设置成{mode_name}模式",
    "将{loc}切换为{mode_name}模式",
]

# 多房间无模式（开关、调亮调暗）
TEMPLATES_MULTI_NO_MODE = [
    "{act}{loc_text}的灯",
    "把{loc_text}的灯{act}",
    "同时{act}{loc_text}灯",
    "帮我{act}{loc_text}的灯",
    "麻烦把{loc_text}灯{act}",
    "{loc_text}灯一起{act}",
    "{loc_text}的灯都{act}",
]

# 多房间模式切换（仅switch_mode）
TEMPLATES_MULTI_SET_MODE = [
    "把{loc_text}调成{mode_name}模式",
    "{loc_text}变成{mode_name}模式",
    "把{loc_text}设置成{mode_name}模式",
    "帮我把{loc_text}调成{mode_name}模式",
]

# ========== Ollama 扩写配置 ==========
PARAPHRASE_PER_SENT = 4
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b"

# ========== TTS & 音频增强配置 ==========
TTS_MODEL_NAME = "Qwen/Qwen3-TTS-0.5B"
SAMPLE_RATE = 24000
SPEED_RANGE = [0.75, 1.25]
ADD_NOISE = True
ADD_REVERB = True
NOISE_AMOUNT_RANGE = [-32, -20]
REVERB_ROOM_SIZE_RANGE = [0.15, 0.45]
GAIN_RANGE = [-1.5, 1.5]

# ========== 文件路径 ==========
# 全部锚定到文件自身位置，不再依赖"从哪个目录启动脚本"。
# 文本阶段的产物统一写进 ../data/ —— 这是 text_gen 与 tts_gen 之间唯一的接口目录，
# 两个阶段互不 import 对方的模块。
import os as _os

BASE_DIR = _os.path.dirname(_os.path.abspath(__file__))        # .../text_gen
DATA_DIR = _os.path.join(_os.path.dirname(BASE_DIR), "data")   # .../data

TEMPLATE_CSV = _os.path.join(DATA_DIR, "template.csv")
PARAPHRASE_CSV = _os.path.join(DATA_DIR, "paraphrase.csv")
FINAL_CSV = _os.path.join(DATA_DIR, "light_dataset_final.csv")
WAV_DIR = _os.path.join(DATA_DIR, "wav_output")


# 工具函数
def gen_all_room_combos():
    # 全部单房间
    single = [([r], ROOM_DICT[r]) for r in ROOM_ORDER]
    # 仅保留：客厅+餐厅 这一组双房间
    double = [
        (["living", "dining"], "客厅、餐厅")
    ]
    triple = []
    four = []
    five = []
    return single, double, triple, four, five


def room_codes_to_mask_str(room_codes):
    mask = [0.0] * len(ROOM_ORDER)
    for code in room_codes:
        idx = ROOM_ORDER.index(code)
        mask[idx] = 1.0
    return ";".join(map(str, mask))


def mode_codes_to_mask_str(mode_codes):
    mask = [0.0] * len(MODE_ORDER)
    for code in mode_codes:
        idx = MODE_ORDER.index(code)
        mask[idx] = 1.0
    return ";".join(map(str, mask))


def pick_mode_set():
    r = random.random()
    if r < RATIO_NO_MODE:
        # 不指定模式：普通灯
        return [], ""
    elif r < RATIO_NO_MODE + RATIO_NIGHT:
        return ["night"], MODE_DICT["night"]
    elif r < RATIO_NO_MODE + RATIO_NIGHT + RATIO_DAY:
        return ["day"], MODE_DICT["day"]
    else:
        return ["warm"], MODE_DICT["warm"]


def gen_single_sentence(act_code, act_text, loc_text, mode_name):
    pre = random.choice(PREFIX)
    suf = random.choice(SUFFIX)

    if mode_name == "":
        # 无模式：open/close/brighten/darken 都可以
        template = random.choice(TEMPLATES_SINGLE_NO_MODE)
        sent = template.format(act=act_text, loc=loc_text)
    else:
        # 有模式：只允许 switch_mode
        if act_code == "switch_mode":
            template = random.choice(TEMPLATES_SINGLE_SET_MODE)
            sent = template.format(loc=loc_text, mode_name=mode_name)
        else:
            # open / close / brighten / darken 禁止搭配模式
            raise ValueError(f"动作 {act_code} 不能搭配灯光模式")

    full = (pre + sent + suf).strip()
    full = " ".join(full.split())
    return full


def gen_multi_sentence(act_code, act_text, loc_text, mode_name):
    pre = random.choice(PREFIX)
    suf = random.choice(SUFFIX)

    if mode_name == "":
        template = random.choice(TEMPLATES_MULTI_NO_MODE)
        sent = template.format(act=act_text, loc_text=loc_text)
    else:
        if act_code == "switch_mode":
            template = random.choice(TEMPLATES_MULTI_SET_MODE)
            sent = template.format(loc_text=loc_text, mode_name=mode_name)
        else:
            raise ValueError(f"动作 {act_code} 不能搭配灯光模式")

    full = (pre + sent + suf).strip()
    full = " ".join(full.split())
    return full
