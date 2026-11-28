# tts_config.py
"""CosyVoice3 语音数据生成配置。

需要你手填的只有两处：
1) MODEL_DIR   —— Fun-CosyVoice3-0.5B 的本地目录（或 ModelScope 上的 repo id）
2) SPK_POOL    —— 参考音色 wav 列表，至少 1 个；instruct2 必须是 zero-shot，没有
                  参考音频就没法出声。每个 wav 建议 3~10 秒、单人、干净、无背景音乐，
                  时长上限 30 秒（源码里 _extract_speech_token 有 assert <= 30s）。
"""

# ========== 0. 路径基准 ==========
# 全部锚定到文件自身位置：从哪个目录启动脚本都一样，不再有"必须在项目根目录跑"的隐含前提。
# 本阶段只从 ../data/ 读上游文本，不 import text_gen 里的任何模块。
import os as _os

BASE_DIR = _os.path.dirname(_os.path.abspath(__file__))            # .../tts_gen
PROJECT_ROOT = _os.path.dirname(BASE_DIR)                          # .../wizlight_one_data
DATA_DIR = _os.path.join(PROJECT_ROOT, "data")                     # 上游产物目录


def resolve_path(path):
    """相对路径按 tts_gen/ → 项目根 的优先级解析，绝对路径原样返回（结果做 normpath）。"""
    if _os.path.isabs(path):
        return _os.path.normpath(path)
    for root in (BASE_DIR, PROJECT_ROOT):
        cand = _os.path.join(root, path)
        if _os.path.exists(cand):
            return _os.path.normpath(cand)
    return _os.path.normpath(_os.path.join(BASE_DIR, path))


# ========== 1. 模型 ==========
# 可以是本地目录，也可以直接写 ModelScope id："FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
# 用 id 时会自动 snapshot_download。相对路径在 resolve_model_dir() 里解析。
MODEL_DIR = "pretrained_models/Fun-CosyVoice3-0.5B"

# 官方仓库根目录（克隆下来的 CosyVresolve_variant_weightsoice 仓库，用于 import cosyvoice 与 Matcha-TTS）。
# 也可以用环境变量 COSYVOICE_ROOT 指定；留空表示当前已在仓库根目录或已 pip 安装。
COSYVOICE_ROOT = ""

FP16 = False        # 有 CUDA 时设 True 可省显存，速度略快
LOAD_VLLM = False   # 有多卡+已装 vllm 0.11 时可开，批量短句收益很大
LOAD_TRT = False    # 需要预先导出 TensorRT engine，通常不用开

# 选音色的规则。两个策略二选一：
#   "coverage"（默认，推荐）：同一条文本内优先挑还没用过的音色，配了几个音色就尽量都覆盖到。
#            好处是每条文本同时有男有女，泛化最稳；代价是 weight 只能微调——
#            实测 2 个音色 weight=0.3/0.7 时，最终比例是 39.6% / 60.4%（每条文本 3~5 条，
#            两边都得占至少 1 条，比例被拉向 50:50）。
#   "weight"：完全按 weight 配比，能让 0.3/0.7 就是 30%/70%，但同一条文本可能全是男声。
SPK_STRATEGY = "coverage"

# ========== 2. 参考音色池（男女声就在这里设）==========
# CosyVoice3 **没有**性别/音色参数：性别、音高、音质全部由这段参考音频决定，
# 想让数据里有男声和女声，就放两段参考音频进来（各 3~10s、单人、干净、单声道）。
#   id      ：写进 manifest 的 spk_id，只做标识，别用中文
#   gender  ：male / female，写进 manifest 的 spk_gender 列，方便后续按性别分层统计
#   weight  ：选该音色的权重（默认 1.0）。例如男 0.3 / 女 0.7 就是七成女声。留空=等权
#   prompt_wav：相对 tts_gen/ 的路径（推荐）或绝对路径；manifest 里只记你写的原值
# 选音色的规则：同一条文本内**优先挑还没用过的音色**，所以配了几个音色，
# 每条文本就会尽量把几个都覆盖到（4 条扩增 + 2 个性别 ≈ 2:2），不够时才回退加权循环。
SPK_POOL = [
    {"id": "spk_a", "gender": "", "weight": 1.0, "prompt_wav": "refs/spk_a.wav"},
    # 下面两行是男女声的写法示例：把注释去掉、把 wav 放进 refs/ 就能用
    # {"id": "spk_female", "gender": "female", "weight": 0.5, "prompt_wav": "refs/spk_female.wav"},
    # {"id": "spk_male",   "gender": "male",   "weight": 0.5, "prompt_wav": "refs/spk_male.wav"},
]

# ========== 3. 输入 / 输出 ==========
# 输入默认读文本阶段的产物，路径写死在 data/ 下面，**不做跨阶段 import**。
INPUT_CSV = _os.path.join(DATA_DIR, "template.csv")
TEXT_COLUMN = "text"
OUT_DIR = _os.path.join(BASE_DIR, "wav_cosyvoice3")
MANIFEST_NAME = "manifest.csv"
FAILED_NAME = "failed.csv"
STATS_NAME = "stats.json"


def resolve_model_dir():
    """返回可直接交给 AutoModel 的 model_dir：本地目录走绝对路径，repo id 原样返回。"""
    if _os.path.isdir(MODEL_DIR):
        return _os.path.abspath(MODEL_DIR)
    for root in (BASE_DIR, PROJECT_ROOT):
        cand = _os.path.join(root, MODEL_DIR)
        if _os.path.isdir(cand):
            return cand
    return MODEL_DIR  # 既不是本地目录，就当 ModelScope id 交给 snapshot_download

# 单目录文件太多会让 Windows 资源管理器卡死，按行号分桶
FILES_PER_SUBDIR = 1000

# ========== 4. 扩增策略 ==========
# 每条文本扩成几条：在 [MIN, MAX] 里按 WEIGHTS 抽
VARIANT_MIN = 3
VARIANT_MAX = 5
VARIANT_WEIGHTS = {3: 0.30, 4: 0.40, 5: 0.30}


def resolve_variant_weights():
    """把 VARIANT_MIN/MAX 落到真正用于抽样的权重上。

    为什么要这个函数：`plan_jobs` 只读 VARIANT_WEIGHTS，不读 MIN/MAX。
    两处各写一套就必然对不上——例如把 MIN/MAX 改成 3/3、却忘了删 WEIGHTS 里的 4 和 5，
    结果照样会混出 4 条、5 条，而且没有任何报错。这里让 MIN/MAX 成为唯一权威：
    区间外的键直接剔除并打印提示，区间内没有任何权重时按区间等权兜底。
    """
    lo, hi = VARIANT_MIN, VARIANT_MAX
    kept = {k: v for k, v in VARIANT_WEIGHTS.items() if lo <= k <= hi and v > 0}
    dropped = sorted(k for k in VARIANT_WEIGHTS if not (lo <= k <= hi))
    if dropped:
        print(f"[plan] VARIANT_MIN/MAX = {lo}~{hi}，忽略 VARIANT_WEIGHTS 里的 {dropped}")
    if not kept:
        kept = {k: 1.0 for k in range(lo, hi + 1)}
        print(f"[plan] 区间 {lo}~{hi} 内没有配置权重，改用等权：{list(kept)}")
    total = sum(kept.values())
    return {k: v / total for k, v in kept.items()}

# 指令族权重（占比之和会被归一化）。0 表示关闭该族。
# 建议：智能家居命令词/唤醒词陶数据用 neutral+emotion+volume+speed，
# 方言和风格会明显拉低可懂度，只有做鲁棒性测试才打开。
GROUP_WEIGHTS = {
    "neutral": 0.25,   # 无风格指令，最接近自然中性朗读
    "emotion": 0.30,   # 开心 / 伤心 / 生气
    "volume": 0.20,    # 尽可能大声 / 非常轻声
    "speed": 0.25,     # 尽可能慢 / 尽可能快
    "style": 0.0,     # 小猪佩奇风格 / 机器人播音
    "dialect": 0.00,   # 17 种方言，默认关闭
    "extra": 0.00,     # 你自己的补充指令文件，默认关闭
}

# ========== 5. 音频参数 ==========
SPEED = 1.0          # 模型内置语速参数，[0.5, 2.0]
TEXT_FRONTEND = False  # 默认关闭文本规整，保证 wav 与 csv 里的文本严格一致

# 质检门限：超出范围只告警不丢弃（改 DROP_OUT_OF_RANGE 可改为丢弃）
MIN_DURATION = 0.35
MAX_DURATION = 20.0
MIN_RMS = 1e-4       # 近似静音判定
DROP_OUT_OF_RANGE = False

# ========== 6. 运行控制 ==========
SEED = 20261104      # 同一条文本的扩增结果由此固定，可复现、可续跑
MAX_RETRY = 2        # 单条合成失败重试次数

# 跑完自动关机（离线批处理机用，平时保持 False）
# 只有 main() 正常返回才触发；中途报错 / Ctrl+C 都不会关机，方便查日志。
# 延迟秒数留出撤销时间：Windows 上打断它执行 `shutdown /a`，POSIX 上 `shutdown -c`。
# 命令行等价写法：--shutdown-after --shutdown-delay 120
SHUTDOWN_AFTER = False
SHUTDOWN_DELAY_SEC = 60


def validate():
    """启动前做一次显式自检，把配置错误在小样本阶段就暴露出来。"""
    problems = []
    if not SPK_POOL:
        problems.append("SPK_POOL 为空：instruct2 必须有参考音色 wav")
    ids = [s.get("id") for s in SPK_POOL]
    if len(ids) != len(set(ids)):
        problems.append(f"SPK_POOL 里 id 重复：{ids}")
    for s in SPK_POOL:
        if not s.get("id") or not s.get("prompt_wav"):
            problems.append(f"SPK_POOL 条目不完整：{s}")
    if VARIANT_MIN < 1 or VARIANT_MAX < VARIANT_MIN:
        problems.append(f"VARIANT_MIN/MAX 非法：{VARIANT_MIN}/{VARIANT_MAX}")
    if sum(GROUP_WEIGHTS.values()) <= 0:
        problems.append("GROUP_WEIGHTS 全为 0")
    if not (0.5 <= SPEED <= 2.0):
        problems.append(f"SPEED 越界：{SPEED}")
    if problems:
        raise SystemExit("配置自检失败：\n  - " + "\n  - ".join(problems))
