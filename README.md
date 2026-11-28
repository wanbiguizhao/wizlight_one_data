# wizlight_one_data —— 灯光指令语音数据

两段流水线，**互不依赖**：文本阶段只产文本，TTS 阶段只产音频，中间靠 `data/` 目录交接。

```
wizlight_one_data/
├── data/                     # 两个阶段之间唯一的接口（谁都不 import 对方模块）
│   └── template.csv          # 文本阶段产物：2585 条唯一指令文本
├── text_gen/                 # 阶段一：文本
│   ├── config.py             # 动作/房间/模式字典、句式模板、配额、路径
│   ├── gen_template.py       # 模板生成 → data/template.csv
│   └── paraphrase.py         # 可选：接本地 Ollama 做同义改写 → data/paraphrase.csv
└── tts_gen/                  # 阶段二：语音
    ├── tts_config.py         # 模型、参考音色、扩增策略、路径
    ├── instruct_pool.py      # 语气指令池 + 分层抽样
    ├── tts_cosyvoice3.py     # 主流程 → tts_gen/wav_cosyvoice3/
    ├── README.md             # TTS 阶段详细说明（装环境、跑法、坑）
    ├── refs/                 # 参考音色 wav 放这里（instruct2 必需）
    └── wav_cosyvoice3/       # 产物：wav + manifest.csv + failed.csv + stats.json
```

## 跑法

```bash
# 阶段一：生成文本（产物落到 data/template.csv）
python text_gen/gen_template.py

# 阶段二：文本扩增成多语气音频（读 data/template.csv）
python tts_gen/tts_cosyvoice3.py --dry-run --limit 50   # 先看计划
python tts_gen/tts_cosyvoice3.py --limit 5              # 试水
python tts_gen/tts_cosyvoice3.py                        # 全量 10370 条
python tts_gen/tts_cosyvoice3.py --vllm --concurrency 4 # 单卡最大化 GPU：合批解码 + 多线程投递
```

两个脚本的路径都锚定到自己文件所在目录，**从哪个目录启动都一样**，不需要先 `cd` 到项目根。

## 隔离约定（改代码时请守住）

- `tts_gen` 不 `import text_gen` 里的任何东西。它跟文本阶段的唯一联系是读 `data/template.csv` 这个文件，接口就是"一个带 `text` 列的 csv"。
- `text_gen` 不碰音频目录。`config.py` 里的 `WAV_DIR` 只是历史遗留占位，TTS 阶段不用它。
- 想换文本来源（比如改用 `paraphrase.csv`，或接别的生成器）：只改 `tts_gen/tts_config.py` 的 `INPUT_CSV`，或用 `--csv 路径`，不用动任何 TTS 代码。

## 当前数据规模

- 唯一文本 2585 条（单房间 5 个 × 5 个动作 × 600 配额，双房间"客厅、餐厅" × 5 个动作 × 300 配额，去重后 2585）
- 一条文本 → 3~5 条音频 → 全量 **10370 条 wav**（平均 4.01 条/文本）

TTS 阶段的环境准备、参数表、已知限制，看 `tts_gen/README.md`。

## 端到端多分类流水线（pipeline/）

`pipeline/` 是另一条独立的参考实现，按「TTS 造数据 → 特征/增强 → 多任务训练 →
PC 验证 → int8 量化 + ESP32 部署」组织，和上面的 `text_gen` / `tts_gen` 不互相 import。
模型训练完成后用 `pipeline/s6_infer.py` 做格式化推理，直接输出中文指令、槽位、
置信度和 JSON/JSONL/CSV；训练前可先用 `pipeline/audit_duration.py` 体检空文件、
会被截断的 wav 时长（用法见 `pipeline/README.md`）。
它自带一个不依赖 torch/ncnn 的冒烟验证：

```bash
python pipeline/verify_all.py
```

各技能的用法、资源预算、与端侧 C 的对齐要求，看 `pipeline/README.md`。
