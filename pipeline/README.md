# 端到端语音多分类流水线（pipeline）

把「TTS 造数据 → 特征/增强 → 多任务训练 → PC 验证 → int8 量化 + ESP32 部署」
串成一条可独立调试的流水线。与仓库里已有的 `text_gen/`、`tts_gen/` **互不 import**，
只通过 `wav + csv` 交接；已有的 `data/template.csv` 不会被改动。

## 目录

```
pipeline/
├── config.py              # 唯一配置源：槽位以外的所有参数、路径、预算
├── slots.py               # 房间/动作/参数、强绑定、标签编解码
├── textgen.py             # 技能1 文本层：按动作分组的语序模板
├── audio_io.py            # WAV 读写、重采样、离线伪语音、增强算子
├── features.py            # 40 维 Fbank + CMVN，导出 C 查找表
├── models.py              # DS-CNN 三头模型 + 无 torch 的参数量估算/替代模型
├── quant.py               # 资源估算、校准集、ESP32 头文件生成
├── s1_gen_tts.py          # 技能1：批量 TTS → 16k wav + labels.csv
├── s1b_import_ttsgen.py   # 技能1-导入：tts_gen 已有 CosyVoice3 产物 → 16k wav + labels.csv（不重新推理）
├── audit_duration.py      # 数据体检：统计空文件 / 会被截断 / 过短的 wav 时长
├── s2_build_dataset.py    # 技能2：Fbank/增强/负样本/划分/校准集 → npy
├── s3_train.py            # 技能3：多任务训练、早停、TorchScript 导出
├── s4_verify_pc.py        # 技能4：ncnn/torch/surrogate 推理验证
├── s5_quant_deploy.py     # 技能5：量化编排 + ESP32 代码/预算报告
├── s6_infer.py            # 技能6：加载训练模型，输出格式化识别结果
├── s7_mic_infer.py        # 技能7：麦克风实时切句 + 推理
├── s8_eval_report.py      # 技能8：真实域统一评估口径（误执行/分组/阈值扫描/margin）
├── s9_record_quota.py     # 技能9：真实正向语料采集配额（按会话切分）
├── verify_all.py          # 无 torch/ncnn 也能跑的全链路冒烟验证
├── esp32/                 # 静态 C 接口 + IDF 组件模板
└── build/                 # 所有产物（已 gitignore）
```

## 环境

已验证环境：**Python 3.12 + numpy**，没有 torch / ncnn / edge-tts / ffmpeg，
`verify_all.py` 仍然 55/55 通过（用 synthetic 语音 + surrogate 推理）。

> 注意：本机 PATH 上的 `python` 是 Espressif 工具链自带的，通常**没有 numpy**。
> 先执行 `python -c "import numpy; print(numpy.__version__)"` 自检；报错就换用
> 装了 numpy 的解释器，或 `python -m pip install numpy`。本次验证使用的是
> DSH 运行环境自带的 Python（`...\dsh-runtimes\...\python.exe`）。

生产训练/量化需要额外安装：

```bash
# 必装
pip install numpy

# 可选：真实 TTS（技能1）
pip install edge-tts        # 另需 ffmpeg 在 PATH
# 可选：训练（技能3/4）
pip install torch           # CPU 版即可
# 可选：ncnn 推理（技能4/5）
pip install ncnn
# pnnx / ncnn2int8 是命令行工具，按 ncnn 官方 release 下载后加入 PATH
```

## 快速开始

```bash
# 全链路自检（当前机器就能跑，约 12 秒）
python pipeline/verify_all.py

# 1. 造数据：先用离线合成音把链路跑通
python pipeline/s1_gen_tts.py --backend synthetic --voices v_f1,v_m1 --out pipeline/build/s1_tts

# 真实中文 TTS（需 edge-tts + ffmpeg；自动转 16k 单声道）
python pipeline/s1_gen_tts.py --backend edge --voices v_f1,v_f2,v_m1 --rates 1.0,0.9,1.1

# 1a. 数据体检：空文件 / 会被 max_frames 截断的 wav
python pipeline/audit_duration.py --labels pipeline/build/s1_tts/labels.csv

# 2. 特征/增强/划分
python pipeline/s2_build_dataset.py --labels pipeline/build/s1_tts/labels.csv \
    --aug 2 --neg-ratio 0.12 --calib 300
#    特征逐条写 memmap，不在内存里堆 list，峰值内存与样本数无关；
#    2 GB 的容器（如 AutoDL 无卡模式）也能一次跑完 8930 条，
#    不需要 --max-samples 分批。老版本会在 np.stack + astype 处被 OOM kill（exit=137）。

# 3. 训练（需 torch）
python pipeline/s3_train.py --data-dir pipeline/build/s2_dataset --epochs 60

# 4. PC 验证（有 ncnn 用 ncnn，否则自动退到 torch/surrogate）
python pipeline/s4_verify_pc.py --backend auto --split test

# 5. 量化 + 部署产物
python pipeline/s5_quant_deploy.py --model-dir pipeline/build/s3_train \
    --data-dir pipeline/build/s2_dataset

# 6. 训练完成后推理：终端格式化输出，或落成 JSON/JSONL/CSV
python pipeline/s6_infer.py path/to/命令.wav
python pipeline/s6_infer.py path/to/wav_dir --format json --out pipeline/build/infer.json
```

**先跑 `--dry-run`/`--check` 是刻意设计的**：没有训练/量化工具链时，
代码仍会生成计划、数据、C 头文件和报告，并在报告里明确写「未执行」，
不会伪造一个模型文件。

## 技能与代码对应

| 技能 | 入口 | 关键产物 |
| --- | --- | --- |
| 1 TTS 批量语料 | `s1_gen_tts.py` | `wav/**`、`labels.csv`、`stats.json` |
| 1a 导出 s1 文本给 CosyVoice | `s1a_export_cosyvoice_csv.py` | `cosyvoice_texts.csv` |
| 1b 导入已有 CosyVoice3 产物 | `s1b_import_ttsgen.py` | 同 1（`wav/**`、`labels.csv`），另有 `import_report.json`、`skipped.csv` |
| 1c 时长体检 | `audit_duration.py` | `flagged.csv`、`summary.json`（空文件/截断/过短/格式） |
| 2 数据集构建 | `s2_build_dataset.py` | `{train,val,test}_{x,y}.npy`、`calib_x.npy`、`meta.json`、`fbank_tables.h` |
| 3 多任务训练 | `s3_train.py` | `best_model.pth`、`model.pt`、`train_log.csv`、`report.md` |
| 4 PC 验证 | `s4_verify_pc.py` | `metrics.json`、`predictions.csv`、`errors.csv`、`report.md` |
| 5 量化部署 | `s5_quant_deploy.py` | `calib/*.bin`、`model_int8.*`、`esp32/`、`REPORT.md` |
| 6 格式化推理 | `s6_infer.py` | 终端 / JSON / JSONL / CSV 识别结果（`--out` 才落盘） |
| 7 麦克风实时推理 | `s7_mic_infer.py` | 终端逐句结果；可选 JSONL 日志（`--jsonl`） |
| 8 真实域评估口径 | `s8_eval_report.py` | `*.json` / `*.md` 报告：误执行率、分组、阈值扫描、误执行明细 |
| 9 采集配额 | `s9_record_quota.py` | `quota.csv`、`sessions/*.txt`、`summary.json` |

### 技能7：麦克风实时推理

不读 wav，直接开麦克风：10 ms 帧能量 VAD 切出整句 -> 重采样 16 kHz -> 复用
技能6 的特征/模型/结果结构。默认停顿 300 ms 判停，延迟约 300 ms + 推理时间
（CPU 约 20~30 ms）。

- 采集：`sounddevice` 优先，缺失时用 Windows 自带 waveIn（`--source winmm`）；
- **不要在采集侧放大**：块级固定增益不知道后面会说多响，麦克风峰值到 -25 dBFS
  时 30 dB 增益会撞满刻度（实测 11% 样本被削平，谐波压成方波，识别全废）。
  现在的做法是启动只测 0.6 s 底噪做报告，切出整句后按峰值归一到 -6 dBFS，
  纯缩放不削波；模型用整句 CMVN，绝对电平本来就不影响特征；
- `--probe N` 试录看电平、`--list-devices` 看序号、`--mode window` 连续滚动推理。
- 采样率默认自动选 48/32/16 kHz 这类 16 kHz 的整数倍，避免驱动先重采样到
  44.1 kHz、我们再转 16 kHz 的双重滤波；`--channels 2` 只在阵列麦克风真的
  分两路时才有效（本机 AMD 阵列麦两路相关系数 1.0，是复制信号，保持 1 通道）。

```powershell
python pipeline/s7_mic_infer.py --list-devices
python pipeline/s7_mic_infer.py --probe 2 --source sounddevice
python pipeline/s7_mic_infer.py --source sounddevice --single
```

真实域标定（模型只用合成语音训练，真实房间会整体压低置信度，先用真实录音
重标定阈值，再决定是否做域适配训练）：

```powershell
# 1) 按脚本逐句录音，每句自动存 wav + json（含三头完整概率与标准答案）
python pipeline/s7_mic_infer.py --script pipeline/build/mic_calib_script.txt

# 2) 对答案、看准确率与置信度分布、扫最优阈值
python pipeline/build/calib_real.py pipeline/build/mic_dump pipeline/build/mic_calib_script.txt
```

`mic_calib_script.txt` 每行是 `句子<TAB>房间<TAB>操作<TAB>参数`，干扰句写 `-`；
录音时只念第一列。

### 技能8：真实域统一评估口径

`s6_infer.py --format json` 的产物 + 真值 CSV（或 `mic_dump*` 目录）→ 一次出齐四件事：
**误执行率**（三头 argmax 错但仍过阈值、真的下发了指令）、分组归因（距离/节奏/说话人）、
room 阈值扫描、以及每条误执行的房间 top2 与 margin（区分"笃定错"还是"摇摆错"）。

为什么单独做一层：`eval_pilot.py` 只给 joint / e2e / 拒识率，看不出"静默开错房间"，
也无法定位错在远场还是某个词。

```powershell
# 多模型并排 + 按条件分组
python pipeline/s8_eval_report.py `
    --pred mixed_tta1=pipeline/build/real_quota/probs_mixed_tta1.json `
    --pred base_tta1=pipeline/build/real_quota/probs_base_tta1.json `
    --labels pipeline/build/real_quota/real_eval.csv `
    --group-by distance,rhythm,voice `
    --out-md pipeline/build/eval_report/real_eval.md

# mic_dump3 这种一条一个 utt.json 的目录（真值在 label 文本里）
python pipeline/s8_eval_report.py `
    --pred mixed_tta1=pipeline/build/mic_dump3_probs_mixed_tta1.json `
    --dump-dir pipeline/build/mic_dump3 --out-json pipeline/build/eval_report/mic_dump3.json
```

真值三列任一等于 INVALID 即按 OOD 负样本计（执行即算误执行）；`--dump-dir` 下文本
推断不出标签同样按 OOD 处理。

### 技能9：真实正向语料采集配额

按「**一个会话 = 一个说话人 + 一种距离 + 一种底噪**」切文件，避免扁平清单的两个坑：
录音者看不出这一遍该站 0.5 m 还是 3 m、该不该开电视；`s1c --resume` 按文本匹配会把
重复文本当成"已录过"整批跳过。

配额矩阵：训练 S1–S3（近场安静 / 远场安静 / 远场带底噪，句式 0/1）；评测 S1–S3 只补
「近场安静 + 句式 2」测**措辞泛化**，S4 整人留出测**换人泛化**。同一句式并行套到 5 个
房间，房间词成为唯一变量；远场安静 vs 远场带底噪 用来把「距离」和「噪声」拆开。

```powershell
python pipeline/s9_record_quota.py --out-dir pipeline/build/record_quota
python pipeline/s1c_record_real.py --script pipeline/build/record_quota/sessions/train_S1_near_quiet.txt --manual-stop
```

每个会话内文本唯一，可直接 `--resume` 续录；**不要再用 `--repeat/--eval-ratio`**，
split 已在配额里定死，混用会打乱留出。

## 数据契约

### `labels.csv`（技能1 → 技能2）

| 列 | 说明 |
| --- | --- |
| `audio_path` | 相对 labels.csv 的路径，如 `wav/0_0_0/00_v_f1_r1p0.wav` |
| `text` | 该条音频对应的文本 |
| `room_id` / `action_id` / `param_id` | 三头标签，已按强绑定校验 |
| `voice` / `rate` / `variant_idx` | 音色、语速、句式序号 |
| `backend` / `duration_sec` | 生成后端与时长 |

### 导入已有 CosyVoice3 产物（技能1 的替代路径）

`tts_gen/` 已经跑完、wav 已存在时**不要重跑推理**，用导入器：

```bash
# 0) 先体检：只做标签映射与文件存在性检查，不写任何 wav
python pipeline/s1b_import_ttsgen.py \
  --manifest <tts_gen 产物目录>/manifest.csv --dry-run

# 1) 真转换（24k -> 16k 抗混叠、写 labels.csv）
python pipeline/s1b_import_ttsgen.py --manifest <tts_gen 产物目录>/manifest.csv

# 2) 接技能2
python pipeline/s2_build_dataset.py --labels pipeline/build/s1_tts/labels.csv
```

必须在 **wav 所在的那台机器**上跑（脚本不加载模型，但要把 1 GB 级音频读一遍）。

三条要点：

1. **标签来源是 manifest 的 `src_*` 列，不是 `tts_gen` 的文本**：
   `src_action` → action（`open/close/brighten/darken/switch_mode`），
   `src_mode_mask` 的第 0/1/2 位 → 夜灯/日灯/暖光（对应 `PARAMS` 的 3/4/5），
   `src_room_mask` 的单热位 → room。脚本会拿 `src_room_desc` / `src_mode_name`
   回头交叉校验，掩码顺序一旦和 `slots.py` 漂移就整条跳过，不写脏标签。
2. **24 kHz 必须转成 16 kHz**：`s2_build_dataset.py` 在抽特征之前就调
   `check_canonical_wav()`，采样率不符直接抛错。转换用的是频域截断重采样，
   不是 `audio_io.resample_linear`——后者在 24k→16k 时会把 8~12 kHz 折进 0~4 kHz
   （实测 10 kHz 纯音降到 16k 后，线性插值在 6 kHz 处残留能量 2517，频域截断为 0）。
3. **「客厅、餐厅」这类双房间样本会被跳过**（`room` 头只有 5 个单房间类）。
   当前 `data/template.csv` 的量：10 370 条计划里 8 930 条可导入（86.1%，覆盖全部
   35 个合法组合），1 440 条（359 个文本）因双房间被跳过，清单见 `skipped.csv`。
   要收编这批样本，得给 `slots.ROOMS` 加第 6 类并同步改 `NUM_CLASSES`，
   会连带影响 `meta.json`、`fbank_tables.h` 与已训模型，属于另一件事。

### 让 CosyVoice 使用与 `s1_gen_tts.py` 完全相同的文本

`tts_gen/tts_cosyvoice3.py` 默认读 `data/template.csv`（`text_gen` 的语料），
和 `pipeline/textgen.py` 不是同一套句子。直接跑，生成的 wav 文本会和 `s1` 不同。

用桥接脚本导出：

```bash
python pipeline/s1a_export_cosyvoice_csv.py
# 默认写 pipeline/build/cosyvoice_texts.csv，283 句、35 个合法组合
```

然后让 `tts_gen` 读这份 CSV：

```bash
python tts_gen/tts_cosyvoice3.py \
  --csv pipeline/build/cosyvoice_texts.csv \
  --out-dir tts_gen/wav_cosyvoice3_clean

python pipeline/s1b_import_ttsgen.py \
  --manifest tts_gen/wav_cosyvoice3_clean/manifest.csv \
  --out pipeline/build/s1_tts_clean --overwrite
```

`s1a` 补齐了 `action / room_mask / mode_mask / room_desc / mode_name`，
`s1b` 会按和 `s1` 相同的规则映射成 `room_id/action_id/param_id`。  
这样 wav 的**文本字符串**和**三头标签**都与 `s1` 一致，只是音色从 edge/synthetic
换成了 CosyVoice 的参考音色。

### 数据集（技能2 → 技能3/4）

- `train_x.npy` / `val_x.npy` / `test_x.npy`：`float32 [N, 1, max_frames, 40]`（默认 576 帧上限 = 5.76 s），
  句尾补的是**归一化之后的静音值**（不是 0）；
- `train_len.npy` / ...：`int32 [N]`，每条的真实有效帧数（训练裁剪、端侧推理都按它算）；
- `train_pad.npy` / ...：`float32 [N]`（global CMVN，默认）或 `float32 [N, 40]`（band CMVN，仅对照实验），
  每条自己的静音填充值，训练 batch 补齐时用；
- `train_y.npy` / ...：`int64 [N, 3]`，列顺序 room / action / param；
- `calib_x.npy`：`float32 [K, 1, max_frames, 40]`，K 默认 300；
- `*_samples.csv`：与 npy 行序一一对应，含 `audio_path`/`text`/`is_negative`；
- `meta.json`：特征参数、类别表、阈值、划分规则、类别计数、跳过统计、有效帧分位数。

### 损坏 wav 的处理（技能2）

构建数据集时默认**逐条探测音频并跳过坏文件**，不会因为一条 wav 让整批失败：

```bash
python pipeline/s2_build_dataset.py --labels pipeline/build/s1_tts/labels.csv
```

- 跳过条件：文件不存在、格式不是 16k/16bit/mono、`data` 块被截断、
  解码失败、短于一个 25 ms 分析窗、采样点含 NaN/Inf；
- 跳过清单写到 `<out>/skipped.csv`（列：`audio_path`、`text`、`reason`、`source`）；
- `meta.json` 的 `skipped.count` 记录条数；
- 想恢复“遇到坏文件立即失败”的旧行为，加 `--strict`；
- 跳过比例超过 5% 会打印警告，建议回头检查 TTS/导入阶段。

注意：跳过发生在**计划阶段**，因此 npy 的行数会相应减少；被跳过的文本如果正好
是某个类别的 val/test，该类别的验证样本会变少，但不会影响其他类别。

### 类别与无效类

- 房间 5 类 + INVALID = 6；动作 4 类 + INVALID = 5；参数 6 类 + INVALID = 7；
- 负样本（白噪/粉噪/静音/ babble）三头全部标 INVALID；
- 推理时：任一头 INVALID、或三头 softmax 最大值小于阈值、或参数不在该动作的
  合法集合内，都会被过滤/纠正。默认开启结构化解码：参数只在
  `VALID_BIND[action] ∪ {无效}` 里挑，不需要事后修正；关掉
  （`config.DECODE["structured"]=False`）才回退到「退化为无参数」的旧行为。

## wav 时长体检（数据体检）

`audit_duration.py` 不加载模型，只读 WAV 头，先统计哪些 wav 会因时长/格式问题
「预计出错」。训练前跑一遍，比训完再看指标更省时间。

```bash
# 默认读 pipeline/build/s1_tts/labels.csv
python pipeline/audit_duration.py

# 指定清单，或直接扫目录 / 通配符
python pipeline/audit_duration.py --labels pipeline/build/s1_tts/labels.csv
python pipeline/audit_duration.py path/to/wav_dir --max-frames 128

# 只信 CSV 里的 duration_sec，不读 wav（更快，但查不出空文件/坏文件）
python pipeline/audit_duration.py --no-measure
```

判定规则：

| 标记 | 含义 |
| --- | --- |
| `truncated` | Fbank 帧数 > `max_frames`（默认 576 帧 = 5.76 s），尾部不会进入模型 |
| `too_short` | 短于一个分析窗（25 ms）或 `--min-sec` |
| `bad_format` | 不是 16 kHz / 16 bit / 单声道 |
| `empty` | 0 字节空文件 |
| `unreadable` | 文件缺失、WAV 损坏、data 块被截断 |
| `duration_mismatch` | CSV 的 `duration_sec` 与实测差 > `--tolerance`，只提示，不算风险 |

产物：

- `pipeline/build/audit_duration/flagged.csv`：逐条风险明细（时长、帧数、超出时长、原因）；
- `pipeline/build/audit_duration/summary.json`：总数、总时长、风险数量/时长、
  截断损失、时长分布、最长样本。

`--fail-on-risk` 有风险时退出码 1；`--no-write` 只打印报告。空文件/不可读文件
如果 CSV 里有 `duration_sec`，会按该时长计入总时长和分布，报告里会标注。

## 和端侧 C 的硬对齐

`features.export_c_tables()` 会把 Hamming 窗和 40 个 Mel 三角滤波器的
FFT bin 边界写成 `fbank_tables.h`，C 侧直接 include。Python 与 C 必须同时满足：

| 项 | 值 |
| --- | --- |
| 采样率 / 位深 / 声道 | 16000 / 16 bit / mono |
| 预加重 | 0.97 |
| 帧长 / 帧移 | 400 点(25 ms) / 160 点(10 ms) |
| 窗 / FFT | Hamming / 512 |
| 功率谱 | `|X|² / 512` |
| Mel | 40 维，fmin=20 Hz，fmax=7600 Hz，三角滤波器定义在 bin 域 |
| log | `ln(max(x, 1e-10))` |
| 归一化 | 整句 CMVN，`(x-mean)/(std+1e-5)`，有效帧统计；`cmvn="global"`（默认）全局共用一个标量，`band` 逐 Mel 维统计（实测会抹掉频谱包络，合成 test 0.920→0.667，仅作对照） |
| 长度 | `max_frames`（576 帧 = 5.76 s）只是**窗口上限**；实际 T 按 32 帧粒度向上取整到桶（`length_bucket`），补静音值 |

`s2_dataset/ref/` 会放一条参考 wav + Python 特征，先对齐 C 前端再谈模型精度。

## 训练说明

- 模型（`ds_cnn_v2`）：stem `3×3 conv stride=(2,2)` 提前下采样 → 3 层 depthwise-separable
  块（通道 24/48/64/96，stride 分别为 (2,2)/(2,2)/(2,1)）→ 全局 mean+energy 池化 → 128 维
  embedding → 三个 Linear 头；约 **3.96 万参数**，int8 权重约 **42.6 KB**，
  满窗 576 帧 **5.71 M MAC**、典型 190 帧（1.9 s）**1.88 M MAC**、1.5 s 短句 **约 1.5 M MAC**，
  峰值激活 `stem` 138,240 元素（576 帧；390 帧时为 93,600）
  （fp32 553 KB / int8 135 KB，上板用 int8 那份，内部 SRAM 放得下）；
- 输入长度：`T` 不固定，模型对任意帧数都成立（stem/池化都不绑定尺寸）；
  但训练/验证/端侧统一按 **32 帧一个桶**（`FEATURE["length_bucket"]`）对齐，
  即 `T = bucket(有效帧数) ≤ 576`，最多 31 帧静音填充。按桶分组凑 batch，
  同批同 T，既不为了让最长样本对齐而白算，也不引入 train/serve 的长度偏差；
- 长度语义必须一致（踩过的坑）：池化是 `mean+energy`，对 T 敏感；
  如果训练补到 batch 最长、推理只喂有效帧，同一句话会得到两套池化特征，
  实测 94.4% → 85.4%；
- 损失：三个 `CrossEntropyLoss`（类别频率倒数平方根加权、label smoothing 0.05）等权求和；
- 早停指标：验证集「三头全对」准确率；
- 导出：训练结束只 trace 一次，得到 `model.pt`（三个输出 blob）；pnnx 用 576 帧定长
  shape 转换，但图里没有绑死尺寸，ncnn 运行时按输入 `h` 重算；
- 验证集/测试集都同时报告「三头全对」和「仅有效指令三头全对」，
  后者才是业务关心的指标。

## PC 验证说明

- `--backend ncnn`：加载 `model.ncnn.param/bin`，自动从 param 文本里找 Input blob 名；
- `--backend torch`：加载 `model.pt`；
- `--backend auto`：ncnn → torch → surrogate 依次探测；
- `surrogate` 是固定随机权重的统计模型，**只能验证数据流/指标计算**，
  报告和终端都会明确警告，不能拿它的准确率下结论；
- 有 ncnn + torch 时，报告会额外给出 `torch_max_abs_diff` 和
  `量化后三头全对率下降`（目标 ≤2%）；
- pnnx 转换后的输出 blob 名不一定是 `room/action/param`，可用
  `--output-blobs 名字1,名字2,名字3` 指定（用 Netron 打开 `.param` 能看到）。

指标口径：

- `joint_valid_acc`：只统计有效指令，三头 argmax 全对，**不卡阈值**；
- `e2e_valid_acc`：只统计有效指令，经过置信度阈值 + 绑定后处理后仍可执行且
  三个 id 全对；
- `e2e_acc`：**分母包含负样本**；负样本被正确拒绝时不算“正确命令”，
  所以它的上限是「1 - 负样本比例」，不要拿它和 `joint_valid_acc` 直接比；
- `false_accept_rate`：负样本被当成有效指令的比例；
- `false_reject_rate`：有效指令因阈值被拒的比例。

## 格式化推理输出（技能6）

训练完成后用 `s6_infer.py` 对单条 wav / 目录 / 清单做推理。它复用技能4 的
torch / ncnn 后端和同一套 Fbank，输出统一的业务结构：

```bash
# 单条：终端可读格式
python pipeline/s6_infer.py path/to/命令.wav

# 批量目录 -> JSON（外层含 backend / thresholds / results）
python pipeline/s6_infer.py pipeline/build/s1_tts/wav \
    --format json --out pipeline/build/infer.json

# 按技能2 的样本清单推理 -> JSONL
python pipeline/s6_infer.py --csv pipeline/build/s2_dataset/test_samples.csv \
    --format jsonl --out pipeline/build/pred.jsonl

# 量化模型上板前的 ncnn 推理
python pipeline/s6_infer.py a.wav --backend ncnn \
    --param pipeline/build/s5_deploy/model_int8.param \
    --bin pipeline/build/s5_deploy/model_int8.bin
```

单条结果（`--format json` 时外层再包 `schema/backend/thresholds/count/results`）：

```json
{
  "audio": "D:/.../000000.wav",
  "valid": true,
  "reason": "",
  "intent": "把客厅的灯调亮",
  "confidence": 0.912,
  "room":   {"id": 1, "code": "living", "text": "客厅", "conf": 0.981},
  "action": {"id": 2, "code": "brighten", "text": "调亮度", "conf": 0.950},
  "param":  {"id": 1, "code": "brighter", "text": "调亮", "conf": 0.912},
  "binding_fixed": false,
  "duration_sec": 1.62,
  "source_sample_rate": 16000,
  "resampled": false,
  "truncated": false,
  "backend": "torch"
}
```

约定：

- **不会偷偷用 surrogate**：默认 `--backend auto` 依次探测 ncnn / torch，都没有
  训练产物就报错退出；只有显式 `--backend surrogate --allow-surrogate` 才允许，
  用于链路自检，结果没有识别意义；
- 非 16 kHz 输入走 `audio_io.resample_antialias`（FFT 频域截断，不是线性插值），
  结果里 `resampled=true`；
- 超过 `max_frames`（默认 576 帧 = 5.76 s）会截断，结果里 `truncated=true`；
- 推理按**桶**喂输入（`T = bucket(有效帧数)`），1.5 s 的句子只花满窗约 40% 的算力；
- 结构化解码（`config.DECODE`）：动作定了之后，参数只在 `VALID_BIND[action] ∪ 无效`
  里挑，色温不会出现在「调亮度」的结果里；`valid=false` 时才可能 `binding_fixed=true`；
- 置信度取**实际报告槽位**的概率，结构化解码不做子集归一化，阈值刻度不变；
- `--topk` 控制每个头的候选列表（默认 3，设为 0/1 关闭）；
- `--csv` 默认读 `audio_path`（相对 csv 所在目录），有 `text` 列时回填
  `reference_text`；
- 单条坏文件默认跳过并继续，退出码为 1（`--fail-fast` 可改成立即失败）；
  `--require-valid` 时只要有结果被拒绝，退出码为 2。

## 量化与部署说明

`s5_quant_deploy.py` 会生成：

- `calib/*.bin`：float32 原始特征，`calib_list.txt` 一行一个；
- `quant_commands.ps1`：先 pnnx 转 ncnn，再 ncnn2int8 量化；
- `esp32/`：`cmd_model.cpp/.h`、生成的 `model_info.h`/`cmd_labels.h`、IDF 组件；
- `REPORT.md`：工具链执行状态、Flash/PSRAM/SRAM 预算、峰值激活、MACs。

关于 `.table`：`ncnn2table` 的 imagelist 是面向图像模型的；fbank 是 float 输入，
需要按你使用的 ncnn 版本支持的输入方式，或用 ncnn Python 跑 float 模型收集
各 blob 的 scale 后手写 `.table`。代码里不会伪造一个量化表，缺少 `.table` 时
`ncnn2int8` 会明确跳过并写进报告。

## 与题目示例代码的差异（有意修正）

1. **文本模板按动作分组**：`f"{action}{room}的灯"` 拼不出自然的「调亮度/切模式」，
   改为每个动作一组句式，再叠加口头词；
2. **增强放在波形域**：先加噪/混响/音量/变速，再提 Fbank；直接往 Fbank 加高斯噪声
   不等于真实信道；
3. **按文本分组划分**：同一句话的不同音色/语速只进一个 split，避免文本泄漏；
4. **负样本按 split 比例分配并同样增强**：否则训练集里负样本占比会被放大；
5. **校准集分层抽取**：不是纯随机，尽量覆盖每个类别；
6. **三头显式加 INVALID 类**：负样本三头都标 INVALID，推理时统一过滤；
7. **TorchScript 只在训练结束导出一次**：不在每个 epoch 里 trace；
8. **参数量/内存先算再训**：3.96 万参数、42.6 KB int8、峰值激活 365.6 KB（fp32）/ 91.4 KB（int8），
   上板前就能判断预算；
9. **C 侧输入布局显式约定**：`ncnn::Mat(w=F, h=T, c=1)`，`h` 是**补到桶之后的帧数**，
   与 `[1,1,T,F]` 对齐；`T` 由前端按 `VC_INPUT_BUCKET`（32 帧）取整，`VC_INPUT_T` 只是上限；
10. **param 内存加载自动补 `\\0`**：`EMBED_FILES` 的二进制块可以直接用；
11. **句尾补静音而不是 0**：CMVN 域的 0 代表「本句平均能量帧」，补 0 等于往句尾
    塞一段噪声；补 `(log_eps-mean)/(std+eps)` 才与「先补静音再 CMVN」等价；
12. **结构化解码写进端侧**：`vc_bind_allowed` 直接约束参数 argmax，
    不花算力就把「开灯不可能带夜灯」这类非法输出清零。

## 本机验证记录

| 项 | 结果 |
| --- | --- |
| `python -m unittest discover -s pipeline/tests -v` | **32/32 通过**（2026-11-28，含静音填充/变长/桶对齐/结构化解码断言） |
| 结构自检（torch 2.15 CPU） | 39,570 参数；576 帧 5.71 M MAC；峰值 138,240 元素；trace 后 150/230/390 帧均可跑 |
| 定长 vs 变长一致性 | 同一段音频满窗与短窗概率差 < 2e-4，按桶补齐后语义仍等价 |
| `python pipeline/verify_all.py` | 旧产物是 v1 架构，需按 s2→s3→s5→s4 重跑后再执行 |
| `s6_infer.py` 单条/批量（surrogate） | 终端/JSON/JSONL/CSV、重采样/截断、坏文件跳过均跑通（非精度结论） |
| `audit_duration.py` | 空文件/截断/过短/格式/截断损失统计跑通，`verify_all` 中有 4 项断言 |
| 数据构建可复现性 | 同 seed 两次构建，7 个 npy 的 MD5 完全一致（v1 数据） |
| ESP32 C++ 语法 | 本机无 xtensa 工具链，未执行 `-fsyntax-only`；接口/常量已人工核对 |
| 真实训练 | 未执行（本机 CPU torch 可跑，但缺 s1 全量 wav） |
| pnnx / ncnn2int8 | 未执行（本机无工具链） |

C++ 只做了语法/接口检查，没有链接真实 ncnn、没有上板跑；真实精度与耗时仍需在
有 torch + ncnn + ESP32-S3 的环境里补测。

## 实测结果（GPU 机，`max_frames=390`）

数据：train 44,451 / val 1,842 / test 1,871（负样本 2,224 条，占 4.6%）；
有效帧 P10/P50/P90 = 126/230/390。test 里满窗（`n>=390`）194 条，
`--eval-drop-truncated` / `--exclude-truncated` 剔掉后为 1,667 / 1,677 条，
下面指标都在**可部署口径**（≤3.9 s 的完整句）内。

| 配方 | test 三头全对 | 端到端（有效） | 平均 MAC |
| --- | --- | --- | --- |
| 全量 + `--precise-bn` + 按桶推理 | **94.81%** | **90.91%** | **2.39 M** |
| 同权重 + `--fixed-length`（390 填充） | 95.59% | 86.36% | 3.91 M |
| 剔满窗训练 + 按桶 | 94.30% | — | 2.39 M |
| 剔满窗训练 + `--t-jitter` | 94.06% | — | 2.39 M |
| 旧配方（训练补到 batch 最长）+ 定长推理 | 94.39% | — | 3.91 M |
| 旧配方 + 按桶推理（train/serve skew） | 85.36% | — | 2.39 M |

阈值扫描（`s4_full_precisebn/predictions.csv`，接受判据 = 三头都不是 INVALID
且三个 conf 均 ≥ th）：

| th | 接受率 | 接受后正确率 | 端到端（有效） |
| --- | --- | --- | --- |
| 0.40 | 97.7% | 95.7% | 93.5% |
| 0.45 | 96.6% | 96.2% | 92.9% |
| 0.50 | 94.9% | 97.2% | 92.2% |
| 0.55（当前） | 93.1% | 97.6% | 90.9% |
| 0.60 | 90.8% | 98.3% | 89.3% |

几条结论，别重复踩：

- **定长不换按桶**：三头全对只多 0.78 个点，但概率分布变平、被阈值拒得更多，
  端到端反而掉 4.5 个点，算力还多 64%。按桶（2.39 M）是定案，`--fixed-length`
  只作复现 skew 的对照实验保留；
- **旧配方的 94.39% 追不回来也不值得追**：它靠"每批补到最长"白拿了约 1.7 个点
  （同定长下新模型 95.59 vs 旧 97.3 的差距来自训练配方+更多数据），代价是部署侧
  必须满窗算；
- **`--t-jitter` 无收益**（94.06% < 94.30%）：它只往"更长"方向扰动，而部署用的是
  最短的"自己的桶"，方向反了，保留开关仅作排查；
- **`--precise-bn` 是必须的**：按桶训练时每批 T 不同，`BatchNorm2d` 的 running stats
  被多尺寸平均，lr 高一点就严重滞后，评估读到过期统计 → val 从 0.83 掉到 0.41
  再弹回 0.89，best_model 等于用噪声挑。每轮评估前用训练集重算统计（`momentum=None`
  累积平均、dropout 保持 eval、不动权重）后，val 稳定在 0.89~0.95，best epoch 35；
- **阈值还没定死**：0.45 端到端最高但接受后正确率只有 96.2%（每 26 条对就插一条错），
  0.50 是 92.2%/97.2%。当前负样本是 TTS 合成的，不覆盖真实麦克风的混响/远场/电视声，
  **等 s5 量化后在真机采 30~50 条再定**，`model_info.h` 的三个阈值同步改。

复现命令（`--out` 必带，否则覆盖 `build/s4_pc`）：

```bash
python pipeline/s3_train.py --eval-drop-truncated --precise-bn
python pipeline/s4_verify_pc.py --exclude-truncated --out pipeline/build/s4_full_precisebn
python pipeline/s4_verify_pc.py --fixed-length --exclude-truncated --out pipeline/build/s4_full_fixed
```

## 已知限制 / 下一步

- `synthetic` 后端是伪语音，**不能用于训练精度结论**；生产必须换 edge/CosyVoice 等；
- 没有真实数据时，`s3_train.py` 只跑 `--check`；`model.pt` 需要装 torch 后生成；
- 没有 ncnn 工具链时，`s5` 只生成校准集/C 代码/预算报告，不生成 int8 权重；
- `pipeline/` 侧的结构改造（`ds_cnn_v2`）已用 torch 自检：39,570 参数、
  390 帧 3.91 M MAC、峰值 93,600 元素，同一段音频在 390 帧与 119 帧下概率差 < 2e-4，
  说明「补静音 + 变长」与旧定长路径一致；
- 峰值激活现在是 `stem` 的 138,240 元素（576 帧；fp32 553 KB / int8 135 KB），上板用 int8 那份，
  不必为激活开 PSRAM；`g_input_buf` 90 KB（576×40×4）是 static 缓冲，别放任务栈；
- 真实麦克风前端与 `features.py` 的逐帧对齐仍是上板前最容易翻车的一步，
  先用 `s2_dataset/ref/` 做数值对齐；
- `audit_duration.py` 报 `empty` 说明 wav 没有真正落盘；`s2` 会跳过这些文件，
  实际训练集行数会小于 `labels.csv`，训练前要先补齐/重导；
- `truncated` 是模型输入上限造成的硬截断：默认 576 帧 = 5.76 s，超长句尾部不参与
  训练/推理。训练侧可用 `s3_train.py --drop-truncated` 先把这批样本剔掉，
  或回到 TTS 阶段控制句长/切分；
- **产品兜底（与上面这条配套）**：线上 VAD 最长 5.76 s 强制断句，未闭合就送模型；
  断句后仍判为「截断」的句子一律拒识，不猜后半句说什么。这样模型永远只见 ≤5.76 s
  的完整句，训练/部署口径不会漂；

## ds_cnn_v2 改造记录（2026-11-28）

| 改动 | 位置 | 效果 |
| --- | --- | --- |
| stem `stride=(2,2)` 提前下采样 | `config.MODEL["stem_stride"]` / `models.py` | 峰值激活 422,400 → 79,200 元素（同 330 帧口径） |
| 通道瘦身 24/48/64/96，块 stride (2,2)/(2,2)/(2,1) | `config.MODEL` | 参数 42,354 → 39,570；MAC 19.74M（330 帧）→ 3.91M（390 帧） |
| 全局 mean+energy 池化 | `models.MultiCmdModel.pool_features` | 保留能量离散度；只用 mul+全局池化，int8 全支持 |
| 句尾补静音值（不再补 0） | `features.cmvn_normalize` / `s2` / `s3.pad_collate` | 与「先补静音再 CMVN」严格等价 |
| 逐频带 CMVN（band，**已否决，默认关闭**） | `FEATURE["cmvn"]`、`features.cmvn_stats` | 逐带减均值会把跨频带电平差（频谱包络/共振峰）抹平，而 `mean_energy` 池化的均值分支正靠它分类：合成 test 0.920→0.667，真实域同样塌 |
| 变长训练/推理（按桶对齐） | `FEATURE["length_bucket"]`、`features.bucket_frames`、`s3.BucketBatchSampler`、`s4.build_inputs`、`s6/s7` 走 `extract_input` | 短句不再白算 30%~55% 卷积；T 在训练/验证/端侧完全一致 |
| C 侧动态帧 + 耗时埋点 | `esp32/cmd_model.cpp` | 按 `frames` 构造 Mat；`infer_us`/`vc_model_last_us()` |
| 结构化解码 | `slots.decode_result(structured=True)` / C `vc_argmax_param_subset` | 非法动作-参数组合直接出局，零算力 |
| **长度协议对齐（补漏）** | `config.FEATURE["length_mode"]="bucketed"`、`length_bucket=32` | 修掉 train/serve skew：池化对 T 敏感，训练补到 batch 最长、推理不补会掉 9 个百分点（94.4% → 85.4%） |

改完必须按顺序重跑（旧 `build/` 产物是 v1，不能混用）：

```powershell
python pipeline/s2_build_dataset.py
python pipeline/s3_train.py              # 想剔掉满窗样本加 --drop-truncated
python pipeline/s5_quant_deploy.py
python pipeline/s4_verify_pc.py --backend ncnn
python pipeline/s4_verify_pc.py --backend ncnn --fixed-length   # 老协议（满窗填充），用来复现 train/serve skew
```

只调整长度协议（比如这次改 `length_bucket`）不需要重建数据：`*_len.npy` / `*_pad.npy`
已经存了每条的有效帧和静音值，直接重跑 `s3_train.py` → `s4_verify_pc.py` 即可。
`metrics.json` 里会多出 `avg_frames` / `avg_macs` / `full_macs`，
用它们核对端侧实时性预算；与 torch 的最大概率差应 < 0.02。

## 增量扩展

新增房间：只改 `slots.py` 的 `ROOMS`，`NUM_CLASSES`、C 标签、绑定矩阵、数据生成
全部自动跟随；新增模式：改 `PARAMS` 和 `VALID_BIND[3]`。然后从技能1 增量重跑
（`--overwrite` 会覆盖同路径文件），再跑技能2/3/4/5 即可，不需要改模型代码。

