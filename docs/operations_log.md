# 操作日志（operations_log.md）

> 目的：记录本项目每次由助手执行的操作与产生的变化，便于回溯与回滚。
> 约定：每次操作追加一条记录，包含【时间 / 类型 / 执行内容 / 变化 / 回滚方式】。
> 类型分三级：`只读`（盘点、检查，不改任何文件）、`写入`（新建/修改文件）、`删除`（清理数据，须先经确认）。
> 红线（沿用项目约定）：真实录音 mic_dump* / real_pilot / real_quota 只删冒烟批，评测集永不删；
> `s3_mixed` 为 fp32 继承起点、`s5_mixed` 为现行部署包，均不动。

---

## 2026-12-22 19:48 · 两侧数据盘点（只读，未删除任何数据）

**执行内容**（全部为只读命令）：

1. 本地 PowerShell：逐目录统计 `wizlight_one_data` 顶层、`pipeline/build` 全部子目录、
   `pipeline/9jmf7ln0`、`torchinductor_dream`、`.screenshots` 及 `CosyVoice` 顶层的磁盘占用；
   核对 `data/template*.csv`、`s1_tts` 构成与 wav 数量、冒烟目录内容；`git status / log`。
2. SSH 服务器（连接参数见本地留档，不入库）：`df -h`、`du` 盘点 `/workspace/*`、
   仓库顶层、`pipeline/build/*`、`tts_gen/*`、`/tmp/*`、`/root/.cache/*`；
   核对 `s1_tts/labels.csv` 指向、fast 目录与 s1_tts 的 wav 数量对应、
   modelscope/whisper 缓存内容、`/tmp/wiz_backup_*` 内容、`git status / log`。

**关键核实结论**：

- 服务器磁盘 48G/79G（余 28G），12-22 早些时候的清理（见 `pilot_real_fusion.md` §8.6）已生效。
- 本地与服务器 git HEAD 一致（`59fbead`）；服务器未跟踪：`build/`、`pipeline/cosyvoice_texts.csv`；
  本地未跟踪：`docs/remote_server_context.md`。
- `s1_tts`（服务器 1.4G，16306 条 16k wav）自包含，标签 `audio_path` 全部指向自身 `wav/`；
  `tts_gen/wav_cosyvoice3_fast`（2.8G，16306 条 24k 原始）与其一一对应，属已被导入的上游中间产物。
- **本地 `s1_tts/wav` 仅 8930/16306 条，不是完整备份**，不能当作服务器合成源的镜像，保留勿删。
- `data/template.csv`（235KB）/ `template_v2.csv`（1.19MB）完好，此前列表显示"1 字节"为表格列宽截断，非异常。
- `/root/.cache/modelscope`（1.1G）是 VAD/Paraformer/wetext 运行时模型，与 `pretrained_models` 不重复，删后下次 TTS/ASR 需重新下载。
- `/root/.cache/whisper`：tiny 75M / base 145M / small 484M，12-21 ASR 审计刚用过。

**清理候选清单（均未执行删除，待确认）**：

服务器（合计约 4.8G + 零碎 ~100M）：

| 路径 | 大小 | 性质 | 建议 |
| --- | --- | --- | --- |
| `tts_gen/wav_cosyvoice3_fast/` | 2.8G | 24k 原始 TTS，已导入 s1_tts | 可删；代价：日后重导入/改采样率需重跑 TTS |
| `pipeline/build/s2_oc/` | 1.9G | R3 失败跑数据集 | 可删（oc_only 标签一条命令重建）；若近期做 R3 诊断则先留 |
| `/root/.cache/pip` | 90M | pip 下载缓存 | 可删，无风险 |
| `/tmp` 12-16 调试脚本约 20 个 + `handoff.tar.gz`(6.1M) + `wiz_backup_1797932817/` + `t.bin`/`576.patch`/`s6_40.csv`/chk 日志 | ~6.5M | 消融期临时脚本/已消费交接包/文档备份（原件在仓库） | 可删 |
| `pipeline/build/` 旧消融预测：`synth_test_pred_{v576,v576_s43,global,cap}.csv`、`mic_dump3_pred_*` 各变体（保留现行 `pilot_eval.json`）、`mic_dump2_new_pred_*`、`d2_*_t3.json`、`mic_dump3_tta3.json` | ~5M | 12-16 测试对比数据 | 可删（本地 build 有部分同名副本） |
| `pipeline/build/` 旧日志：`build_global.log`、`train_global.log`、`train_cap.log`、`train_s7.log`、`global_pipeline.log` | ~40K | 已删消融跑的日志 | 可删 |
| 仓库根 `build/s4_bucket/` | 268K | 早期 s4 误落根目录的产物 | 可删 |
| `pipeline/cosyvoice_texts.csv`、`/workspace/dm.py` | 36K | 历史文本导出/散落脚本 | 可删 |
| `/root/.cache/whisper/{tiny,base}.pt` | 211M | ASR 审计若定用 small 则冗余 | 可选 |

服务器保留：`s1_tts`、`s2_base`、`s2_mixed_real`（set_mode 回归复核要用）、
`s3_base/s3_mixed/s3_oc`（oc 留作失败诊断）、`s5_mixed`、`s4_mixed_*` 对照指标、
`real_quota/mixed_quota/oc_only/real_pilot/mic_dump*`、本轮 pilot 日志、
`pretrained_models/py310/tool`、modelscope 缓存。

本地（合计约 600M）：

| 路径（相对仓库根） | 大小 | 性质 | 建议 |
| --- | --- | --- | --- |
| `pipeline/build/s2_dataset/` | 335M | 旧 390 帧数据集，已被 576 帧 pilot 取代 | 可删 |
| `pipeline/build/_verify/` | 83M | 11-12 冒烟验证 | 可删 |
| `pipeline/build/_s2_smoke_ch/` | 77M | 12-11 冒烟数据集 | 可删 |
| `pipeline/build/s5_deploy/` | 37M | 12-3 旧部署包，被 s5_mixed 取代 | 可删 |
| `pipeline/build/_v2_smoke/` | 27M | 11-28 冒烟 | 可删 |
| `pipeline/build/_tta/`、`_quant_trim/`、`_quant_ablate/` | 28M | TTA/量化消融中间件 | 可删 |
| `pipeline/build/_unit_tmp/`、`dump_test/`、`mic_dump_smoke/`、`_s3_check/`、`_s4_*_check/`、`_s4_int8_sweep/` | ~7M | 单测/冒烟临时件（mic_dump_smoke 为冒烟录音，非评测批） | 可删 |
| `pipeline/build/s4_pc*/`、`s4_fp32_1677/`、`s4_ctrl_int8*/`、`s5_ctrl/` | ~2.5M | 旧量化对比 | 可删 |
| `pipeline/build/` 散落 `_*.json/_*.sh/_diag.py` 及 check_/probe_/test_/smoke_/ab_/ensemble 一次性脚本 | ~1.5M | 调试残留 | 可删（脚本如需留档可先归档） |
| `pipeline/9jmf7ln0/`、`torchinductor_dream/`（根+pipeline）、`s1_tts/.ipynb_checkpoints/` | ~1.3M | 空目录/编译缓存/notebook 缓存 | 可删 |

本地保留：`s1_tts`（**不完整副本，勿删**）、`s3_mixed/s5_mixed/s4_mixed_*`（现行）、
`real_quota/real_pilot/mic_dump2/mic_dump2_new/mic_dump3`（真实录音红线）、
旧消融检查点 `s3_baseline_ctrl/s3_d1/s3_d2/s3_sa/s3_train*/` 与 `mixed/`、`s2_baseline_ctrl/`
（服务器已删后的**唯一存档**，合计 <15M，建议留档或压缩归档）、
`.venv/tool/data/docs/text_gen/tts_gen`。CosyVoice 本地仓库无中间数据，无需清理。

**产生的变化**：仅新建本文件 `docs/operations_log.md`；两侧数据零改动。

**回滚方式**：删除本文件即可（无其他变化）。

---

## 2026-12-22 19:53 · 本地清理（删除，用户已确认"本地候选全部删除"）

**执行内容**：PowerShell `Remove-Item -Recurse -Force`，按上一条盘点确认的本地候选清单逐项删除，
每项删除前记录实际大小、删除后 `Test-Path` 复核；共 25 个目录 + 22 个散落调试文件，47/47 成功。
**服务器侧本次未做任何改动。**

**删除明细**（相对仓库根，大小为删除前实测）：

| 路径 | 大小 |
| --- | --- |
| `pipeline/build/s2_dataset/` | 335.15 MB |
| `pipeline/build/_verify/` | 83.05 MB |
| `pipeline/build/_s2_smoke_ch/` | 76.73 MB |
| `pipeline/build/s5_deploy/` | 36.61 MB |
| `pipeline/build/_v2_smoke/` | 27.31 MB |
| `pipeline/build/_tta/` | 14.34 MB |
| `pipeline/build/_quant_trim/` | 12.63 MB |
| `pipeline/build/_unit_tmp/` | 5.69 MB |
| `pipeline/build/mic_dump_smoke/` | 1.48 MB |
| `pipeline/build/s1_tts/.ipynb_checkpoints/` | 1.33 MB |
| `pipeline/build/s5_ctrl/` | 0.94 MB |
| `pipeline/build/_quant_ablate/` | 0.92 MB |
| `pipeline/build/s4_pc/` | 0.62 MB |
| `pipeline/build/s4_ctrl_int8/`、`s4_ctrl_int8_sweep/` | 各 0.28 MB |
| `pipeline/build/s4_pc_fp32/` | 0.24 MB |
| `pipeline/build/s4_fp32_1677/` | 0.21 MB |
| `pipeline/build/dump_test/` | 0.06 MB |
| `pipeline/build/_s4_fp32_check/`、`_s4_int8_check/`、`_s4_int8_sweep/` | 各 0.04 MB |
| `pipeline/build/_s3_check/`、`pipeline/9jmf7ln0/`、`torchinductor_dream/`（根）、`pipeline/torchinductor_dream/` | 空目录 |
| `pipeline/build/` 散落文件 22 个：`_diag.py`、`_meta.sh`、`_meta2.sh`、`_npy.sh`、`_survey.sh`、`_s6_check.json`、`_mic_dump3_pred_oldmodel.json`、`_mic_fp32.json`、`_mic_int8.json`、`_mic_torch_tta3.json`、`_tta3_check.json`（各 ~0.15 MB）、`ab_domain.py`、`check_align.py`、`check_audio.py`、`check_resample.py`、`check_seg.py`、`ensemble3.py`、`probe_channels.py`、`probe_format.py`、`smoke_dump.py`、`test_capture_once.py`、`test_raw_level.py` | 合计 ~0.8 MB |

**合计释放：598.7 MB**；`pipeline/` 占用 901.2 MB → **302.5 MB**。

**删除后核验（全部通过）**：

- 保护项存在性 17/17 True：`s1_tts`、`real_quota`、`real_pilot`、`mic_dump2/2_new/3`、
  `s3_base/s3_mixed/s5_mixed/s4_mixed_int8`、旧消融唯一存档 `mixed/`、`s2_baseline_ctrl/`、
  `s3_train/`、`s3_train_mixed/`、`s3_train_v576/`、`data/template.csv`、`template_v2.csv`；
- 本地 `s1_tts/wav` 数量删除前后一致：**8930 条**，未受影响。

**产生的变化**：仅上述 47 项被删除；本日志追加本条记录。其余文件零改动。

**回滚方式**：未做备份（均为可再生的冒烟/旧版中间产物，git 不跟踪 build/）。
如需重建：`s2_dataset` 需检出旧 390 帧配置后跑 `s2_build_dataset.py`；
`s5_deploy` 可由保留的旧检查点（`s3_train/` 等）经 s5 重新导出；
冒烟目录可由对应脚本重跑生成。旧消融检查点唯一存档已保留，不受影响。

**遗留**：本地 `pipeline/build/` 下 `d2_*_t3.json`、`mic_dump3_pred_*` 变体等消融预测副本
不在本次确认清单内，已保留；服务器候选清单（~4.8G）仍待确认。

---

## 2026-12-23 · 融合训练阶段结果归档（写入，仅日志/文档留档，未改模型与数据）

**执行内容**：把本地 CPU 在固定 20 段真实评测（`real_eval.csv`，conditions=ABC，永不进训练/校准）
上的 4 组后端 × TTA1/3 复测结果归档；逐条明细与归因见 `docs/pilot_real_fusion.md` §8.8，本条为阶段索引。

**阶段结果**（阈值 0.55，n=20，开灯 10 / 关灯 10）：

| 模型（后端） | TTA | joint | room | action | param | 拒识率 | e2e |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base（torch fp32） | 1 | 0.450 | 0.550 | 0.800 | 0.900 | 0.750 | 0.150 |
| mixed（torch fp32） | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 |
| mixed（torch fp32） | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 |
| mixed（ncnn fp32 图） | 1/3 | 与 torch 逐项一致 | — | — | — | — | — |
| mixed（ncnn int8 部署包） | 1 | 0.500 | 0.550 | 0.900 | 1.000 | 0.450 | 0.400 |
| mixed（ncnn int8 部署包） | 3 | 0.650 | 0.700 | 0.950 | 1.000 | 0.500 | 0.500 |

**关键判断**：

- 融合训练真实域增益在本地完整复现（e2e 15% → 55%，TTA1）；fp32 同步无损，pnnx 转换在真实音频上再次确认无损。
- int8 量化真实域掉点放大：TTA1 joint −20pt / e2e −15pt / room −20pt（合成 test 仅 −8.2 / −11.0pt），掉点几乎全部来自 room 头；param 全对、action 仅错 1 条。
- 房间混淆模式（按混淆矩阵复核）：**次卧是强吸引类**，自身 4/4 全对，错误多流入次卧（主卧/餐厅/走廊 → 次卧）；主卧/次卧仅首音节 zhǔ/cì 不同、共享尾字 wò；客厅/餐厅共享尾字 tīng。
- 误执行风险（三头 argmax 错但过阈值会真开错灯）：fp32 TTA1 3/20（Q001/Q007/Q049，全错房间），int8 TTA1 3/20（Q001/Q019/Q046），int8 TTA3 0/20（代价是拒识率升到 50%）。
- 稳定硬样本：Q007（客厅→走廊/次卧/餐厅）、Q058（"把次卧的灯关闭"→开灯，各模型各档均错），待抽听核对发音/标签对齐。

**产物留档**：

- `pipeline/build/real_quota/pilot_eval_local_20261223.json`（fp32 对照）、
  `pilot_eval_int8_20261223.json`（ncnn fp32/int8）；
- 明细与归因：`docs/pilot_real_fusion.md` §8.8；int8 复跑目录 `pipeline/build/_eval_real_int8/`（可复跑）。

**遗留 / 待决**：

- 房间头改进方案（独立房间分类模型 / 纯房间语料 / 其他）评估见本轮对话结论；
- **部署形态已拍板（2026-12-23）**：全屋仅一块板子，必须靠语音区分五个房间并路由到对应房间的灯，**房间头必须保留、不可写死或摘除**；房间识别是本项目核心待解问题。
- set_mode 合成域 −5.5pt 回归红线仍在；真实数据单说话人、8 段/房间，扩录多说话人 + 其余三类真实语音复核尚未执行；
- 口径红线：n=20、单说话人，±15–20pt 噪声，几个点的差异不作数。

**产生的变化**：仅追加本条日志记录；模型、标签、音频、产物零改动。

**回滚方式**：删除本段日志即可；无其他可回滚项。

---

## 2026-12-23 晚 · OC-only 继承微调探索（s3_oc_a）与缺类根因定位（写入，仅训练/评测与文档留档）

**优化原因 / 目的**：

1. 验证「只保留开灯/关灯 TTS、剔除调亮度/切模式」能否提升开/关真实域表现；
2. 规避上次 R3（`s3_oc` 从头训）动作头塌缩（train act_acc=0、早停 epoch3，根因当时未定位）；
3. 前提：全屋仅一块板、必须语音区分 5 个房间，**房间头保留**。

**方法**（路线 A：继承微调，受控对照）：

- 继承起点 `s3_mixed/best_model.pth`（best epoch34，合成 val joint_valid 0.8628）；
- 数据集复用已锁定划分的 `s2_oc`：合成开/关 6154 + 真实 40（20 开/20 关，`esp32_human`，×10 加权），frame CMVN、576 帧、aug2、neg 845、seed42；
- 命令：`s3_train.py --data-dir build/s2_oc --out build/s3_oc_a --precise-bn --eval-drop-truncated --seed 42 --init-from build/s3_mixed/best_model.pth --real-weight 10 --real-backend esp32_human`；
- 训练早停 epoch16，best epoch6，val joint_valid 0.3769。

**合成 OC test（s2_oc/test）**：

| 模型 | room | action | param | joint_valid |
| --- | --- | --- | --- | --- |
| s3_mixed（全动作参照） | 0.970 | 0.940 | 0.940 | 0.881 |
| s3_oc_a（OC 继承微调） | 0.977 | 0.575 | 0.629 | 0.383 |
| s3_oc（R3 从头训） | — | ≈0 | ≈0 | 0（失败） |

**真实评测 `real_eval.csv`（n=20，阈值 0.55）**：

| 模型 | TTA | joint | room | action | param | 拒识率 | e2e | mean_conf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s3_mixed | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 | 0.689 |
| s3_mixed | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 | 0.658 |
| s3_oc_a | 1 | 0.450 | 0.950 | 0.500 | 0.500 | 1.000 | 0.000 | 0.173 |
| s3_oc_a | 3 | 0.450 | 0.950 | 0.500 | 0.500 | 1.000 | 0.000 | 0.174 |
| s3_oc（scratch） | 1 | 0.000 | 0.400 | 0.000 | 0.000 | 1.000 | 0.000 | 0.167 |
| s3_oc（scratch） | 3 | 0.000 | 0.450 | 0.000 | 0.000 | 1.000 | 0.000 | 0.167 |

**R3 根因（前向验证，refined 定位）**：缺类多头从头训——动作类 2/3、参数类 1–5 在 OC 子集无样本，CE 从不压制这些 logits；随机初始化的未见类高位 logits 抢走正样本，只有负样本对应无效类 4/6 被正确召回。room 头五类齐全故正常。继承微调避免完全塌缩，但未见类 logits 残留，仍把 11/20 条关灯漏到调亮度/切模式，动作置信度不足 → 全部拒识。

**结论 / 决策**：

- **OC 裁剪训练在现有「完整多头 + 缺类」架构下不可行**（从头/继承均然）；`s3_oc_a` 不采纳，生产仍用 `s3_mixed` / `s5_mixed`。
- 继承只救回房间头（真实 room argmax 0.750→0.950），没救回动作/参数头；房间头改进应在全动作模型上单独做，不靠裁动作子集。
- 附带数据质量发现：全量合成标签房间/动作不均衡——room0 主卧 6091、room4 次卧 4076、其余约 2040；action3 切模式 6990；合成说话人 5 个（spk_female/male2/male3/male4/male5）。

**产物留档**：`build/real_quota/pilot_eval_oc_a.json`；`build/s3_oc_a/model_meta.json`、`train_log.csv`；明细与 R3 诊断见 `docs/pilot_real_fusion.md` §8.9。

**产生的变化**：服务器新增探索目录 `build/s3_oc_a`（未进入部署包）；本地取回对照 JSON/日志；本条为追加记录。生产模型 `s5_mixed` 未改动。

**回滚方式**：服务器删除 `build/s3_oc_a` 即可；本条日志删除本段。`s3_oc`（R3 失败档）保留作诊断对照。

---

## 2026-12-23 晚 · 房间识别专项探索：③ 合成类别平衡底座 + ② 房间头损失加权 A/B（写入，训练/评测与文档留档）

**背景 / 目的**：生产 `s3_mixed` 真实域主要掉点在房间头（主卧/次卧、客厅/餐厅/走廊互混）。本轮在服务器拆解两个可在合成侧发力的杠杆，受控 A/B：
- ③ 平衡合成房间/动作先验，重建均衡底座；
- ② 在均衡底座上对房间头做损失加权（共享骨干，不裁头、不建第二模型）。
部署前提不变：单板控全屋，房间头保留。

**数据与口径**：
- 现行生产源 `mixed_quota/labels.csv` 16346 条（合成 16306 + 真实 40）。合成 train 房间 主卧 4893 / 客厅 1632 / 餐厅 1662 / 走廊 1648 / 次卧 3248；动作 开灯 2107 / 关灯 2852 / 调亮 2517 / 切模式 5607。
- 新增 `pipeline/s1h_balance_labels.py`：仅对锁定划分 train 的合成行重采样，val/test 与真实行原样保留（同一份卷子）；轴=房间×动作，目标=各组中位数 576/格，模式=多数下采样 + 少数循环复制，seed42。train 合成 13056→11520（丢弃 3965 / 复制 2429）。
- 重建 `s2_balanced`：aug2、neg_ratio 0.12、calib 300、frame CMVN、沿用 `s2_mixed_real` 锁定划分；splits train 43216 / val 1840 / test 1868，0 跳过。train 五有效房间 7621–7785、动作 8808–10062，先验基本拉平。
- s3 新增 `--room-weight`（房间头损失倍率，默认 1.0）。

**三跑对照**（真实评测 `real_eval.csv` n=20，阈值 0.55，TTA1/3）：

| 模型 | 底座 / 三头权重 | TTA | joint | room | action | param | 拒识 | e2e | mean_conf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s3_mixed（参照） | 未均衡 / (1,1,1) | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 | 0.689 |
| s3_mixed（参照） | 未均衡 / (1,1,1) | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 | 0.658 |
| s3_bal（A，③） | 均衡 / (1,1,1) | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.250 | 0.550 | 0.698 |
| s3_bal（A，③） | 均衡 / (1,1,1) | 3 | 0.600 | 0.600 | 1.000 | 1.000 | 0.450 | 0.400 | 0.630 |
| s3_bal_room（B，②） | 均衡 / (1.5,1,1) | 1 | 0.750 | 0.750 | 1.000 | 1.000 | 0.350 | 0.550 | 0.637 |
| s3_bal_room（B，②） | 均衡 / (1.5,1,1) | 3 | 0.750 | 0.750 | 1.000 | 1.000 | 0.400 | 0.550 | 0.618 |

**合成测试集（s2_balanced test / 生产 test 同卷）**：

| 模型 | 权重 | best epoch | room | action | param | joint_valid |
| --- | --- | --- | --- | --- | --- | --- |
| s3_mixed | (1,1,1) | 34 | 0.9698 | 0.9396 | 0.9401 | 0.8810 |
| s3_bal（A） | (1,1,1) | 41 | 0.9731 | 0.9308 | 0.9215 | 0.8666 |
| s3_bal_room（B） | (1.5,1,1) | 26 | 0.9681 | 0.9039 | 0.8358 | 0.7689 |

**结论 / 判断**：

1. **③ 合成类别均衡对真实房间无正收益**：TTA1 room 持平 0.750，TTA3 反而 0.600 < 参照 0.850；合成 joint 0.8666 < 0.881。真实房间错误不是合成先验偏斜造成的。
2. **② 房间头加权 1.5 未抬升真实房间**：room 仍 0.750（TTA1/TTA3 均未超过参照 TTA1）；合成 room 基本持平（0.968 vs 0.973），却明显压低动作/参数（param 0.836 vs 0.922）。真实 TTA1 动作升到 1.000、joint 0.750，但在 n=20 噪声内，不作数。
3. **真实房间瓶颈在数据侧**：每房间仅 8 条真实、单说话人，主卧/次卧近音，客厅/餐厅/走廊互混。合成侧再做均衡或调头权重边际很小；下一杠杆是定向补录真实对立房间对（主卧-次卧、客厅-餐厅、走廊），覆盖多距离/多节奏/多说两遍。
4. **未采纳** `s3_bal` / `s3_bal_room` 进部署；生产仍 `s3_mixed` / `s5_mixed`。探索目录保留作对照。

**产物留档**：`build/balanced_quota/balance_report.json`、`build/s2_balanced/meta.json`；`build/s3_bal/`、`build/s3_bal_room/`（meta/train_log）；真实评测 `build/real_quota/pilot_eval_bal.json`。明细见 `docs/pilot_real_fusion.md` §8.10。

**产生的变化**：新增 `s1h_balance_labels.py`、s3 增加 `--room-weight`；服务器新增 `s2_balanced`、`s3_bal`、`s3_bal_room`、`balanced_quota`（未进部署包）；本条为追加记录。生产模型 `s5_mixed` 未改动。

**回滚方式**：服务器删除上述新增目录即可；代码回退 `s1h_balance_labels.py` 与 `--room-weight` 两处；本条日志删除本段。

**口径红线**：n=20、单说话人，±15–20pt 噪声，几个点的差异不作数；set_mode 合成域回归红线仍在。

---

## 2026-12-23 · 板端固件连续指令接入临时调优（写入，固件 `wizlight_one/main/main.c`，采集阶段临时开关）

**背景 / 目的**：补录采集阶段实测，每条指令识别完后板端回到听指令态偏慢。在 wake_ncnn 链路定位到两处接入节奏等待（不改识别模型、不改准确率）：
- ① 识别后结果灯（红/蓝）固定保持 400ms 才回绿灯；
- ② 唤醒后 5s 命令窗口超时即退回只听唤醒词，停顿久了下一条必须重新喊唤醒词。

**执行内容 / 变化**（固件仓库 `D:\projects\esp-projects\wizlight_one`，兄弟目录，非本仓库代码）：

- 后端核实：12/22 最后构建由 CMakeCache 命令行 `-DVC_VOICE_BACKEND=wake_ncnn` 覆盖 sdkconfig，运行 `voice_wake_ncnn_loop`。
- ① `vc_ncnn_recognize` 结果灯保持 `vTaskDelay(400ms)` → **`150ms`**（`main/main.c:376`）。纯 LED 反馈可见性，不参与识别与控灯。
- ② `VC_WAKE_CMD_WINDOW_MS` 由 `5000` → **`0`**（`main/main.c:450`，0 = 关闭窗口过期）；窗口状态变量、两处窗口刷新、超时回退分支整体用 `#if VC_WAKE_CMD_WINDOW_MS > 0` 编译开关包起。效果：唤醒一次后常驻指令监听态，连续多条免唤醒词，不再因闲置 5s 退回待机。
- 构建：首次重编卡在陈旧归档 `libesp_driver_rmt.a` 段信息解析失败（12/22 残留，与本次改动无关）；定向删除 `build/esp-idf/esp_driver_rmt` 后重编 **`exit=0`**，`build/wizlight_one.bin` 更新（app ≈24%，余 76%）。重新配置日志确认后端为 WakeNet + 自训 ncnn。

**回滚方式**：

- 反馈保持：`main/main.c:376` 的 `150` 改回 `400`。
- 命令窗口：`main/main.c:450` 的 `0` 改回 `5000`，`#if` 包裹的窗口状态/刷新/超时分支自动恢复编译。
- 注意：关闭超时后唤醒即常开监听直到重启，LED 保持绿色、无闲置回待机；正式发布前必须把窗口改回 `5000`。

**口径 / 边界**：本次只去除接入节奏等待，不改变识别准确率；若烧录后连续下一条仍被漏，按串口 `infer_us/frontend_us` 与状态跳转定位端点起句或推理耗时。固件 `build/` 产物不进 git；固件仓库内 `.vscode/settings.json`、`model.ncnn.bin`、`sdkconfig` 及未跟踪 docs/脚本为既有改动，本次未纳入提交。

---

## 2026-12-23 · 板端命令态改为 B 方案：单条即回待机（写入，固件 `wizlight_one/main/main.c`，wake_ncnn 链路）

**背景 / 目的**：上一条临时调优把 `VC_WAKE_CMD_WINDOW_MS=0` 做成唤醒后常驻免唤醒监听，副作用是绿灯常亮、说完命令不回待机。用户明确要求"唤醒词 → 说命令 → 结束 → 等下一次唤醒词"，选定 **B 方案：单条即回待机**（识别完一条立即退出命令态、熄灯，不留免唤醒宽限；下一条必须重新说唤醒词）。

**执行内容 / 变化**（固件仓库 `D:\projects\esp-projects\wizlight_one`，仅 `main/main.c` 的 `voice_wake_ncnn_loop`）：

- 识别块（`utt_n>0`）内：删掉"识别完刷新命令窗口、允许连续第二条"的逻辑；改为立即 `cmd_mode = false` + `led_off()` + `rec_capture_finish()`，并复位端点。
- `VC_WAKE_CMD_WINDOW_MS` 恢复为 **5000**，语义降级为**兜底定时器**：只在"唤醒后一直不说命令"时触发超时回待机（熄灯 + 收段），防止误唤醒后绿灯挂死；不再作为命令间免唤醒宽限。常量置 0 会关闭该兜底（不推荐）。
- 日志措辞同步：唤醒进入 "enter command state"；兜底 "No command within fallback; back to wake word."。
- 保留上一条 ① 的结果灯 150ms 短闪（红/蓝反馈后由循环内 `led_off()` 覆盖回熄），纯 LED 可见性，不参与识别控灯。
- 构建：增量编译 **`exit=0`**，`wizlight_one.bin` 0x1f1cd0（app ≈24%，余 76%）。烧录 **COM7**（ESP32-S3，VID_303A/PID_1001，USB-Serial/JTAG）**`exit=0`**，bootloader / 分区表 / srmodels / app 四镜像哈希校验通过，硬复位完成。

**回滚方式**：

- 回到基线"命令后留 5s 免唤醒宽限"（A 方案）：识别块内去掉立即回待机三句，恢复 `#if>0` 的窗口刷新；兜底分支保留即可。
- 调短无命令兜底：改 `main/main.c` 顶部 `VC_WAKE_CMD_WINDOW_MS` 数值（当前 5000ms）。
- 注意 `vc_ncnn_recognize` 末尾会回一次绿灯，B 路径靠循环内 `led_off()` 覆盖；若改识别侧函数需同步核对灯态。

**口径 / 边界**：纯状态机 / LED / 收段时序调整，不改识别模型、不改准确率；评测集 `real_eval.csv` 未受影响。固件 `build/` 产物不进 git；固件仓库内 `.vscode/settings.json`、`model.ncnn.bin`、`sdkconfig` 及未跟踪 docs/脚本为既有改动，本次提交只含 `main/main.c`。

---

## 2026-12-23 11:35–11:45 · 真实域误差解剖：弃权规则证伪 + 说话人/评测口径核查（只读，未改任何模型与数据）

**原因**：需要判断"每词独立概率 / 逐帧 KWS"是否值得改架构。改架构前先确认现有误执行到底是
"摇摆错"（阈值/弃权可救）还是"笃定错"（只能靠数据救）。

**过程**（全部只读，服务器执行）：

1. 用 `s6_infer.py --format json` 导出 `s3_mixed` / `s3_base` 在 `real_eval`(20) 与
   `mic_dump3`(60) 上的**完整三头概率向量**（`pipeline/build/real_quota/probs_*.json`、
   `pipeline/build/mic_dump3_probs_mixed_tta*.json`）。
2. 重放 11 组解码规则：每头 margin（0.10–0.25）、三头取最小 margin、双房间同时高则弃权
   （dual_room 0.30–0.40）。
3. room 阈值扫描 0.55→0.95；房间混淆矩阵；按 distance / rhythm 分组。
4. 用自相关基频估计核验 `real_quota` 的 S1/S2/S3 是否真是三个人；核对评测集与训练集文本重叠。

**结论**：

- **误执行是笃定错，margin 规则零收益**。7–9 条误执行的 room top1−top2 margin 落在
  +0.255 ~ +0.917；对/错平均 margin 0.780 / 0.643。11 组规则里最好的一组也只拦下 1 条。
- **抬 room 阈值是纯交易不是修复**：`mic_dump3` 阈值 0.80 时误执行 9→3，正确执行同时 32→24；
  `real_eval` 阈值 0.70 时误执行 3→1、正确执行 11→10。
- **错误结构**：`mic_dump3` 餐厅 recall 仅 3/9；走廊自身 9/9 全对却吞掉 7/12 的房间错；
  近场 room 错 1/10，**远场+停顿错 4/10**——信道/距离是主因。
- **参数头不是短板**：`mic_dump3` 三头 argmax room 0.759 / action 0.907 / param 0.907。
- **S1/S2/S3 是同一人**：基频中位 140.4 / 142.6 / 142.2 Hz，区间完全重叠；
  真实域零说话人多样性，换人泛化从未被测过。
- **评测集有轻度污染**：`real_eval.csv` 20 条中 5 条与 40 条真实训练行同文本不同遍，
  现有 55%/65% 的数偏乐观。

**产物留档**：`pipeline/build/eval_report/{real_eval,mic_dump3}.{md,json}`；
新脚本 `pipeline/s8_eval_report.py`（见下一条）。

**回滚方式**：删除上述 probs JSON 与 `eval_report/` 即可，全部可由 `s6_infer` + 本条命令重建；
本条日志删除本段。**未改动任何模型、数据集或评测集。**

**口径红线**：n=20/60、单说话人，±10–15pt；本条只用于判定误差形态，不用于模型选型。

---

## 2026-12-23 11:45 · 新增技能8 评估口径与技能9 采集配额（写入，commit `bda20fd`）

**原因**：`eval_pilot.py` 只报 joint / e2e / 拒识率，缺"误执行率、分组归因、阈值扫描、margin"，
看不出"静默开错房间"，也定位不到错在远场还是某个词；同时真实数据采集需要可并行、可留出的配额清单。

**执行内容**：

- 新增 `pipeline/s8_eval_report.py`：吃 `s6_infer --format json` 的 probs JSON + 真值 CSV
  （或 `--dump-dir` 读 `utt_*.json`），一次输出误执行率、分组表、房间混淆、room 阈值扫描、
  每条误执行的房间 top2 与 margin。
- 新增 `pipeline/s9_record_quota.py`：按「一个会话 = 说话人 × 距离 × 底噪」切文件生成录音配额，
  训练 S1–S3（近安静/远安静/远带底噪，句式 0/1），评测 S1–S3 补句式 2（措辞留出）、
  S4 整人留出（换人留出）；同句式并行套 5 个房间，房间词是唯一变量。
- `pipeline/README.md` 补 s7/s8/s9 目录项、技能表与用法小节。
- 生成实例：945 句 / 14 会话，`pipeline/build/record_quota/`（`quota.csv`、`sessions/*.txt`、`summary.json`）。

**回滚方式**：`git revert bda20fd` 即回到无 s8/s9、README 未改的状态；生成物删 `pipeline/build/record_quota/` 与
`pipeline/build/eval_report/`（均可一条命令重建）。未触碰 `s3_mixed` / `s5_mixed`。

**口径红线**：配额生成的 split 已定死，录音时**不要再用** `s1c_record_real.py --repeat/--eval-ratio`，
否则会打乱留出；评测集必须与 `labels.csv` 分目录存放。

---

## 2026-12-23 11:50–12:10 · 独立 sigmoid 关键词头对照实验（写入，新增 `s10_keyword_ablation.py`）

**原因**：提出"用 onnx-wakeword 在线训练拿基线，验证每帧独立概率是否真的更好"，判据是
「若它的房间混淆与误触发明显更低 → 范式问题；若差不多 → 数据/域差」。
在线平台（voicute.com）需账号登录与网页上传，服务器只有命令行，无法执行；更重要的是
用它的模型会**同时改动训练语料与输出范式两个变量**，结果无法归因。故改为受控等价实验。

**过程**：

1. 新增 `pipeline/s10_keyword_ablation.py`：同一份 `s2_mixed_real`、同一 `features.extract_input`
   前端（frame CMVN / 576 帧）、同一 DS-CNN 骨干（stem + 3×DSConvBlock + mean_energy，38,796 参数），
   **只把三个互斥 softmax 头换成 12 个独立 sigmoid 关键词头**（5 房间 + 打开/关闭/调亮/调暗 + 夜灯/日灯/暖光），
   BCE 多标签训练；命中词按 `slots.VALID_BIND` 组合回三元组。
2. 两版配置：v1 带 pos_weight（正负比补偿，上限 10）+ plateau 调度；v2 去掉 pos_weight、
   恒定 lr 5e-4、每轮 precise-BN（更接近 `s3_mixed` 配方）。
3. 服务器 RTX 3080 Ti，各 40 epoch；用 `s8_eval_report.py` 在同一批真实音频上评估。

**结论**（合成 test n≈1821；真实阈值 0.55）：

| 配置 | 合成 room / joint | real_eval 正/误/拒 | mic_dump3 正/误/拒 | mic_dump3 room |
| --- | --- | --- | --- | --- |
| `s3_mixed`（softmax） | 0.970 / 0.881 | 11 / 3 / 6 | 32 / 9 / 19 | 0.759 |
| 独立 sigmoid v1 | 0.619 / 0.235 | 6 / 8 / 6 | 32 / 23 / 5 | 0.852 |
| 独立 sigmoid v2 | 0.856 / 0.800 | 8 / 8 / 4 | 34 / 19 / 7 | 0.704 |

- **正确执行几乎不变**（32 / 32 / 34），换范式不改变能认对的部分。
- **拒识率 30% → 8–12%，误执行 15% → 32–38%**：独立 sigmoid 让每个词都能各自过阈值，
  原来被 softmax 压下去的候选全部放行，系统变成"来者不拒"，静默误执行翻倍——
  与"每词独立阈值能弃权"的直觉相反。
- **房间混淆结构不变**：餐厅仍 3–4/9，仍被吸到客厅/走廊；客厅仍被吸到走廊。
- softmax 的"恰好一个房间"先验在**合成**上价值极大（room 0.970 vs 0.856），
  但这份合成优势到真实域一文不值，再次印证"合成不预测真实"。
- **判定：落在"它也不行"一侧——问题在数据/域差，不在范式。**

**限制**：做的是整句多标签，不是逐帧；逐帧主要改延迟与弃权时机，不改变"餐厅 vs 客厅"的
频谱可辨识性（本次测到的错是笃定错，逐帧不会把笃定错变摇摆错）。n=20/60、单说话人；
v1 明显欠训练，v2 才是公平版，v1 保留只为说明结论不是调参偶然。

**产物留档**：`pipeline/build/s10_kws/`（v1）、`pipeline/build/s10_kws2/`（v2），各含
`best_keyword.pth`、`metrics.json`、`probs_{real_eval,mic_dump3}.json`、`{real_eval,mic_dump3}.md`；
脚本 `pipeline/s10_keyword_ablation.py`（未提交，untracked）。

**回滚方式**：删除 `pipeline/build/s10_kws*` 两个目录与 `s10_keyword_ablation.py` 即可；
本条实验未改动 `s2_mixed_real`、`s3_mixed`、`s5_mixed` 与任何评测集。

**下一步指向**：唯一杠杆回到真实数据——按 `pipeline/build/record_quota/` 的配额扩录
（多说话人 + 远场 + 房间最小对立），并保持机制式评测集独立。

---

## 2026-12-23 晚 · 真人扩录并入与全参数混合训练（冻结/分层开关已就绪，本轮未启用对照）

**原因/背景**：

- 新录板端 142 条（5 房间 × 开/关，单人 S1，近/远），连同旧批 esp32 配额 40、mic_pc pilot 28，本轮并入真人混合；mic_pc 7 条评测、esp32 20 条评测仍固定留出，不进训练。
- 真人侧缺类：无调亮/调暗/切模式，次卧等样本量偏薄；若在合成底座上用小批真人做全参数微调，骨干声学先验易被冲掉、并在稀疏类别上过拟合。故需要「冻结骨干只训头」与「骨干低 lr / 头高 lr」两种微调档位，而不是只有全参数一种。
- 方案 A：新批 142 条全部进训练池 AC（本轮只看开/关灯真实域效果，不再按句留评测）；标签以文件夹名派生房间/动作，丢弃固件 pre_label（已验证噪声大，同文件夹房间/动作串扰）。

**改造**：

1. `s1f_import_wizlight_clips.py`：本批可能无 ABC 评测行，空 `real_eval.csv` 跳过写入（原 `write_csv` 拒空报错）；其余导入/校验契约不变。
2. `s1d_merge_labels.py`：`--real` 由单路扩为多路（`nargs="+"`），各路按自身目录解析 wav、按路径去重；兼容旧默认单路 mic_pilot。
3. `s3_train.py`：
   - `--freeze-backbone`：冻结 stem/blocks/embed，只训 `head_room/head_action/head_param` 三头；
   - `--head-lr` / `--backbone-lr`：分层参数组学习率（0=沿用 `--lr`）；warmup 按各组基线分别线性升温，梯度裁剪只过可训练参数；
   - 微调档位、头/骨干 lr、可训练参数数写入 `model_meta.json`。
   - 分组核验：三头 2322 参数 / 骨干 37248 参数（合计 39570）。

**结果**（服务器 RTX 3080 Ti，产物 `pipeline/build/s3_mixed_new/`；本轮为全参数混合，未启用冻结/分层）：

- 数据合并：合成 cosyvoice3 16306 + esp32 真人 182（旧配额 40 + 新批 142）+ mic_pc 28 = 16516，去重/跳过 0；s2 划分 train 48643 / val 1853 / test 1928，校准集 300，frame CMVN，aug2。
- 训练配方：60 epoch、bs64、lr 5e-4、wd 1e-4、seed42、precise-BN、eval-drop-truncated、esp32_human 真人行 ×10 加权；全参数 39570，最佳 epoch 51。合成测试集 joint 88.48%、有效指令全对 86.86%（room 95.4 / action 94.4 / param 93.4）；旧 `s3_mixed` 测试有效 88.10%，同档持平。
- 真人域 held-out · esp32 板端 20 条（旧配额固定留出，阈值 0.55）：

  | 版本 | 正确执行 | 误执行 | 拒识 | room argmax | joint argmax |
  | --- | --- | --- | --- | --- | --- |
  | 旧 s3_mixed tta3 | 13 (65.0%) | 1 (5.0%) | 6 (30.0%) | 85.0% | 80.0% |
  | 新模型 tta1 | 13 (65.0%) | 1 (5.0%) | 6 (30.0%) | 80.0% | 80.0% |
  | 新模型 tta3 | **15 (75.0%)** | **0 (0.0%)** | 5 (25.0%) | **90.0%** | **90.0%** |

- 真人域 held-out · mic_pc 7 条（real_pilot 固定留出，其中 6 条为调暗/切模式缺类）：旧 1/7、误 0、拒 6；新 2/7、误 0、拒 5，room argmax 100%，action/param 42.9%（缺类所致，不代表开/关灯）。
- 残留问题：餐厅 2/4 与主卧/客厅混淆；5 条拒识均为 low_room_conf，集中在远场 2-3m 与停顿 0.5s；调亮/调暗/切模式真人缺类，动作、参数头偏弱。
- 结论：开/关灯真实域较旧版改善（正确 65%→75%，误执行 1→0，开关类动作头 100%）；是否补录调亮/暗/切模式、远场停顿样本，待看板端实测后再定。冻结骨干/分层 lr 开关已在代码与 meta 中就绪，下一轮继承微调可直接 `--init-from` + `--freeze-backbone` 或 `--backbone-lr/--head-lr` 对照。

**限制**：真人单说话人、仅开/关灯；冻结骨干时骨干 BN 统计不在训练期滑动更新，`precise-BN` 仍会用训练集重算；int8 校准需在新数据集上重做。

**回滚**：三处均为新增开关/兼容参数，默认行为不变（不传新参数即与原全参数训练一致）；撤销改动 `git revert` 对应提交即可。

---

## 2026-12-23 晚 · 两阶段继承微调（s3_base + 真人210 + 合成回放1500）对照

**方案**：

- 起点 `s3_base`（纯合成底座，测试有效 0.916）；微调池 = 真人 210（esp32 182 + mic_pc 28）+ 合成回放 1500（`s1e_replay_subset` 按房间×动作每单元 ≤75 均衡抽样）；s2_ft 划分 train 5163 / val 184 / test 182。
- 分层 lr：骨干 1e-4、三头 5e-4，18 epoch、早停 8，precise-BN、esp32_human ×10 加权；最佳 ep3（ep11 早停），产物 `s3_ft`。
- 新批 142 进微调池；留出仍是旧板端 20 + mic_pc 7。

**结果**（阈值 0.55）：

esp32 板端留出 20 条（tta3）：

| 版本 | 正确执行 | 误执行 | 拒识 | room argmax | joint argmax |
| --- | --- | --- | --- | --- | --- |
| base 纯合成 | 4 (20.0%) | 3 (15.0%) | 13 (65.0%) | 55.0% | 40.0% |
| ft 继承微调 | 11 (55.0%) | 3 (15.0%) | 6 (30.0%) | 70.0% | 65.0% |
| mixed_new 全参数混合 | **15 (75.0%)** | **0 (0.0%)** | 5 (25.0%) | **90.0%** | **90.0%** |

mic_pc 留出 7 条（tta1，6 条调暗/切模式缺类）：base 3/7、误 1、拒 3；ft 2/7、**误 3**、拒 2；mixed_new 2/7、误 0、拒 5。

**结论**：

- 微调相对底座在开关域明显回升（20%→55%），但**未跑赢全参数混合（75%）**；3 条误执行均为客厅→走廊，骨干信道适配不足。
- 缺类（调暗/切模式）ft 出现 3 条误执行（切模式→开灯、调暗→关灯），安全性不如混合版 0 误；回放保住了合成测试集指标（ft test 有效 94.3%），但没补足缺类的真人信号。
- 推断：早停落在 ep3（val 以回放合成为主）+ 骨干 lr 偏低，房间信道特征未充分适配。下一轮可试：① `--freeze-backbone` 只训头对照；② 提高骨干 lr / 放宽早停；③ 以混合模型而非纯合成底座做起点。
- 开关类专项（`s8b_switch_report`，real_quota 20 条全为开/关，tta3）：ft 相对底座——动作头 80.0%→95.0%、联合 argmax 40.0%→65.0%、正确执行 20.0%→55.0%；关灯正确 1→5、开灯 3→6。瓶颈在房间头（ft 70.0% vs mixed_new 90.0%），动作头已近饱和；mixed_new 开关联合 90.0%、误执行 0，仍为最优。
- 冻结骨干/分层 lr 开关、回放抽样脚本已入库；当前开关域最优仍是 `mixed_new`。

**限制**：微调池 val/test 含回放合成，早停偏向合成指标；真人单说话人；int8 校准需在新数据集上重做。

---

## 2026-12-23 方案②：提骨干 lr + 放宽早停微调（s3_ft_b）

**动机**：上一轮 ft 房间头从 ep1 起卡在 0.918/0.923，骨干 lr 1e-4 未推动房间信道特征；best ep3、ep11 早停。按备选②提高骨干学习率并放宽早停/降 lr 耐心。

**配置**（起点 `s3_base`，回放 1500 + 真人 210，esp32_human ×10，precise-bn，eval-drop-truncated，seed42；仅改 3 个旋钮）：

| 项 | s3_ft（旧） | s3_ft_b（本轮） |
| --- | --- | --- |
| 骨干 lr | 1e-4 | **3e-4** |
| 三头 lr | 5e-4 | 5e-4 |
| epochs / 早停耐心 | 18 / 8 | **30 / 14** |
| 降 lr 耐心 sched_patience | 1 | **3** |

训练：best ep5（ep19 早停），val 有效全对 86.88% → **90.62%**；合成/回放 test 联合有效 **0.943**（room .989 / act .961 / par .972），与 ft 持平、高于底座 0.916 与 mixed_new 0.869，**无回退、无遗忘**。

**开关类专项**（real_quota 20 条全为开/关，tta3，阈值 0.55，`s8b_switch_report`）：

| 模型 | 房间头 | 动作头 | 联合 argmax | 正确执行 | 误执行 | 拒识 |
| --- | --- | --- | --- | --- | --- | --- |
| base 纯合成 | 55.0% | 80.0% | 40.0% | 4 (20.0%) | 3 | 13 |
| ft 旧微调 | 70.0% | 95.0% | 65.0% | 11 (55.0%) | 3 | 6 |
| mixed_new 全混合 | 90.0% | 100.0% | 90.0% | 15 (75.0%) | 0 | 5 |
| **ft_b 本轮** | **90.0%** | **100.0%** | **90.0%** | **18 (90.0%)** | **0** | **2** |

按动作：开灯 ft_b 9/0/1（mixed_new 7/0/3）；关灯 ft_b 9/0/1（mixed_new 8/0/2）。

**mic_pc 留出 7 条**（tta1，6 条调暗/切模式缺类）：base 3/误1/拒3；ft 2/误3/拒2；mixed_new 2/误0/拒5；**ft_b 3/误0/拒4**。

**结论**：

- 方案②生效：房间头 70.0%→**90.0%**（追平 mixed_new），开关正确执行 55.0%→**90.0%**，**在开关域反超 mixed_new（75.0%）**；误执行保持 0，拒识 5→2。
- 缺类域同样 0 误执行（优于旧 ft 的 3 误），正确 3/7 与 base 持平、高于 mixed_new 2/7；但缺类动作头仍仅 71.4%，真人缺类信号不足，需后续补录调暗/切模式。
- 当前真人开关域最优为 `s3_ft_b`；部署前仍需在新数据集上重做 int8 校准与板端验收。

**限制**：留出集样本小（开关 20、pilot 7）；val 以回放合成为主，早停仍受合成指标引导；单说话人。

---

## 2026-12-23 s5/s4：s3_ft_b 的 ncnn/int8 量化部署与对拍校验

**原因**：ft_b fp32 在真人开关域最优（正确执行 90%、0 误执行），需走通与旧 mixed 相同的 s5 量化 + s4 对拍链路，确认其可在 ESP32-S3 上以 int8 部署，并量化 int8 掉点幅度。

**方案**：

1. s5：`s3_ft_b/model.pt` → pnnx 转 ncnn fp32（fp16=0，保 fp32 权重供 gen_table 读 scale）；`gen_table` 用 s2_ft 校准集 300 条实测激活范围（p99.99，权重 scale 从 .bin 重算 32bit）；`ncnn2int8` 出 int8 param/bin。
2. s4 对拍（s2_ft test 182 条，剔除满窗，变长按桶）：torch 基准 / ncnn fp32 / ncnn int8 三头 Top-1、联合、端到端与负样本误触发。
3. 真人留出集复跑：quota 20（tta3）、pilot 7（tta1），fp32 与 int8 对照。
4. 通过后同步部署包回本地（build/ 已 gitignore，本地产物）。

**s5 结果**：pnnx / gen_table / ncnn2int8 三步均 ok；int8 bin 缩到 fp32 的 **27%**（真实量化）。

| 项 | 数值 | 预算 | 结论 |
| --- | --- | --- | --- |
| int8 权重 | 41.9 KB（42912 B） | Flash 8 MB | OK |
| ncnn fp32 bin | 153.2 KB（156852 B） | — | — |
| 峰值激活 | 540.0 KB（stem） | — | — |
| PSRAM arena | 432.0 KB | 8 MB | OK |
| MAC/满窗 | 5.71 M（典型 237 帧 2.33 M） | — | — |

blob：in0 → out0(room)/out1(action)/out2(param)。

**s4 test 对拍（182 条）**：

| 版本 | room | action | param | joint | joint_valid | e2e_valid | 误触发 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| torch 基准 | 98.35% | 95.60% | 96.15% | 93.96% | 93.12% | 89.38% | 0.00% |
| ncnn fp32 | 98.35% | 95.60% | 96.15% | 93.96% | 93.12% | 89.38% | 0.00% |
| ncnn int8 | 96.15% | 90.11% | 91.21% | 85.71% | 83.75% | 74.38% | 0.00% |

- ncnn fp32 与 torch 逐位一致，端口转换忠实。
- int8 相对 torch：room −2.20pp、action −5.49pp、param −4.94pp、joint −8.25pp、joint_valid −9.37pp、e2e_valid −15.0pp；负样本误触发仍为 0。
- 对照旧 mixed（1832 条）：torch→int8 joint −7.2pp、e2e_valid −11.0pp、room −3.0pp。ft_b int8 掉点同量级（room 保持更好，action/param 略多掉）。

**真人留出集 int8 对照**：

| 集 | 版本 | 正确执行 | 误执行 | 拒识 |
| --- | --- | --- | --- | --- |
| quota 开关 20（tta3） | ft_b fp32 | 18（90.0%） | 0 | 2 |
| quota 开关 20（tta3） | **ft_b int8** | 15（75.0%） | 1 | 4 |
| quota 开关 20（tta3） | mixed_new | 15（75.0%） | 0 | 5 |
| pilot 7（tta1） | ft_b fp32 | 3（42.9%） | 0 | 4 |
| pilot 7（tta1） | **ft_b int8** | 3（42.9%） | 0 | 4 |

- int8 开关掉点集中在**房间头置信裕度**：4 条动作/参数全对但房间置信 <0.55 被拒识（low_room_conf）；1 条「打开走廊灯」误判为餐厅/开灯（走廊→餐厅），conf 0.581。动作头在 int8 下保持完好。
- pilot 缺类域 int8 与 fp32 一致，0 误触发。

**产物落点**：

- 服务器 `pipeline/build/`：`s3_ft_b`（训练产物）、`s5_ft_b`（部署包 + esp32 组件）、`s4_ft_b_torch / s4_ft_b_fp32 / s4_ft_b_int8`（对拍 metrics/errors/predictions）。
- 本地同名目录已同步；校准原始 bin（`calib/`、`calib_npy/`）未带回，可由 s2_ft/calib_x.npy 重生成。
- 真人概率：`real_quota/probs_ftb_{,int8_}tta3.json`、`real_pilot/probs_ftb_{,int8_}tta1.json`。

**限制与后续**：

- int8 后真人开关正确率从 90% 回落到 75%，与 mixed_new 持平，且出现 1 条误执行；fp32 的真人优势在量化后被部分抵消。
- 若板端验收认为 int8 掉点偏大，可优先：调整激活分位点 / 逐层 `--pct-map`、把真人样本纳入校准集、或回放 fp32 模型上板评估。
- 缺类（调暗/切模式）真人信号仍不足，待补录；上板前须在新数据集上重做校准与板端语音验收。
- 本套 ncnn 转换 / int8 量化 / s4 对拍流程已沉淀为个人 Skill `ncnn-int8-deploy`（含命令手册 `references/runbook.md` 与坑位清单 `references/pitfalls.md`），后续新模型走同一部署链路时直接复用。

---

## 2026-12-24 · 嵌入可分性诊断 + 单人专用口径对齐 + 第一批补录清单（写入，新增诊断/清单脚本与文档，未改模型与数据）

**诊断结论**（`pipeline/diag_embed_separability.py`、`diag_bn_recalib.py`，产物 `build/embed_diag/`）：

- 板端真人 270 条：头 acc 0.722 / 1-NN 上限 0.707（差 0.015），头层未欠拟合；塌缩集中在客厅~餐厅(分离比 0.24)、餐厅~走廊(0.45)、客厅~走廊(0.41)；主卧~次卧 1.24 未塌缩。
- BN 真人重算对照：NN +0.011、头 −0.059，BN 统计偏移非瓶颈。
- 归因：主因为骨干域适配（特征塌缩），非头层、非 BN；详见 `docs/diag_embed_separability_2026-12-24.md`。

**口径变更**：设备确认仅本人 S1 使用，取消陌生说话人采样目标；现有 S2/S3 真人样本保留进训练。历史日志不回改，当前有效方案文档已标注变更日期。

**第一批补录清单**（`pipeline/s11_record_recruit.py`，产物 `build/real_recruit_1/`）：

- 54 句 × 正常/稍慢双语速 = 108 条；train 84 / eval 24（12 句整句留出，同文本两遍不进训练）。
- 优先级：P0 客厅/餐厅/走廊各 28 条，P1 次卧 16 条，P2 主卧 8 条；文本全部来自现有模板，三元组过 `label_triplet` 校验，与现有 96 条真人文本零交集。
- 采集走板端麦链路（s7 `--script --no-infer`），录完按文本反查 quota.csv 回写三标签，backend 标 `esp32_human`；eval 句不进训练。

**后续**：录完并入混合数据集（复用现有真人加权口径），再跑 `diag_embed_separability.py` 复查三类对分离比是否拉开。

---

## 2026-12-24 12:20 · 特征与候选模型调研（只读 + 写入备忘）

**执行内容**：检索手工特征 / 波形端到端 / 自监督冻结特征与 KWS 模型架构对比资料；
回看本项目既有消融 `feature_frontier_ablation.md`、`real_domain_solution.md` 梳理已验证与未试方向。

**变化**：新建 `docs/feature_model_candidates_2026-12-24.md`，分已否决方向、未试前端、
轻量可回端侧模型、PC 上限参照模型四档，并给出固定真人评测集上的验证顺序。未改训练/数据/配置。

**回滚方式**：删除该备忘文件即可。

---

## 2026-12-24 14:40 · 新录 clips 盘点与训练规划（只读 + 写入备忘/脚本）

**执行内容**：扫描 `wizlight_one/data/clips/2026-12-24`，wav 头/json 对账，对照既有真人 CSV
出三元组覆盖矩阵；回读 s1f/s1d/s2 链路确认入库口径。

**变化**：新增 `pipeline/audit_clips_20261224.py`（盘点脚本）、`docs/clips_20261224_plan.md`
（覆盖矩阵 + 缺口 + 训练计划）。未导入音频、未改训练/配置。

**关键结论**：120 条全部可读，16k/16bit/mono，时长 2.21~5.22s，无坏段；标签只能靠文件夹名
反查，台账 CSV 未登记、json.text 为空，入库前须先补台账并核对话术；空白组合为主卧三模式、
次卧夜灯/暖光。

**回滚方式**：删除上述脚本与备忘即可。

---

## 2026-12-24 15:05 · 生成 120 条台账草稿（写入，未导入）

**执行内容**：新增 `pipeline/gen_quota_draft_20261224.py`，按 v2 台账 18 列口径，
从 clips/2026-12-24 文件夹映射三元组、回填草稿话术、seed=42 分层抽 20% eval；
`_check_quota_draft.py` 对账磁盘 wav。

**变化**：产物 `build/real_new2/quota_draft.csv`（120 行，AC 97 / ABC 23）、
`quota_draft_summary.json`。未改动原始 `recording_quota_v2.csv`，未跑 s1f 导入，未动训练数据。

**对账结果**：台账与磁盘 120 条一一对应，无缺/多/重复；8 组绑定全部合法；
room_mask/mode_mask one-hot 正确。

**待人工核对**：① 草稿 text 与实际念诵是否一致（重点「次卧日光」→日灯/日光）；
② rhythm 默认连读、distance 默认远 2-3m；③ eval 23 条分流可调整；核对前不得导入。

**回滚方式**：删除 `build/real_new2/` 与两个脚本即可。

---

## 2026-12-24 15:20 · 次卧日灯同义词口径确认（写入微调）

**执行内容**：用户确认「日灯/日光灯/日光」同义。次卧 18 条标签保持 day/日灯(id=4) 不变，
note 由悬置待核句改为「日光/日光灯 与日灯同义，归日灯」；在线底层与本地 csv 已同步，
生成脚本 `gen_quota_draft_20261224.py` 的 note 一并更新。

**变化**：仅改 18 行 note；text/required_words/标签/分流未动，总 120 行。

**回滚方式**：note 改回旧悬置句即可（无数据改动）。

---

## 2026-12-24 · 真人 train/eval 分流拍板：方案 A（只读核对，台账未改）

**执行内容**：用户在方案 A（23 条冻结留 eval）/ 方案 B（23 条并入微调）之间选定 **方案 A**。
只读核对在线表（token/sheet 见本地留档，不入库）与本地 `quota_draft.csv`：
两边均为 97 条 `AC`（进训练）/ 23 条 `ABC`（冻结真人留出集），编号一一对应，conditions 无差异。

**口径确认**：方案 A/B 都不动既往分流——既往 train 真人（real_new 142 / real_quota 40 / real_pilot 28）照常进训练；
既往 `real_eval` 20+7 条与 `mic_dump*` 板端麦仍冻结，只做无偏评测，不进训练/校准。
已核 `s1d_merge_labels.py`：`--real` 只收 train 表，`real_eval.csv` 默认不并入。

**变化**：无文件改动（方案 A 即台账现状）；临时对账脚本/JSON 已清理。

**回滚方式**：无需回滚。

---

## 2026-12-24 · 新录 120 条板端麦正式导入 real_new2（写入，s1f）

**执行内容**：用户跳过话术逐条核对。`s1f_import_wizlight_clips.py` 先 dry-run 体检（0 跳过 / 0 游离），再正式导入：
- 台账 `pipeline/build/real_new2/quota_draft.csv`，源 `../wizlight_one/data/clips/2026-12-24`（8 子目录）；
- `--actions brighten,darken,switch_mode`，`--backend esp32_human`。

**产物**：`pipeline/build/real_new2/`
- `wav/` 120 条 16k/16bit/mono；`labels.csv` 97（AC 训练）；`real_eval.csv` 23（ABC 冻结，不进训练/校准）；
- 8 个合法三元组：主卧调亮16 / 主卧调暗16 / 客厅调暗15 / 次卧日灯18 / 走廊夜灯6 / 走廊暖光22 / 餐厅夜灯10 / 餐厅调亮17；
- train 分布：0_2_1 13、0_2_2 13、1_2_2 12、2_2_1 14、2_3_3 8、3_3_3 5、3_3_5 18、4_3_4 14；wav 路径抽查无缺失。

**合并口径核对**：本地 s1d dry-run = 合成 8930 + 真人 307（esp32_human 279 + mic_pc 28）= 9237，跳过 0；45 句真人/合成文本撞车，s2 按文本同组划分，不构成泄漏。
**注意**：本地 `s1_tts` 为 8930 条裁剪副本；完整合成 16306 在服务器（`s1_tts/labels.csv` 16307 行）。正式合并/建集/训练在服务器侧做，real_new2 需先上传。

**回滚方式**：删除 `real_new2/wav/`、`labels.csv`、`real_eval.csv`、`import_report.json` 即可；台账草稿 `quota_draft.csv` 保留。

---

## 2026-12-24 · 服务器侧 s1d 合并 + s2 建集 + s3 继承微调（写入产物，训练中）

**执行内容**：本地导入的 `real_new2`（97 train + 23 eval）打包上传服务器；服务器侧重建混合集并建特征集。

- **s1d** `build/mixed_new2/labels.csv`：合成 16306 + 真人 307（esp32_human 279 = real_new142+real_quota40+real_new2 97；mic_pc 28 = real_pilot），0 跳过、0 缺 wav，35 合法三元组；既往 `real_eval` 20+7 与 `real_new2/real_eval` 23 均未并入。
- **s2** `build/s2_mixed_new2/`：继承 `s2_mixed_new/split_texts.csv` 文本划分（旧文本改判 0，新文本 0 句）；train 48892 / val 1880 / test 1928，calib 300，负样本 2265，aug=2；自检全过（形状 [N,1,576,40]、标签范围、finite、参数量 39570）。
- **s3** `build/s3_mixed_new2/`：继承起点 `s3_mixed_new/best_model.pth`（既往真实域最强：quota eval TTA3 0.900）；分层微调 骨干 lr 3e-4 / 头 5e-4，真人 esp32_human ×10 加权，epochs 30，precise-bn、eval-drop-truncated、seed 42；日志 `s3_mixed_new2.log`。

**口径**：合成 val/test 指标仅参考；真实域对照须落在冻结 eval（quota 20 + pilot 7 + new2 23）与 mic_dump 系列。

**回滚方式**：删除 `mixed_new2/`、`s2_mixed_new2/`、`s3_mixed_new2/` 三个产物目录即可；服务器既有 s3/s4/s5 包未改动。

---

## 2026-12-24 晚 · s3_mixed_new2 冻结真人域无偏评测对照（写入 probs/报告，未改模型与数据）

**执行内容**：训练已跑完（best epoch 19，val joint_valid 0.9011，test joint_valid 0.8936；配置见 `s3_mixed_new2/model_meta.json`：init_from `s3_mixed_new/best_model.pth`，head_lr 5e-4 / backbone_lr 3e-4，seed 42，39570 参数）。用 `s6_infer.py` 对五组冻结真人/板端麦出推理（TTA1/TTA3），`s8_eval_report.py` 出并排对照报告；基线 `old_new` 即起点模型 `s3_mixed_new`。

**对照结果**（joint = 三头 argmax 联合命中率；correct/mis/rej 为过 0.55 阈值后正确执行/误执行/拒识；阈值 room/action/param 均 0.55）：

| 冻结集（样本/通道） | 模型 · TTA | joint | room | action | param | correct | mis | rej |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quota 20 · esp32 既往冻结 | old_new · tta1 | 0.800 | 0.800 | 1.000 | 1.000 | 13 | 1 | 6 |
| quota 20 | old_new · tta3 | 0.900 | 0.900 | 1.000 | 1.000 | 15 | 0 | 5 |
| quota 20 | **new2 · tta1** | 0.900 | 0.900 | 1.000 | 1.000 | 14 | 1 | 5 |
| quota 20 | **new2 · tta3** | **0.950** | 0.950 | 1.000 | 1.000 | 15 | 0 | 5 |
| new2 23 · 同批远场/连读 S1（冻结未进训练） | old_new · tta1 | 0.348 | 0.870 | 0.348 | 0.391 | 7 | 4 | 12 |
| new2 23 | old_new · tta3 | 0.391 | 0.957 | 0.391 | 0.435 | 6 | 5 | 12 |
| new2 23 | **new2 · tta1** | 0.652 | 0.826 | 0.739 | 0.696 | 14 | 1 | 8 |
| new2 23 | **new2 · tta3** | **0.696** | 0.957 | 0.739 | 0.739 | 15 | 0 | 8 |
| pilot 7 · mic_pc（样本少，仅参考） | old_new · tta1 | 0.286 | 1.000 | 0.429 | 0.429 | 2 | 0 | 5 |
| pilot 7 | old_new · tta3 | 0.286 | 1.000 | 0.429 | 0.286 | 1 | 2 | 4 |
| pilot 7 | **new2 · tta1** | 0.429 | 1.000 | 0.429 | 0.429 | 2 | 1 | 4 |
| pilot 7 | **new2 · tta3** | 0.429 | 1.000 | 0.429 | 0.571 | 3 | 0 | 4 |
| mic_dump3 54 · 既往板端麦裸录（含 OOD） | mixed · tta1（旧 s3_mixed 基线） | 0.685 | 0.759 | 0.907 | 0.889 | 32 | 9 | 19 |
| mic_dump3 54 | mixed · tta3 | 0.722 | 0.815 | 0.889 | 0.907 | 35 | 7 | 18 |
| mic_dump3 54 | **new2 · tta1** | 0.852 | 0.852 | 1.000 | 1.000 | 37 | 6 | 17 |
| mic_dump3 54 | **new2 · tta3** | **0.852** | 0.870 | 0.982 | 1.000 | 45 | 6 | 9 |
| mic_dump2_new 18 · 板端麦（无既往基线） | new2 · tta1 | 0.889 | 0.944 | 0.944 | 0.944 | 14 | 1 | 5 |
| mic_dump2_new 18 | new2 · tta3 | 0.889 | 0.944 | 0.944 | 0.944 | 14 | 4 | 2 |

**结论与误执行解剖**：

- 既往独立冻结 quota 20：new2 tta3 joint 0.900→0.950，误执行保持 0，无掉点。
- 同批远场/连读 new2 23：动作头 0.391→0.739、参数头 0.435→0.739，误执行 5→0；旧基线主要把"切模式/调亮"误判成"开灯/关灯"，本次补录 + 微调把动作/参数头拉起。
- mic_dump3：joint 0.722→0.852（tta3），动作 0.889→0.982、参数→1.000，拒识 18→9；残留 6 条误执行里 5 条为"餐厅↔客厅"近音房间混淆（动作/参数正确），1–2 条为 OOD 兜底不足。
- 残留错型：① 餐厅/客厅房间混淆；② 少量 OOD 被高置信误执行；③ dump2_new tta3 误执行 1→4（18 条小样本，TTA 几何平均把边界样本推过阈值，需上线前复核）。未见高置信笃定硬错。

**口径注意**：new2 23 与训练 97 同批录制、同说话人同环境，属"同域留出"，比 quota/pilot 更贴近部署，但不是完全独立说话人/环境；pilot 仅 7 条、dump2_new 18 条，数字波动大，仅作参考。合成 val/test 分数不预测真实域。

**产物**（服务器 `pipeline/build/`）：`real_quota/probs_new2_tta1/3.json`、`real_new2/probs_new2_tta1/3.json`（及 `probs_old_new_tta1/3.json` 基线补跑）、`real_pilot/probs_new2_tta1/3.json`（及 `probs_old_new_tta3.json`）、`mic_dump3_probs_new2_tta1/3.json`、`mic_dump2_new_probs_new2_tta1/3.json`；报告 `eval_report/real_quota_new2.*`、`real_new2_eval.*`、`real_pilot_new2.*`、`mic_dump3_new2.*`、`mic_dump2_new_new2.*`。

**回滚方式**：删除上述新增 probs 与 `eval_report/*_new2.*` 即可；`s3_mixed_new2/` 模型与训练数据未在本轮改动。

---

## 2026-12-24 晚 · s5 量化部署产物 + s4 ncnn/int8 对拍校验（写入部署包与验证产物）

**执行内容**：对 `s3_mixed_new2` 在服务器跑 s5 量化链路，再用 s4 对 fp32 ncnn 与 int8 两套做 test 集对拍，并补跑真人冻结集 int8 推理对照。工具链在 `/workspace/tool/`（pnnx `pnnx-20261020-linux/pnnx`；ncnn2int8/ncnn2table `ncnn/build-linux/tools/quantize/`）。

- **s5** `build/s5_mixed_new2/`：pnnx ✓、gen_table ✓（19 blob，激活分位 p99.99，权重 scale 从 .bin 重算，0 层缺 scale）、ncnn2int8 ✓（int8 bin 缩到 ncnn bin 的 27%）。产物 `model.pt/model.ncnn.param/model.ncnn.bin/model_int8.param/model_int8.bin/model.table`，blob `in0/out0/out1/out2`；预算三项全 OK（Flash 51.8KB / PSRAM arena 442KB / SRAM 静态 108.5KB），峰值激活 stem 540KB，MAC 满窗 5.71M / 典型 237 帧 2.33M。
- **s4 对拍**（split=test，剔满窗 38 条，剩 1890 条，变长按 32 帧桶）：

| 后端 | joint | room | action | param | vs Torch joint | 概率差 max |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 ncnn | 0.906 | 0.963 | 0.955 | 0.948 | 0.906（drop 0.0%） | 0.000360 |
| int8 ncnn | 0.737 | 0.870 | 0.895 | 0.851 | 0.906（**drop 17.0%**） | 0.918835 |

- **真人冻结集 int8 对照**（TTA1，阈值 0.55）：

| 冻结集 | Torch joint | int8 joint | joint 差 | room | action | param | mis（torch→int8） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quota 20 | 0.900 | 0.850 | -5.0% | 0.900→0.850 | 1.000→1.000 | 1.000→1.000 | 1→3 |
| new2 23（远场/连读） | 0.652 | **0.304** | **-34.8%** | 0.826→0.435 | 0.739→0.565 | 0.696→0.609 | 1→6 |

**结论**：

- fp32 ncnn 转换与 Torch 几乎逐样本一致（概率差 3.6e-4），**fp32 ncnn 可直接上板验证**。
- **int8 当前不达标**：合成 test 掉 17%，真人远场集 joint 腰斩（-35%），房间头受损最重（0.826→0.435）。参照既往 `ft_b_int8` 在 quota 20 joint 0.95（fp32 0.90，未掉），本次 int8 量化属异常，不是模型本身问题（fp32 真人域良好）。
- 待排查方向（未执行）：校准表激活分位/权重 scale、`mul_0` 等层激活截断（absmax 143 / p 分位 53.6）、逐层混合精度或 fp16 旁路；小模型对 int8 敏感。

**踩坑记录**：

- 服务器 ssh 通道下 `nohup ... &` 后台脚本不存活（会话结束即被杀），批量推理/训练改前台串行；here-string 经 Windows stdin 写入远端 `.sh` 会带 CRLF，bash 读到 `test\r` / `--exclude-truncated\r` 报 unrecognized/invalid choice，须 `sed -i 's/\r$//'` 去回车再执行。
- s5 显式 `--pnnx/--ncnn2int8` 路径分支本轮未生效（find_tool 未命中），把工具目录加入 `PATH` 走 `shutil.which` 后正常；根因未追。

**产物**（服务器 `pipeline/build/`）：`s5_mixed_new2/`（部署包）、`s4_new2_ncnn_fp32/`、`s4_new2_int8/`；真人 int8 probs `real_quota/probs_new2_int8_tta1.json`、`real_new2/probs_new2_int8_tta1.json`；报告 `eval_report/quota_new2_int8.*`、`new2_int8.*`。红线：现行部署包 `s5_mixed` 未改动。

**回滚方式**：删除 `s5_mixed_new2/`、`s4_new2_ncnn_fp32/`、`s4_new2_int8/` 及上述 int8 probs/报告即可；`s3_mixed_new2/` 与既有 s5_mixed 未改动。

---

## 历史记录（回填索引，非本日志执行）

- 2026-12-22 早些时候：服务器旧消融 s3/s4/s5 与陈旧标签目录清理、fp32 继承包与 int8 部署包落地产物，
  见 `docs/pilot_real_fusion.md` §8.6–8.7（删除前均已备份本地 `pipeline/build/`）。
- 2026-12-13：服务器 SSH 免密与环境核验，见 `docs/remote_server_context.md`。