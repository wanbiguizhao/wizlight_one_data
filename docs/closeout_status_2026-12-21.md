# 关闭服务器前状态交接（2026-12-21）

> 用途：本轮工作收尾盘点。记录当前进展、已备份产物、留在服务器上可重建的数据、未决事项。
> 本次关闭方式：**仅停止实例，磁盘保留**；服务器上的 npy/wav/校准数据不回传本地，需要时按本文路径重建。

## 0. 一句话结论

- 代码已全部提交并推送到 GitHub origin；当前最优模型、量化部署包、真人录音集、数据集锁定划分元数据均已在本地备份。
- 服务器上**无在跑训练/评测进程、无后台会话、无未保存的 notebook**；工作区源码与本地已提交版本 MD5 逐文件一致。
- **可以安全关闭服务器**。关机后保留磁盘，下次开机可直接复用服务器上的数据集与旧模型记录。

## 1. 项目目标与当前阶段

离线中文室内灯控语音多分类：16 kHz 单声道语音 → 40 维 Fbank → DS-CNN（`ds_cnn_v2`）→ 房间 / 动作 / 参数三头分类，目标部署到 ESP32-S3（ncnn int8）。

当前所处阶段：
1. 数据合成与真人对照集已建；标签质量已核查闭环。
2. 特征前端受控消融完成，选定 **d1（静态 + 一阶差分 Δ）** 为推荐方向。
3. 基线模型完整 int8 量化链路已跑通并测出掉点与预算；d1 的 2 通道量化链路尚未贯通。
4. 尚未做：d1 端侧前端/量化贯通、扩录真实数据后最终选型、ESP32 上板实测。

## 2. 已闭环的技术结论

### 2.1 标签质量：排除为主要问题
- 真人集结构化核查 + Paraformer-zh ASR 回读：真人 34/35 一致；合成 10% 分层抽样 1628 条仅 3 条边缘冲突、1 条房间串换，无成批错标。
- 结论：**不再做批量标签清洗**。证据见 `pipeline/build/label_quality_audit.md` 与三份 ASR `*_pf.csv`。

### 2.2 真实域偏低的根因：域偏移，非标签/模型能力
- 三重偏移：信道/房间声学、说话人（TTS vs 真人）、语速韵律。
- 合成准确率不预测真实准确率；差距集中在房间头。
- 详见 `docs/real_domain_solution.md`。

### 2.3 前端消融选型：d1（一阶差分 Δ）
同一份受控锁定划分 `s2_baseline_ctrl`、种子 42、同超参，仅改前端：

| 模型 | 前端 | 合成 test joint | pilot28 | mic_dump3 54 |
|---|---|---|---|---|
| ctrl | 静态 40 | 0.857 | 0.536 | 0.463 |
| sa | 静态 + SpecAugment | 0.805 | 0.393 | 0.667 |
| **d1** | **静态 + Δ** | **0.865** | **0.607** | **0.778** |
| d2 | 静态 + Δ + ΔΔ | 0.900 | 0.536 | 0.519 |

- d1 是唯一在两个较大真实卷同时优于基线的变体；增益主要来自房间头（mic_dump3 room 0.574→0.870）。
- d2 合成高但真实不跟随，否决；sa 过强双跌，否决。完整明细见 `docs/feature_frontier_ablation.md`。

### 2.4 int8 量化水平（基线 ctrl，1 通道）
合成 test（1873）：joint 85.69%→79.82%（−5.87 pt），端到端 @0.55 77.43%→65.29%；阈值降到 0.35 后端到端回到 76.0%、误触发 0。
真实域：mic_dump3 joint 0.463→0.444，pilot28 0.536→0.393（动作/参数头被压，房间头持平）。
部署预算全部 OK：int8 权重 42.9 KB Flash、峰值激活 i8 135 KB / f32 540 KB、PSRAM arena 432 KB、SRAM 静态 106 KB、MAC 5.71 M 满窗。

## 3. 本地已备份产物清单

### 3.1 代码与文档（已入库并推送 origin/master）
- 源码/脚本：`pipeline/config.py`、`features.py`、`models.py`、`s3_train.py`、`s1c_record_real.py`、`s1d_merge_labels.py`、`s1e_asr_audit.py`、`slots.py`、`audio_io.py`、`common.py`、`s2_build_dataset.py`、`s4_verify_pc.py`、`s5_quant_deploy.py`、`s6_infer.py`、`s7_mic_infer.py` 等。
- 文档：`docs/feature_frontier_ablation.md`、`docs/real_domain_solution.md`、`docs/esp32_model_integration.md`、`pipeline/docs/model_scheme_2026-12-11.md`。
- 上游脚本：`tts_gen/`、`text_gen/` 全部脚本两端内容一致。

### 3.2 模型与量化包（`pipeline/build/`，gitignored，不入库）
| 目录 | 内容 | 用途 |
|---|---|---|
| `s3_baseline_ctrl` | torch 权重 + meta + 训练日志 + report | 对照基线（1 通道） |
| `s3_sa` | 同上 | SpecAugment 变体（已否决） |
| `s3_d1` | 同上，`delta_order=1` | **推荐方向**（2 通道） |
| `s3_d2` | 同上 | 二阶差分变体（已否决） |
| `s5_ctrl` | ncnn/int8 `.param/.bin`、量化表、`deploy.json`、`esp32/` C 源码、meta、报告 | 当前基线量化部署包 |
| `s4_ctrl_int8` / `s4_ctrl_int8_sweep` | metrics、predictions、errors、report | fp32/int8 验证记录 |

### 3.3 真人对照集（不可再生，已逐文件 MD5 核对一致）
- `real_pilot/`：28 条 pilot + 7 条 eval，含 `labels.csv`、`real_eval.csv`、wav（37 文件）。
- `mic_dump3/`：60 条（54 有效 + 6 OOD 负样本），wav + 每条 `utt.json` 真值（120 文件）。
- `mic_dump2_new/`：20 条历史对照（44 文件）。

### 3.4 数据集锁定划分元数据（`s2_baseline_ctrl/`，仅小文件，不含 npy）
- `meta.json`（特征参数、划分规模 62954/1834/1873、类别表、增广与负样本配置）、`split_texts.csv`、`train/val/test_samples.csv`、`calib_meta.csv`、`negatives/negatives.csv`、`ref/ref.json`。
- `s1_tts/_server_snapshot/`：服务器侧导入清单 `labels.csv`（16306 行）、`skipped.csv`、`import_report.json`。
- `mixed/labels.csv`：服务器全量 16335 行版本。

## 4. 留在服务器、可重建的数据（本次未回传）

| 服务器路径 | 体积 | 性质 | 重建路径 |
|---|---|---|---|
| `pipeline/build/s2_baseline_ctrl/*.npy` | 5.9 G | 特征 npy（含 train/val/test/len/pad/校准） | 用 `s1_tts` wav 跑 `s2_build_dataset.py`，按本地备份的 samples.csv 划分复现 |
| `pipeline/build/s2_mixed/*.npy` | 5.9 G | 旧混合数据集（已弃用） | 一般不需要重建 |
| `pipeline/build/s1_tts/wav/` | 1.4 G / 16306 条 | 合成 TTS 音频（本地 8930 条） | 用 `tts_gen/` 脚本 + `cosyvoice_texts.csv` 重跑 CosyVoice，再 `s1b/s1d` 导入合并 |
| `s5_ctrl/calib/`、`calib_npy/` | 54 M | 300 条校准原始特征/npy | 从 `s2_baseline_ctrl` 校准集重新导出 |
| 旧模型 `s3_train_v576*`、`s3_train_mixed`、`s5_deploy` | 数十 M | 历史记录（已被当前线取代） | 不重建；旧 `s5_deploy` 为 390 帧老模型，勿与当前 `s5_ctrl` 混淆 |
| 顶层旧预测 `*_pred*.json/csv`、`d2_*.json`、旧训练日志 | 数 M | 历史评测记录 | 可由脚本重跑生成 |

> 说明：服务器工作区未提交的 `config/features/models/s3_train` 与本地已提交版本 MD5 一致，**没有服务器独有源码**；服务器 git 历史落后于本地 origin，下次同步以本地 origin 为准。

## 5. 未决事项与下一步

1. **贯通 d1 的 2 通道量化/端侧链路**（当前阻塞）：
   - pnnx 导出 inputshape 按 2 通道；校准 npy 与推理前端补第二路 Δ（同 K=2 权重）；ncnn 后端与 ESP32 C 前端按 2 通道 Mat 构造。
   - 贯通后按基线同一口径测 d1 的 int8 掉点。
2. **扩录真实数据**（继续提升的唯一杠杆）：≥3–5 说话人、各重复 ≥3 次、多摆位、补 OOD；从约 80 条扩到几百条。真人录音只作评估/增广拟合，不进训练集。
3. 数据充足后对 d1 / 基线 / TTA 策略 / 弱强度 SA 做最终选型，再上板实测。
4. 文档待更新：`docs/esp32_model_integration.md` 仍指向旧 `s5_deploy`，上板前应改为当前 `s5_ctrl` 产物。

## 6. 环境与 Git 状态

- 服务器：`/workspace/wizlight_one_data`；Python `/workspace/py310/bin/python`；量化工具链在 `/workspace/tool/`（不在仓库内）。
- 本地仓库：`master`，已推送 origin（SSH 地址 `git@github.com:wanbiguizhao/wizlight_one_data.git`；HTTPS 443 在当前网络被阻断，22 端口可达）。
- 最近提交：
  - `7f3bb53` chore(gitignore): 忽略 wav_cosyvoice3_fast 批量输出目录
  - `6eeb0fa` feat(feature): 前端差分/SpecAugment 受控消融，补真人录音与 ASR 核验脚本
- `docs/remote_server_context.md` 含服务器连接敏感信息，**保留本地未跟踪、未入库**；关闭/重启所需连接信息以该文件为准。

## 7. 关机前检查清单（均已完成）

- [x] 无训练/评测/量化进程在跑（仅系统 supervisord、jupyter-lab）。
- [x] 无 screen/tmux 后台会话、无未保存 notebook。
- [x] 源码与本地已提交版本一致，无服务器独有改动。
- [x] 真人录音集、当前模型、量化包、划分元数据已本地备份并校验。
- [x] 代码与文档已提交并推送 origin。
- [x] 本轮临时脚本已从服务器清理；遗留 `pipeline/_s7_script_session.py`、`build/_clean.sh` 为项目原有文件，未动。
