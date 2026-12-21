# 真实场景语音识别：实验结论与最终方案

> 交接文档。目标：解释真实麦克风识别差的原因，并给出当前最优可落地方案。
> 数据截止日期：2026-12-16。所有实验在 GPU 服务器（见 `docs/remote_server_context.md`）上完成。

## 1. 最终推荐方案

### PC / 网关侧（算力充足）—— 首选
**三模型软投票集成 + TTA=3**：`v576_s42` + `v576_s7` + `v576_global`
对每条语音，三个模型各自做 TTA=3 推理，逐头平均概率后取 argmax。

| 真实集 | 最佳单模型 | **三模型集成** |
|---|---|---|
| mic_dump3 (60) | 0.667 | **0.750** |
| mic_dump2_new (20) | 0.750 | **0.800** |
| 合计 (80) | 0.688 | **0.763** |

代价：3 模型 × TTA3 = 9 次前向/句，仅适合 PC/网关。

### ESP32 端侧（算力受限）
**单模型 `v576_s42` + TTA（按延迟预算选 1/2/3）**，拒识阈值 ~0.61。
真实 joint 0.650、房间头 0.783、合成 0.871。模型已部署就绪（meta/config 已统一 frame，零 flag 可推理）。

## 2. 模型清单（服务器 `pipeline/build/`）

| 目录 | 窗口 | cmvn | 容量 | 合成 joint | 真实 TTA1 | 真实 TTA3 |
|---|---|---|---|---|---|---|
| `s3_train` (old_390) | 390 | frame | 标准 | 0.889 | 0.533 | 0.633 |
| **`s3_train_v576` (s42)** | 576 | frame | 标准 | 0.871 | 0.583 | **0.650** |
| `s3_train_v576_s43` | 576 | frame | 标准 | 0.885 | 0.433 | 0.517 |
| `s3_train_v576_cap` | 576 | frame | 加大 | 0.876 | 0.433 | 0.517 |
| **`s3_train_v576_global`** | 576 | global | 标准 | 0.847 | 0.533 | 0.633 |
| **`s3_train_v576_s7`** | 576 | frame | 标准 | 0.836 | 0.517 | **0.667** |

加粗 = 集成成员。标准容量 = channels(24,48,64,96), embed 128；加大 = (32,64,96,128), embed 160。

## 3. 关键结论（都有实测）

1. **TTA=3 普遍提升真实域**：6 个模型全部 +0.08~0.15，最可靠的零训练成本杠杆。
2. **合成准确率不预测真实准确率**：合成最高的 s43/cap(0.88) 真实最差(0.517)，合成垫底的 s7(0.836) 真实最高(0.667)。
3. **集成有效，但成员必须"各自不弱 + 多样"**：不同 seed 的 frame + 一个 global 最佳；掺入弱模型(cap/s43)立刻拖低。
4. **被证伪的方向**：加大容量（合成涨真实跌）、换 global CMVN（两项均逊于 frame）、不加筛选的全模型集成。

## 4. 真实差的根因（域泛化问题，非模型能力）

- 差距几乎全在**房间头**（真实 0.62~0.78，合成 0.95~0.99）。
- 真实混淆词对（餐厅↔客厅、次卧→走廊）与合成混淆词对（主卧↔次卧）**不重合** → 域偏移铁证。
- 三重域偏移：**信道/房间声学**（麦频响+真实混响）、**说话人**（TTS 音色 vs 真人）、**语速韵律**（TTA 有效可佐证）。
- 机制：模型依赖**脆弱频谱线索**，CMVN 后特征漂移很小(±0.4)却掉 22 点；模型越大越死记合成信道细节 → 真实越差。
- **已排除**：窗口截断（真实中位 2.5s 远低于 5.76s 上限）、模型太小、归一化选错、合成数据不足、OOD/阈值。
- **标签质量（2026-12-21 排除并闭环）**：结构化核查 + Paraformer-zh ASR 回读，真人 34/35、合成 10% 分层抽样 1628 条仅 3 条边缘冲突、房间串换 1 条，无成批错标；不再做批量标签清洗。证据与遗留 4 条抽听清单见 `pipeline/build/label_quality_audit.md`。
- **特征前端受控消融（2026-12-21）**：同划分同种子对照静态 / SpecAugment / 静态+Δ / 静态+Δ+ΔΔ。**一阶差分 Δ（d1）真实域最优**——mic_dump3 room 0.574→0.870、joint 0.463→0.778，合成 test 不跌；二阶 ΔΔ 合成高但真实不跟随，SpecAugment 过强双跌。详见 `docs/feature_frontier_ablation.md`。

## 5. 已落地的代码修复（本次提交）

- `pipeline/config.py`：`FEATURE.cmvn` 默认 `global`→**`frame`**（已验证最优），更新过时注释。
- `pipeline/s3_train.py`：未传 `--cmvn` 时从数据集 `meta.json` 继承实际归一化，不再错写 config 默认值（修掉会导致端侧用错归一化的 meta bug）。
- 服务器上 s42/s43 的 `model_meta.json` 已手工改为 frame。

## 6. 推理命令（按模型 meta 状态）

```bash
# s42 / s7 / cap（meta=frame=config，干净）：
python pipeline/s6_infer.py <wav_dir> --model-dir pipeline/build/s3_train_v576 --tta 3 --format json --out out.json
# global（meta=global，需把 config 切回 global）：
python pipeline/s6_infer.py <wav_dir> --model-dir pipeline/build/s3_train_v576_global --cmvn global --tta 3 ...
# old_390（窗口 390 与当前 config 576 不同，需 ignore-meta）：
python pipeline/s6_infer.py <wav_dir> --model-dir pipeline/build/s3_train --cmvn frame --ignore-meta --tta 3 ...
```

## 7. 下一步（按杠杆排序）

1. **扩真实数据**（唯一能继续突破的杠杆）：用 `pipeline/build/mic_calib_script.txt` 扩录 —— ≥3–5 说话人、各重复 ≥3 次、多摆位、多补 OOD；从 80 → 几百条。真实录音只作评估/增广拟合，**不进训练集**。
2. 有更多真实数据后重新选型 + 重新验证集成组合。
3. 可选：针对信道保真度做增广实验（加宽 ltas jitter/tilt），但需更大数据集才能可靠判断，避免在 80 条上过拟合。

## 8. 注意事项

- 真实样本仅 80 条，单模型噪声 ±0.06；集成提升在两集一致较可信，但仍需更大数据复核。
- **Git**：本地 `6deaf47`(576) + 本次修复提交，均未推 origin（此前 push 被网络重置）。服务器为 `3f9481d`(576) + 同名修复。`tts_1213.pem` 私钥与 `setup_ssh_key.ps1` 不要提交。

## 9. 本地开发接续（2026-12-16 服务器已关）

- **Git 已对齐**：本地 = origin = 服务器 = `babc8a4`（含 576 窗口 + 本次修复，已成功 push）。
- **成果已全部取回本地** `pipeline/build/`：
  - 模型（各含 `model.pt`/`best_model.pth`/`model_meta.json`）：`s3_train_v576`(s42)、`s3_train_v576_s7`、`s3_train_v576_global`、`s3_train`(old)。
  - 真实音频：`mic_dump3`(60)、`mic_dump2_new`(20)。
  - 脚本：`mic_calib_script.txt`、`calib_real.py`、`ensemble3.py`（集成评估，**含 /workspace 硬编码路径，本地需改为本地路径**）。
  - 预测：`*_tta3.json`、`d2_*_t3.json`（9 个，可直接重跑集成分析，无需重推理）。
- **训练数据集**（`s2_dataset*`、TTS wav）未取回（体积大），本地不做训练；如需重训，重开 GPU 服务器用 `s1→s2→s3` 重建。
- **本地下一步**：
  1. 用 `pipeline/s6_infer.py`（torch backend）在本地对真实音频跑集成/单模型评估，复现本文数据。
  2. 端侧部署走 `pipeline/s5_quant_deploy.py`（注意端侧 TTA 延迟预算）。
  3. 按第 7 节扩录真实数据（用 `mic_calib_script.txt`），这是继续提升的唯一杠杆。
