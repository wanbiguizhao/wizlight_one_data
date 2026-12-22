# Pilot：真实录音融合训练（2026-12-22）

## 1. 口径与边界（先读，结论按此标注）

- **数据性质**：60 段为**真人照读**（采集者已确认），经 ESP32 板载麦录回；
  backend 统一标 `esp32_human`。不是音箱回放 TTS。
- **说话人局限**：实际只有一名朗读者，台账 S1/S2/S3 是占位列；训练/评测同说话人，
  换说话人泛化本批**无法验证**。留一说话人验证因单人录音不可行。
- **动作范围**：真实录音只有 `open`(开灯)/`close`(关灯)；`brighten/darken/set_mode`
  无真实样本，**不参与真实数据训练**，只监控合成 test 回归。
- **评测尺子**：`real_eval.csv`（20 段，conditions=ABC）固定评测，**永不进训练/校准**；
  训练集 `labels.csv`（40 段，conditions=AC）。真值来自台账，模型 `pre_label` 禁用。
- **噪声警告**：n=20，置信区间约 ±15–20 个点；只信「基线 <20% → 实验 >50%」量级的
  大信号，几个点的提升不构成证据。

## 2. 数据产物（本地 `pipeline/build/real_quota/`，自包含可上传）

| 文件 | 内容 |
| --- | --- |
| `labels.csv` | 40 条训练行（open 20 / close 20），相对路径 `wav/<clip_id>.wav` |
| `real_eval.csv` | 20 条固定评测行（open 10 / close 10），不进训练/校准 |
| `wav/` | 60 段 16 kHz/16bit/mono，2.59–4.19 s |
| `skipped.csv` | 105 未录 + 2 游离段及原因 |
| `import_report.json` | 导入统计、后端分布、总时长、文本数 |

导入器：`pipeline/s1f_import_wizlight_clips.py`；过滤器：`pipeline/s1g_filter_labels.py`。

## 3. 训练矩阵（同 seed=42、同 s2/s3 参数，唯一差异见各 run）

| Run | 标签来源 | 真实行权重 | 目的 |
| --- | --- | --- | --- |
| `R1 s3_base` | 纯合成 s1_tts | — | 受控基线 |
| `R2 s3_mixed` | 合成 + 40 真实 | ×10（`--real-weight 10`） | 融合训练主实验 |
| `R3 s3_oc_only` | 合成 open/close + 40 真实 | ×10 | 专用模型探索：只认开/关 |

配方（契约 §7.2）：s2 `--aug 2 --neg-ratio 0.12 --calib 300 --seed 42`；
s3 `--precise-bn --eval-drop-truncated --seed 42`；delta_order=0（1 通道，与历史基线对齐，
本轮不混入前端变量）；均从头训，无微调入口。

> 划分一致性：先建 R1 数据集，把它的 `split_texts.csv` 拷到 R2/R3 数据集目录再建库，
> 保证合成文本的 train/val/test 划分三跑完全一致；真实新文本按同组规则补分。

## 4. 服务器命令序列（`/workspace/wizlight_one_data`，Python `/workspace/py310/bin/python`）

```bash
PY=/workspace/py310/bin/python
cd /workspace/wizlight_one_data

# 0) 上传 real_quota 后：合并标签（--rel 出相对路径，跨机器用）
#    R1 基线标签 = 合成原样；R2 混合 = 合成 + 真实 40
$PY pipeline/s1d_merge_labels.py \
    --synth pipeline/build/s1_tts/labels.csv \
    --real   pipeline/build/real_quota/labels.csv \
    --out    pipeline/build/mixed_quota/labels.csv --rel --dry-run
$PY pipeline/s1d_merge_labels.py \
    --synth pipeline/build/s1_tts/labels.csv \
    --real   pipeline/build/real_quota/labels.csv \
    --out    pipeline/build/mixed_quota/labels.csv --rel

# R3 专用集：混合标签里剔掉调亮度/切模式
$PY pipeline/s1g_filter_labels.py \
    --labels pipeline/build/mixed_quota/labels.csv \
    --action open,close \
    --out pipeline/build/oc_only/labels.csv

# 1) 建数据集（R1 先建，锁定划分表）
$PY pipeline/s2_build_dataset.py --labels pipeline/build/s1_tts/labels.csv \
    --aug 2 --neg-ratio 0.12 --calib 300 --seed 42 \
    --out pipeline/build/s2_base
cp pipeline/build/s2_base/split_texts.csv pipeline/build/s2_mixed/split_texts.csv
cp pipeline/build/s2_base/split_texts.csv pipeline/build/s2_oc/split_texts.csv

$PY pipeline/s2_build_dataset.py --labels pipeline/build/mixed_quota/labels.csv \
    --aug 2 --neg-ratio 0.12 --calib 300 --seed 42 \
    --out pipeline/build/s2_mixed
$PY pipeline/s2_build_dataset.py --labels pipeline/build/oc_only/labels.csv \
    --aug 2 --neg-ratio 0.12 --calib 300 --seed 42 \
    --out pipeline/build/s2_oc

# 2) 训练（后台跑，日志落文件）
# R1 基线
nohup $PY pipeline/s3_train.py --data-dir pipeline/build/s2_base \
    --out pipeline/build/s3_base --precise-bn --eval-drop-truncated --seed 42 \
    > pipeline/build/s3_base.log 2>&1 &
# R2 混合（真实行 ×10 加权）
nohup $PY pipeline/s3_train.py --data-dir pipeline/build/s2_mixed \
    --out pipeline/build/s3_mixed --precise-bn --eval-drop-truncated --seed 42 \
    --real-weight 10 --real-backend esp32_human \
    > pipeline/build/s3_mixed.log 2>&1 &
# R3 专用
nohup $PY pipeline/s3_train.py --data-dir pipeline/build/s2_oc \
    --out pipeline/build/s3_oc --precise-bn --eval-drop-truncated --seed 42 \
    --real-weight 10 --real-backend esp32_human \
    > pipeline/build/s3_oc.log 2>&1 &
```

## 5. 训练过程怎么看 loss

- **实时 stdout**：每个 epoch 打一行
  `epoch 001 loss=0.xxxx val_joint=... val_valid=... room=... act=... par=... lr=...`；
  `loss` 为本轮训练三头加权平均损失，`val_valid` 为验证集有效指令三头全对率（早停指标）。
- **后台日志跟随**：

  ```bash
  tail -f pipeline/build/s3_mixed.log
  watch -n5 'tail -8 pipeline/build/s3_mixed.log'
  ```

- **训练结束后**：`<out>/train_log.csv` 逐轮记录 `train_loss/val_loss/val_*_acc/lr`；
  `model_meta.json` 记最佳 epoch、val/test 指标、训练参数；`check.json` 仅 `--check` 自检生成。
- **GPU 占用**：`watch -n5 nvidia-smi`（3080 Ti 12GB，batch 64 不会爆显存）。

## 6. 评测协议（同一把尺子）

```bash
$PY pipeline/eval_pilot.py \
    --csv pipeline/build/real_quota/real_eval.csv \
    --models base=pipeline/build/s3_base \
    --models mixed=pipeline/build/s3_mixed \
    --models oc=pipeline/build/s3_oc \
    --tta 1,3 --thr 0.55 \
    --out pipeline/build/real_quota/pilot_eval.json
```

- 主指标：`joint_valid_acc`（三头全对）、`room_acc`、拒识率@0.55、`e2e_valid_acc`、
  `mean_conf`；TTA1（部署口径）/ TTA3（上限）分别报告。
- **回归红线**：R2 相对 R1，合成 test 的 `brighten`/`set_mode` 两类准确率掉 >2 个点判负面
  （灾难性遗忘）。R3 不参与该回归判定（设计上就只保留开/关）。
- 合成 test 逐动作归因：`s6_infer.py --csv <s2>/test_samples.csv` 出预测后用
  `analyze_pred.py` 按 action 分组对比。

## 7. 判读注意

- R2 vs R1 差异 = 真实混入的净效应；R3 只回答「专用小模型在开/关上是否更好」，
  不代表全场景可用（它会把调亮/切模式也压成开/关，OOD 拒识能力待验）。
- 真实样本仅 40 条、单人；若 R2 阳性，下一步扩录（多说话人 + 其余三类）再复核。
- 旧消融数据集 `s2_baseline_ctrl` / `s2_mixed`（各 5.9G）确认新跑完成后可清理。
