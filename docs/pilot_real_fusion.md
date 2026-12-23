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

## 8. 实测结果（2026-12-22 训练完成）

> 服务器数据集目录：`s2_base` / `s2_mixed_real` / `s2_oc`；模型目录：`s3_base` / `s3_mixed` / `s3_oc`。
> （计划文档里的 `s2_mixed` 目录名落地时改为 `s2_mixed_real`，避免与旧消融目录撞名。）

### 8.1 合成 test（三头全对 / 各头 Top-1，可部署口径，剔满窗）

| 模型 | best epoch | val 有效全对 | test 有效全对 | room | action | param | 耗时(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s3_base（纯合成基线） | 46 | 0.931 | 0.916 | 0.976 | 0.960 | 0.957 | 756.7 |
| s3_mixed（+真实 ×10） | 34 | 0.863 | 0.881 | 0.970 | 0.940 | 0.940 | 598.4 |
| s3_oc（仅开/关，失败） | 3 | 0.000 | 0.000 | 0.778 | 0.118 | 0.674 | 69.0 |

### 8.2 真实评测集 `real_eval.csv`（n=20，open10/close10，阈值 0.55）

| 模型 | TTA | joint | room | action | param | 拒识率 | e2e | mean_conf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1 | 0.450 | 0.550 | 0.800 | 0.900 | 0.750 | 0.150 | 0.463 |
| base | 3 | 0.400 | 0.550 | 0.800 | 0.950 | 0.650 | 0.200 | 0.524 |
| mixed | 1 | **0.700** | 0.750 | 0.950 | 1.000 | **0.300** | **0.550** | 0.689 |
| mixed | 3 | **0.800** | 0.850 | 0.950 | 1.000 | **0.300** | **0.650** | 0.658 |
| oc | 1/3 | 0.000 | — | 0.000 | 0.000 | 1.000 | 0.000 | 0.167 |

**主结论（R2 vs R1，真实域大信号）**：融合训练在 20 段真实评测上全面优于纯合成基线——
TTA1 joint 0.450→0.700（+25pt），e2e 0.150→0.550（+40pt），拒识率 75%→30%；
TTA3 joint 0.400→0.800（+40pt），e2e 0.200→0.650（+45pt）。方向与量级符合"基线<20% e2e → 实验>50%"的可信大信号；
但 n=20、单人，置信区间 ±15–20pt，结论需扩录多说话人后复核。

### 8.3 合成 test 逐动作回归（mixed − base，百分点）

| 动作 | n | Δ action | Δ joint | 红线 |
| --- | --- | --- | --- | --- |
| 开灯 open | 262 | +1.1 | +1.5 | — |
| 关灯 close | 356 | 0.0 | −1.4 | — |
| 调亮度 brighten | 315 | −1.9 | −1.9 | ≤2pt，**在红线内** |
| 切模式 set_mode | 704 | −5.5 | −7.7 | >2pt，**超线（灾难性遗忘信号）** |

整体有效指令：action 0.943→0.913（−3.0pt），joint 0.904→0.863（−4.1pt）。
即 ×10 真实加权把共享骨干往开/关方向拉，代价主要落在 `set_mode`（−5.5pt action / −7.7pt joint）；
`brighten` 在红线内。R2 上线前需复核 set_mode 退化是否可接受，或降低真实行权重 / 混第三跑 1:1 不加权对照。

### 8.4 R3（仅开/关专用模型）失败诊断

- 现象：动作头在训练集上准确率也是 0，预测全部落到未见类 2/3（调亮度/切模式），从未输出 0/1；val 有效全对 0，早停在 epoch 3。重跑 seed=42 确定性复现。
- 已排除：标签-文本-音频配对正确、无音频路径重复/串用；OC 特征与 base 的开/关可分性一致（最近质心 0.639 vs 0.637）；平衡 64 条固定批次可过拟合到 0.81，模型容量与数据本身可用。
- 未定位：全量训练时动作头未拟合训练集（train act_acc=0），属训练侧优化/配置交互问题；待复查 BucketBatchSampler 变长批次、缺类（2/3 无样本）下的类别权重与早停保存点。专用模型若要继续，更稳的做法是把动作头裁剪为 2 输出（需改模型/解码器/部署链路），而非在 5 类头上只喂两类。

### 8.5 遗留与下一步

1. 扩录：多说话人 + brighten/darken/set_mode 三类真实语音，复核 R2 真实域增益与 set_mode 退化。
2. ~~补第三跑（可选）：合成+真实 1:1 不加权对照~~ **已取消**：委托人明确不再跑 ×5 权重或 1:1 不加权对照。
3. ~~调权重：当前 ×10 对 set_mode 退化偏大，可试 ×5 或按类别均衡~~ **已取消**（同上）。
4. R3 专用模型暂挂起，待动作头训练侧问题定位后再评估。

### 8.6 服务器清理与最新 fp32 继承包（2026-12-22）

**清理（旧消融产物，删除前均已备份本地 `pipeline/build/`）**：
- 旧消融 s3 检查点：`s3_baseline_ctrl / s3_d1 / s3_d2 / s3_sa / s3_train / s3_train_mixed /
  s3_train_v576 / s3_train_v576_cap / s3_train_v576_global / s3_train_v576_s43 / s3_train_v576_s7`；
- 旧量化/部署包：`s4_ctrl_int8 / s4_ctrl_int8_sweep / s5_ctrl / s5_deploy`；
- 陈旧标签目录 `mixed/`（现行 `mixed_quota/`）及配套旧日志。

**服务器保留**：合成源 `s1_tts`；当前 pilot 数据集 `s2_base / s2_mixed_real / s2_oc`；
模型 `s3_base / s3_mixed / s3_oc`；`mixed_quota / oc_only / real_quota / real_pilot / mic_dump*`。

**最新 fp32 继承包**：`pipeline/build/s3_mixed/`（真实域最优，继承微调起点）
- `best_model.pth`：state_dict，50 键 / 40313 参数，可训练权重全 fp32
  （int64 仅为 BN `num_batches_tracked` 计数器）；`model.pt`：CPU trace 的 TorchScript；
  附 `model_meta.json / train_log.csv / report.md`。
- 本地与服务器 MD5 一致；本地 CPU 可直接加载，键无缺失/多余。
- 继承入口：`s3_train.py --init-from pipeline/build/s3_mixed/best_model.pth`
  （同架构，严格匹配；缺/多键会在启动日志列出）。

### 8.7 ncnn / int8 部署包（2026-12-22，真机测试用）

产物目录：`pipeline/build/s5_mixed/`（本地与服务器 MD5 一致）。
工具链：pnnx `/workspace/tool/pnnx/...`、ncnn2int8 `/workspace/tool/ncnn/build-linux/...`。

**部署文件**：
- `model_int8.param / model_int8.bin`：端侧 int8 部署包（ESP32 烧录用，42.9 KB）；
- `model.ncnn.param / model.ncnn.bin`：pnnx 转出的 fp32 ncnn 图（156.9 KB）；
- `model.pt / best_model.pth / model_meta.json`：fp32 TorchScript 与 state_dict；
- `model.table / table_report.json`：int8 量化表（11 个权重层全部入表）；
- `esp32/`：IDF 组件（`cmd_model.cpp/.h`、`cmd_labels.h`、`model_info.h`、`CMakeLists.txt`），
  blob 名 `in0 → out0/out1/out2`，类别 6/5/7，阈值 0.55。

**s4 对齐校验（合成 test，n=1832，剔满窗，可部署口径）**：

| 后端 | room | action | param | joint_valid | e2e_valid |
| --- | --- | --- | --- | --- | --- |
| torch fp32 | 0.970 | 0.938 | 0.939 | 0.879 | 0.816 |
| ncnn fp32 图 | 0.970 | 0.938 | 0.939 | 0.879 | 0.816 |
| ncnn int8 | 0.940 | 0.899 | 0.895 | 0.797 | 0.706 |

- **pnnx 转换正确**：ncnn fp32 与 torch 指标完全一致，最大概率差 0.00035（口径应 <0.02）。
- **掉点来自 int8 量化**：joint_valid −8.2pt、e2e −11.0pt；旧基线 int8 当年同为
  joint_valid −16.9pt 的量级，属本项目量化链路既有特性，非本次转换回归。
- 对照指标留档：`build/s4_mixed_torch / s4_mixed_ncnn_fp32 / s4_mixed_int8/metrics.json`。
- 待真机复核：int8 在真实 ESP32 上的延迟/误触发；若掉点不可接受，再回炉量化校准
  （激活分位、权重逐通道/逐张量）或保留 fp32 ncnn 图上板。

### 8.8 本地真实录音复测（2026-12-23，含 int8 部署包真实域首测）

本地 CPU（`.venv`，torch 2.15.0+cpu / ncnn python）在固定 20 段 `real_eval.csv` 上复测，
阈值 0.55。fp32 结果与 §8.2 服务器结果**逐项一致**，模型同步无损。

| 模型（后端） | TTA | joint | room | action | param | 拒识率 | e2e | mean_conf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base（torch fp32） | 1 | 0.450 | 0.550 | 0.800 | 0.900 | 0.750 | 0.150 | 0.463 |
| mixed（torch fp32） | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 | 0.689 |
| mixed（torch fp32） | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 | 0.658 |
| mixed（ncnn fp32 图） | 1/3 | 与 torch 完全一致 | | | | | | |
| **mixed（ncnn int8 部署包）** | 1 | **0.500** | 0.550 | 0.900 | 1.000 | **0.450** | **0.400** | 0.586 |
| **mixed（ncnn int8 部署包）** | 3 | **0.650** | 0.700 | 0.950 | 1.000 | **0.500** | **0.500** | 0.571 |

- **int8 真实域掉点大于合成 test**：TTA1 joint −20pt / e2e −15pt / room −20pt
  （合成 test 为 joint −8.2pt / e2e −11.0pt）；掉点几乎全部来自 room 头。
- **融合增益仍存活**：int8 TTA1 e2e 0.400 vs 纯合成基线 fp32 的 0.150（+25pt），
  量级仍属可信大信号；但对比 fp32 上板（e2e 0.550）损失明显。
- **错误归因**：int8 TTA1 的 10 条错例中 9 条是 room 混淆（走廊/客厅/餐厅 → 次卧/餐厅），
  param 全对、action 仅 Q058 一条错（"把次卧的灯关闭"→开灯，fp32 各档同样错，属硬样本）。
- **误执行风险**（三头 argmax 错但过阈值执行）：fp32 TTA1 3/20（Q001/Q007/Q049，均错房间）；
  int8 TTA1 3/20（Q001/Q019/Q046）；int8 TTA3 0/20（代价是拒识 50%）。
- 结果留档：`build/real_quota/pilot_eval_local_20261223.json`（fp32 对照）、
  `pilot_eval_int8_20261223.json`（ncnn fp32/int8）；int8 评测用临时目录
  `build/_eval_real_int8/`（int8 param/bin 按 ncnn 命名拷贝，eval_pilot 的 auto 后端可直载）。
- 口径提醒：n=20、单说话人，±15–20pt 噪声；上板决策建议结合真机延迟测试，
  若 int8 房间混淆不可接受，优先回炉量化校准（room 头相关层）或 fp32 ncnn 图上板对照。

### 8.9 OC-only 继承微调探索（s3_oc_a）与缺类根因定位（2026-12-23 晚）

**目的**：验证只留开/关灯 TTS（剔除调亮度/切模式）能否提升开/关真实域；并规避 R3 从头训塌缩。
部署前提已拍板：单板控全屋，**房间头保留**。

**路线 A（继承微调）**：`--init-from s3_mixed/best_model.pth`，复用 `s2_oc`（合成开/关 6154 + 真实 40，×10，seed42，frame CMVN/576 帧）。早停 epoch16，best epoch6。

**合成 OC test**：

| 模型 | room | action | param | joint_valid |
| --- | --- | --- | --- | --- |
| s3_mixed（全动作） | 0.970 | 0.940 | 0.940 | 0.881 |
| s3_oc_a | 0.977 | 0.575 | 0.629 | 0.383 |
| s3_oc（R3 从头） | — | ≈0 | ≈0 | 0 |

**真实评测 `real_eval.csv`（n=20，阈值 0.55）**：

| 模型 | TTA | joint | room | action | param | 拒识 | e2e |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s3_mixed | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 |
| s3_mixed | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 |
| s3_oc_a | 1 | 0.450 | 0.950 | 0.500 | 0.500 | 1.000 | 0.000 |
| s3_oc_a | 3 | 0.450 | 0.950 | 0.500 | 0.500 | 1.000 | 0.000 |
| s3_oc（scratch） | 1/3 | 0.000 | 0.40/0.45 | 0.000 | 0.000 | 1.000 | 0.000 |

**R3 根因（前向验证）**：缺类多头从头训——action 2/3、param 1–5 在 OC 子集无样本，CE 从不压制这些 logits，未见类随机高位 logits 抢走正样本；只有无效类 4/6 被正确召回。room 头五类齐全故正常。继承微调避免完全塌缩，但未见类 logits 残留，11/20 关灯漏到调亮度/切模式，动作置信度不足被全拒识。

**结论**：OC 裁剪在现有「完整多头 + 缺类」架构下不可行，`s3_oc_a` 不采纳，生产仍用 `s3_mixed`/`s5_mixed`。若要 OC 专用小模型，需路线 B：裁剪动作头→3 类（开/关/无效）、参数头→2 类（无参/无效），结构上消灭未见类（改 models/slots/decode/s5 导出/C 侧）。

**附带发现**：合成标签房间/动作不均衡（主卧 6091、次卧 4076、其余约 2040；切模式 6990）；合成说话人 5 个。结果 JSON：`build/real_quota/pilot_eval_oc_a.json`。

### 8.10 房间识别专项：合成类别平衡（③）+ 房间头损失加权（②）A/B（2026-12-23 晚）

**目的**：生产 `s3_mixed` 真实域掉点集中在房间头。拆解两个合成侧杠杆并受控对照：③ 平衡合成房间/动作先验；② 均衡底座上房间头损失加权（共享骨干，不裁头）。

**③ 均衡底座**：新增 `s1h_balance_labels.py`，仅对锁定划分 train 的合成行重采样（val/test、真实行保留）；轴=房间×动作，目标中位数 576/格，多数下采样 + 少数复制，seed42。train 合成 13056→11520（丢弃 3965 / 复制 2429）。重建 `s2_balanced`（aug2 / neg0.12 / calib300 / frame CMVN / 沿用锁定划分），splits 43216/1840/1868，0 跳过；train 五房间 7621–7785、动作 8808–10062。

**真实评测 `real_eval.csv`（n=20，阈值 0.55）**：

| 模型 | 底座 / 权重 | TTA | joint | room | action | param | 拒识 | e2e |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s3_mixed（参照） | 未均衡 / (1,1,1) | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.300 | 0.550 |
| s3_mixed（参照） | 未均衡 / (1,1,1) | 3 | 0.800 | 0.850 | 0.950 | 1.000 | 0.300 | 0.650 |
| s3_bal（A，③） | 均衡 / (1,1,1) | 1 | 0.700 | 0.750 | 0.950 | 1.000 | 0.250 | 0.550 |
| s3_bal（A，③） | 均衡 / (1,1,1) | 3 | 0.600 | 0.600 | 1.000 | 1.000 | 0.450 | 0.400 |
| s3_bal_room（B，②） | 均衡 / (1.5,1,1) | 1 | 0.750 | 0.750 | 1.000 | 1.000 | 0.350 | 0.550 |
| s3_bal_room（B，②） | 均衡 / (1.5,1,1) | 3 | 0.750 | 0.750 | 1.000 | 1.000 | 0.400 | 0.550 |

**合成测试集**：

| 模型 | 权重 | best epoch | room | action | param | joint_valid |
| --- | --- | --- | --- | --- | --- | --- |
| s3_mixed | (1,1,1) | 34 | 0.9698 | 0.9396 | 0.9401 | 0.8810 |
| s3_bal（A） | (1,1,1) | 41 | 0.9731 | 0.9308 | 0.9215 | 0.8666 |
| s3_bal_room（B） | (1.5,1,1) | 26 | 0.9681 | 0.9039 | 0.8358 | 0.7689 |

**结论**：
- ③ 合成均衡对真实房间无正收益（TTA1 room 持平，TTA3 反降）；真实房间错误不是合成先验偏斜所致。
- ② 房间头加权 1.5 未抬升真实房间（仍 0.750），合成 room 持平但压低动作/参数；真实动作 1.000 / joint 0.750 在 n=20 噪声内，不作数。
- 瓶颈在数据侧：每房间仅 8 条真实、单说话人、主卧/次卧近音、客厅/餐厅/走廊互混。下一杠杆是定向补录真实对立房间对（多距离/多节奏）。
- `s3_bal` / `s3_bal_room` 不采纳进部署，生产仍 `s3_mixed` / `s5_mixed`。JSON：`build/real_quota/pilot_eval_bal.json`。

**① OC-only 房间诊断复核**（回应"仅开/关数据下房间是否更好"）：`s3_oc_a` 继承微调后真实 room argmax 0.950（高于 mixed 0.750），但动作/参数头塌缩、e2e=0、全拒识。该房间单项数字依赖继承起点、不可用，不能据此认为"只喂开/关数据能把房间训好"；房间能力必须在全动作多头模型上保留和优化。



