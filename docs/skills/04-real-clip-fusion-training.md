# Skill 4：真实录音融合训练全流程

来源：real_pilot 首批录制（2026-12-21）、60 段 open/close 融合 pilot（2026-12-22/23）。
详细契约见 `docs/pilot_real_fusion.md` 与 wizlight_one 仓库 `docs/real-clip-training-ingest.md`。

## 适用场景

把板端（ESP32）或人工照读的真实录音混入 TTS 合成语料做二次训练，验证真实补录能否提升真实域性能。

## 关键做法

1. **先定数据口径**：录音是「音箱播放 TTS 录回」（只补信道/混响/AFE）还是「真人照读」（才补说话人/韵律）？
   口径决定结论能外推到什么范围，导入前必须向录音方确认，不能凭台账列名默认。
2. **真值只认台账**：text/action/room_desc 是真实答案；同名 .json 的 `pre_label` 是模型输出，**禁止当标签**。
   台账 `clip_id` 可能带尾随空格，读取必须 strip；游离未归属的 wav 进 skipped.csv，不静默丢弃。
3. **训练/评测硬隔离**：按采集条件划分（如 AC 40 段→训练、ABC 20 段→固定评测）；
   固定评测卷**永不进训练/校准**；被模型拒识的段照常入训练（拒识是模型的失败，不是音频的失败）。
4. **小数据过采样用损失加权，不用物理拷贝**：物理拷贝会克隆占校准集、绕过按路径去重；
   改用 s3 逐样本损失加权（`--real-weight 10`，CE reduction=none），s1d/s2 零改动。
5. **双受控 run**：纯 TTS 基线 vs +真实行，同 seed 同参数均从头训；可保留不加权第三 run 作对照。
6. **验收指标**：固定卷 joint（三头全对）+ 问题头准确率 + 拒识率@0.55 + e2e，TTA1/TTA3 分别报告；
   **回归红线**：合成 test 上未补录动作（如 brighten/set_mode）准确率掉 >2 个点判负面。
7. **导入链路**：导入器产出与 s1c 同构的 labels.csv → `s1d_merge_labels.py` 合并 → s2 → s3；
   导入器自带标签绑定校验、wav 存在性检查、import_report.json。

## 踩过的坑

- 训练/评测文本可能重叠（同句不同录音），按文本同组划分可防泄漏，但说话人重叠无法靠划分解决——单说话人时明确声明结论局限，不做留一说话人验证的假承诺。
- n=20 噪声 ±15–20pt，只信大信号（本轮 e2e 15%→55% 可信；几个点的差异不作数）。
- 融合增益能穿过量化存活，但 int8 在真实域掉点比合成 test 放大一倍以上（见 Skill 5），上板前必须在真实卷上单独验 int8 包。

## 已验证结果（2026-12-23，n=20）

- fp32 融合模型 TTA1：joint 0.450→0.700，e2e 0.150→0.550；TTA3：joint 0.800。
- int8 部署包 TTA1：joint 0.500、e2e 0.400——仍比纯合成基线高 25pt，但掉点集中在 room 头。

## 可复用产物

- `pipeline/s1f_import_wizlight_clips.py`（台账导入器）、`pipeline/s1c_record_real.py`（真人直采）、`pipeline/s1d_merge_labels.py`。
- `pipeline/s3_train.py --real-weight/--real-backend`（逐样本加权）。
- `pipeline/eval_pilot.py`、`pipeline/s9_record_quota.py`（采集配额）。
- 留档：`docs/pilot_real_fusion.md` §8.8、`pipeline/build/real_quota/pilot_eval_*_20261223.json`。