# Skill 5：int8 量化精度攻坚与验收

来源：s4/s5 量化链路调通与精度攻坚（2026-12-02~04）、真实卷 int8 首验（2026-12-23）。

## 适用场景

模型 int8 量化后掉点；调 scale/阈值没效果；上板前的部署包验收。

## 关键做法

1. **先验转换无损，再谈量化掉点**：torch→pnnx→ncnn fp32 图，与 torch 最大概率差应在 1e-4 量级（实测 3.6e-4）；
   fp32 图在真实音频上也逐项一致后才开始 int8 归因。
2. **链路**：`gen_table.py`（校准集 KL/分位点）→ `ncnn2int8`（fuse_requantize）→ `s4_verify_pc.py --backend ncnn` 复测。
   验收口径：`--exclude-truncated`（可部署口径）+ `--thr-sweep` 阈值扫描（同一份概率不重跑推理）。
3. **区分「识别上限」与「执行阈值」**：阈值扫描中三头全对恒定（86.4%）说明这是 int8 识别上限，
   调阈值只决定接受率/是否执行，不能补精度。低阈值档（0.20~0.25）接受率 99% 且零误触发。
4. **逐层误差定位**：`diag_int8_layers.py` 看误差从首层到输出的累积（实测 5.6%→40–50%），配合 alpha 拟合区分缩放伪误差。
5. **真实卷单独验收 int8**：int8 在真实域掉点比合成 test 放大一倍以上（合成 joint −8pt vs 真实 −20pt，TTA1），
   瓶颈在 room 头；合成 test 通过≠真实域可用。
6. **误执行风险单列**：三头 argmax 错但置信度过阈值=会真的开错灯。TTA3 可把误执行压到 0，代价是拒识率上升（0.30→0.50），按产品取舍。
7. **备选路线**：房间混淆不可接受时，优先回炉校准集（重点照顾问题头相关层），或用 fp32 ncnn 图（156.9 KB）上板做延迟/精度对照——它在真实卷上零转换损失。

## 已证伪（不要重试）

- **ncnn int8 路径不量化 BinaryOp**：改 `mul_0` 激活 scale（p99.99→absmax 114.6）三轮复测逐位相同（maxdiff 恒 0.872934）。该结论已写进 s5 `--pct-map` 帮助注释（commit 68749c6）。
- 裁剪补帧、关键层 absmax、改输入 range（改 in0 后 bin MD5 不变，该行未进模型）均无效。
- 单层调参无法补回 fp32/int8 差距（94.81% vs 86.36%），继续追单层精度不如上板实测或走 QAT/混合精度。

## 踩过的坑

- 复测前确认读的是**新产物**：曾出现 s4 复测仍读旧 model_int8，`--pct-map` 重量化实际未执行。
- 训练时 test 与训练后重建的 test 条数不同，跨轮对比先对齐卷子（见 Skill 3）。
- 部署阈值与验证阈值要同步：`model_info.h` 阈值若仍 0.55 而验证用 0.20~0.25，上板行为会与 PC 验收不一致。

## 可复用产物

- `pipeline/s4_verify_pc.py --thr-sweep/--exclude-truncated`、`pipeline/s5_quant_deploy.py --pct-map`、`pipeline/gen_table.py`。
- `pipeline/diag_int8_layers.py`（逐层误差）、`pipeline/check_quant_inputs.py`（量化输入体检）。
- 产物参考：`pipeline/build/s5_deploy/model_int8.{param,bin}`（42.9 KB vs fp32 156.9 KB）。