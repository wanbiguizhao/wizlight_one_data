# 语音指令模型 → ESP32 集成交接文档

> 面向下一个负责集成的 Agent / 工程师：本文档说明**模型文件在哪、喂什么、出什么、后处理怎么做、前端必须对齐哪些参数、如何校验**。
> 所有路径均以项目根目录 `D:\projects\esp-projects\wizlight_one_data`（下文记为 `<ROOT>`）为基准。
> 最后核对日期：2026-12-21。

---

## 1. 一句话概述

这是一个**离线中文室内灯控语音多分类模型**：从一段 16 kHz 单声道语音 → 40 维 Fbank 特征 → 一个 DS-CNN（`ds_cnn_v2`）骨干 → 三个分类头，分别输出 **房间 / 动作 / 参数**。

- 目标芯片：**ESP32-S3**
- 推理后端：**ncnn**（int8 量化权重，可选 ESP-NN 加速）
- 模型规模：**39,570 参数**；int8 权重 **42,912 字节（约 41.9 KB）**
- 模型类型：变长输入（帧数按 32 帧一桶对齐），图内不绑死时间维度
- 业务输出：`(room_id, action_id, param_id)` 三元组 + 各自置信度；非法组合被结构化解码直接排除

---

## 2. 模型产物定位（先读这里）

### 2.1 上板要用的成品模型（ncnn int8）

目录：`<ROOT>\pipeline\build\s5_deploy\`

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `model_int8.param` | 1,511 B | **int8 量化模型图（必须烧录）** |
| `model_int8.bin` | 42,912 B | **int8 量化权重（必须烧录）** |
| `model.ncnn.param` | 1,650 B | FP32 ncnn 图（对拍/调试用，不上板） |
| `model.ncnn.bin` | 156,852 B | FP32 ncnn 权重（对拍/调试用） |
| `model.pt` | 216,129 B | TorchScript（源头模型，PC 推理/复现用） |
| `model.pnnx.*` / `model.pnnx.onnx` | — | pnnx 中间产物，可忽略 |
| `model.table` / `model.table.v2` | 6,201 B | int8 量化表（复现量化时用，上板不需要） |
| `calib\calib_*.bin`（300 个） | 62,400 B/个 | 量化校准集原始特征，上板不需要 |
| `calib_npy\calib_*.npy`（300 个） | 62,528 B/个 | 校准集 npy 版，上板不需要 |
| `deploy.json` | — | 部署元信息：blob 名、体积、MAC、预算检查 |
| `model_meta.json` | — | 模型结构、特征参数、类别表、训练/验证指标 |
| `REPORT.md` | — | 量化工具链执行状态与资源预算报告 |

> **⚠️ 版本一致性警告（务必先看）**
> 当前 `s5_deploy` 里的 int8 模型是 **2026-12-02** 由旧的 390 帧（3.9 s）窗口模型转出的；
> 仓库内后续又训了 576 帧（5.76 s）窗口的几个版本（见 §9），**尚未重新跑 s5 量化**。
> 上板前必须确认：板上 `.param/.bin` 与 `model_meta.json`、`deploy.json` 的 `input_shape`、`max_frames`、类别表一致；
> 若重新训练/重新量化，要重跑 s5 并以新生成的 `s5_deploy` 为准。

### 2.2 ESP32 端侧代码模板

静态模板目录：`<ROOT>\pipeline\esp32\`（不随产物变化）

| 文件 | 说明 |
| --- | --- |
| `cmd_model.h` / `cmd_model.cpp` | ncnn 推理封装、softmax、阈值过滤、结构化解码、耗时埋点 |
| `CMakeLists.txt` | IDF 组件注册，`REQUIRES ncnn` |
| `README.md` | 接入步骤、前端对齐要求、常见问题 |

s5 自动生成、带当前模型常量的组件目录：`<ROOT>\pipeline\build\s5_deploy\esp32\`

| 文件 | 说明 |
| --- | --- |
| `cmd_model.h` / `cmd_model.cpp` | 同上（与静态模板同源） |
| `model_info.h` | **自动生成**：类别数、输入形状、桶粒度、阈值、blob 名、体积、栈建议 |
| `cmd_labels.h` | **自动生成**：类别中文名 + `vc_bind_allowed` 动作-参数绑定矩阵 |
| `CMakeLists.txt` | IDF 组件，需自行把模型文件加入 `EMBED_FILES` |

### 2.3 参考与校验素材

- 前端特征对齐参考：`<ROOT>\pipeline\build\s2_dataset\ref\`
  - `ref.wav`（原始语音）、`ref_feat.npy`（Python 侧参考特征，形状 `[390, 40]`）、`ref.json`（标签 `[0,2,2]`、有效帧数 `150`）
- 训练/验证数据元信息：`<ROOT>\pipeline\build\s2_dataset\meta.json`
- PC 验证报告：`<ROOT>\pipeline\build\s4_fp32_1677\metrics.json`（ncnn FP32，与 torch 对拍）

---

## 3. 唯一配置源（不要手抄参数）

Python 侧配置与类别定义是训练和端侧的**唯一事实来源**，C 侧的表由脚本导出：

| 文件 | 内容 |
| --- | --- |
| `<ROOT>\pipeline\config.py` | 音频格式、Fbank 参数、模型结构、训练超参、阈值、解码策略、ESP32 预算 |
| `<ROOT>\pipeline\slots.py` | 房间/动作/参数标签表、INVALID id、`VALID_BIND` 绑定矩阵、标签解码逻辑 |
| `<ROOT>\pipeline\models.py` | PyTorch 模型结构 `MultiCmdModel` / `DSConvBlock` |
| `<ROOT>\pipeline\features.py` | Fbank 特征提取 + C 查找表导出（`fbank_tables.h`） |
| `<ROOT>\pipeline\build\s2_dataset\fbank_tables.h` | Hamming 窗 + 40 个 Mel 三角滤波器边界，**C 前端直接 include，禁止手抄** |

> 端侧常量以 `model_info.h` / `cmd_labels.h` 为准；若 `config.py` 改了参数，必须重跑 s2→s3→s5 重新生成，不能两边手改。

---

## 4. 模型结构契约

### 4.1 骨干（`ds_cnn_v2`，定义见 `models.py`）

- 输入：`[B, 1, T, 40]`（通道 1，帧数 T，40 维 Mel）
- Stem：Conv2d(1→24, 3×3, stride=(2,2), pad=1, 无偏置) → BN → ReLU
- 3 个深度可分离卷积块，通道 `24→48→64→96`，块 stride：
  - 块 1：(2,2)；块 2：(2,2)；块 3：(2,1)
  - 每块：DW 3×3 → BN → ReLU → PW 1×1 → BN → ReLU
- 池化：`mean_energy`（全局均值 + 全局二阶矩 E[x²]，concat 成 `2×96` 维）
- 嵌入：Linear(192→128) → ReLU → Dropout(0.1)
- 三个 Linear 头：room(128→6)、action(128→5)、param(128→7)

### 4.2 输出 blob（ncnn，见 `deploy.json`）

| 角色 | blob 名 | 长度（类别数） | 对应头 |
| --- | --- | --- | --- |
| 输入 | `in0` | — | fbank 特征 Mat |
| 房间 | `out0` | 6 | `head_room` |
| 动作 | `out1` | 5 | `head_action` |
| 参数 | `out2` | 7 | `head_param` |

> 若在别的 ncnn 版本上重新转换，blob 名可能变化；用 Netron 打开 `.param` 核对，或在 s5 用 `--output-blobs` 指定。

### 4.3 类别编号表（顺序即 id，不可打乱）

**房间 `out0`（6 类，INVALID=5）**

| id | code | 中文名 |
| --- | --- | --- |
| 0 | master_bed | 主卧 |
| 1 | living | 客厅 |
| 2 | dining | 餐厅 |
| 3 | corridor | 走廊 |
| 4 | second_bed | 次卧 |
| 5 | — | 无效指令（INVALID_ROOM） |

**动作 `out1`（5 类，INVALID=4）**

| id | code | 中文名 |
| --- | --- | --- |
| 0 | open | 开灯 |
| 1 | close | 关灯 |
| 2 | brighten | 调亮度 |
| 3 | set_mode | 切模式 |
| 4 | — | 无效指令（INVALID_ACTION） |

**参数 `out2`（7 类，INVALID=6）**

| id | code | 中文名 |
| --- | --- | --- |
| 0 | none | 无参数 |
| 1 | brighter | 调亮 |
| 2 | dimmer | 调暗 |
| 3 | night | 夜灯 |
| 4 | day | 日灯 |
| 5 | warm | 暖光 |
| 6 | — | 无效指令（INVALID_PARAM） |

### 4.4 动作-参数强绑定矩阵（`VALID_BIND` / `vc_bind_allowed`）

| 动作 id | 动作 | 允许的参数 id |
| --- | --- | --- |
| 0 | 开灯 | 0（无参数） |
| 1 | 关灯 | 0（无参数） |
| 2 | 调亮度 | 1（调亮）、2（调暗） |
| 3 | 切模式 | 3（夜灯）、4（日灯）、5（暖光） |
| 4 | INVALID | 无 |

---

## 5. 输入张量契约（端侧喂给模型的东西）

### 5.1 音频前端（必须与 `features.py` 严格一致）

| 项 | 值 |
| --- | --- |
| 采样率 / 位深 / 声道 | 16,000 Hz / 16 bit PCM / 单声道 |
| 预加重系数 | 0.97 |
| 帧长 / 帧移 | 400 点（25 ms）/ 160 点（10 ms） |
| 窗函数 | Hamming（系数表见 `fbank_tables.h`） |
| FFT 点数 | 512 |
| 功率谱 | `|X|² / 512` |
| Mel 维数 / fmin / fmax | 40 / 20 Hz / 7,600 Hz（三角滤波器边界见 `fbank_tables.h`） |
| 取对数 | `ln(max(x, 1e-10))` |
| 归一化 | 整句 CMVN：`(x - mean) / (std + 1e-5)`，均值/方差对**有效帧**统计；当前配置 `cmvn="frame"`（逐帧去跨带均值，详见 `config.py` 注释） |

### 5.2 帧数与补齐（最容易踩坑的一条）

- 窗口上限 `max_frames = 390`（当前 s5 产物；576 版本见 §9），即 3.9 s；超过则尾部截断。
- **长度按桶对齐**：有效帧数向上取整到 `length_bucket = 32` 帧（0.32 s）的整数倍；桶内多余帧补**归一化静音值**
  `s = (ln(1e-10) - mean) / (std + 1e-5)`，**不是 0**。
  > 0 在 CMVN 域代表「本句平均能量帧」，补 0 等于往句尾塞噪声；池化（mean+energy）对 T 敏感，训练/PC 验证/端侧必须喂同一个 T，否则同一句话会落到两套池化特征上（实测掉约 9 个百分点）。
- 传给 ncnn 的 `Mat` 布局：`ncnn::Mat(w=40, h=frames, c=1)`，内存顺序与训练 `[1, 1, T, 40]` 一致；`h` 用补齐后的帧数。
- 模型对任意帧数都能跑（stem/池化不绑尺寸）；`pnnx` 转换时按定长 shape 导出，图内算子不绑死尺寸，运行时按输入 `h` 重算。

### 5.3 推理调用形态（C 接口，见 `cmd_model.h`）

```c
/* fbank: [frames, 40] 的 float 特征，已完成整句 CMVN；frames 已按 32 帧桶补齐 */
vc_result_t vc_model_infer(const float *fbank, int frames);
```

返回 `vc_result_t`（字段含义见 `cmd_model.h`）：`valid / room_id / action_id / param_id / confidence / room_conf / action_conf / param_conf / binding_fixed / frames / infer_us`。

---

## 6. 输出后处理契约（与 `slots.py::decode_result` 同义）

1. 三个头分别做 softmax（减去最大 logit 防溢出）。
2. room、action 取全局 argmax 及对应概率。
3. **结构化解码**（`structured=True`，默认开启）：action 确定后，param 只在
   `VALID_BIND[action] ∪ {INVALID_PARAM}` 子集内取 argmax；**置信度仍用原始 softmax 概率，不做子集归一化**（阈值是在原始概率刻度上调的，重归一化会偷偷放松阈值）。
4. 综合置信度 `confidence = min(room_conf, action_conf, param_conf)`。
5. 判为无效（`valid=0`）的条件，任一命中即拒绝：
   - 任一头 argmax 落到 INVALID 类（room=5 / action=4 / param=6）；
   - 任一头置信度 < 阈值（见 §7）；
   - （兜底）结构化解码关闭时，动作-参数绑定非法则退化为 param=0 并标记 `binding_fixed=1`。
6. 其余情况 `valid=1`，把 `(room_id, action_id, param_id)` 映射到灯控协议。

---

## 7. 阈值与解码常量（当前产物值，见 `model_info.h`）

| 常量 | 值 | 说明 |
| --- | --- | --- |
| `VC_THRESHOLD_ROOM` | 0.55 | 房间头接受阈值 |
| `VC_THRESHOLD_ACTION` | 0.55 | 动作头接受阈值 |
| `VC_THRESHOLD_PARAM` | 0.55 | 参数头接受阈值 |
| `VC_DECODE_STRUCTURED` | 1 | 参数头是否在合法子集内解码 |
| `VC_INPUT_BUCKET` | 32 | 帧数桶粒度（帧） |
| `VC_INPUT_T` | 390 | 窗口上限（帧），推理按实际 frames 动态传入 |
| `VC_INPUT_F` | 40 | Mel 维数 |
| `VC_ENABLE_ESP_NN` | 1 | 是否启用 ESP-NN 加速（port 不支持时改 0） |

> 阈值尚未最终定死：当前负样本是 TTS 合成，未覆盖真实麦克风的混响/远场/电视声；真机采 30~50 条后再定阈值，`model_info.h` 三个阈值同步改。阈值扫描参考 `pipeline/README.md` 与 `s4_fp32_1677\metrics.json` 的 `thr_sweep`。

---

## 8. 资源预算与实时性（ESP32-S3，见 `deploy.json` / `REPORT.md`）

| 项 | 占用 | 预算 | 结论 |
| --- | --- | --- | --- |
| 权重（Flash，int8 + param 文本） | 约 51.1 KB（int8 bin 42,912 B + param 1,511 B） | 8 MB | OK |
| PSRAM 推理 arena（lightmode 估算，含双缓冲余量） | 约 299.5 KB | 8 MB | OK |
| SRAM 静态占用（输入缓冲 + 建议任务栈） | 约 78.8 KB | 512 KB | OK |
| 峰值激活层 | `stem`，93,600 元素（fp32 374.4 KB / int8 93.6 KB） | — | 上板用 int8 那份，不必为激活开 PSRAM |

- 计算量：满窗 390 帧约 **3.91 M MAC**；典型 237 帧约 **2.33 M MAC**；1.5 s 短句约 **1.54 M MAC**；每帧约 10,021 MAC。
- 静态输入缓冲 `g_input_buf`：`VC_INPUT_T × VC_INPUT_F × 4` ≈ 61 KB（BSS，**不要放任务栈**）。
- 建议主任务栈 ≥ 16 KB（`VC_TASK_STACK_BYTES`）；推理调用可放到独立任务。
- ncnn 配置（`cmd_model.cpp`）：`lightmode=1`、单线程；S3 双核可按需改 `num_threads=2`。

### 已知精度（当前 s5 对应的 390 帧模型，test 集）

来源：`s4_fp32_1677\metrics.json`（ncnn FP32，与 torch 对拍）

| 指标 | 值 |
| --- | --- |
| 三头全对（joint_valid_acc，有效指令，不卡阈值） | 94.01% |
| 端到端（有效指令，经阈值+绑定后可执行且全对） | 90.91% |
| 假接受率（负样本误判） | 0.0% |
| 假拒绝率（有效指令被阈值拒） | 7.02% |
| ncnn 与 torch 最大概率差 | 0.000357 |
| 平均帧数 / 平均 MAC | 237 帧 / 2.39 M |

> 指标口径说明见 `pipeline/README.md`：`e2e_acc` 分母含负样本，上限为 `1 - 负样本比例`，不要与 `joint_valid_acc` 直接比较。

---

## 9. 模型版本清单（集成前先确认用哪一个）

`build\` 下存在多个训练/量化产物，**不要混用不同窗口/配方的 checkpoint 与转换产物**。

| 目录 | 窗口上限 | cmvn | 说明 | test 三头全对(有效) | 产物时间 |
| --- | --- | --- | --- | --- | --- |
| `s3_train\` | 390 帧 | frame | **当前 s5 int8 / ncnn 对拍所用模型**；`model.pt` | 87.11%（该目录 meta 口径） | 2026-12-12 |
| `s3_train_v576\` | 576 帧 | frame | 5.76 s 窗口，`best_model.pth` + `model.pt` | 84.54% | 2026-12-13 |
| `s3_train_v576_global\` | 576 帧 | global | 对照实验（全局标量 CMVN，实测逊于 frame） | 82.59% | 2026-12-16 |
| `s3_train_v576_s7\` | 576 帧 | frame | 另一对照（s7 采集口径） | 81.37% | 2026-12-16 |
| `s5_deploy\` | 390 帧 | frame | 唯一已量化+ncnn 转换产物（int8 + FP32） | 见 §8 | 2026-12-02 |

要点：
- 旧 390 窗口会截掉慢速/小声句尾的参数词；576 窗口覆盖 98.2% 语料，但当前 576 版本**还没走 s5 重新量化**。
- 若要上 576 版本：重跑 `s5_quant_deploy.py`（pnnx 输入 shape 相应改为 `[1,1,576,40]`），再用 `s4_verify_pc.py --backend ncnn` 对拍，确认与 torch 概率差 < 0.02、精度下降 ≤ 2%。
- 架构（`ds_cnn_v2`、通道数、头维度、类别表）各版本一致，区别只在窗口上限、cmvn 粒度与训练配方。

---

## 10. 集成步骤（按顺序）

1. **准备 ncnn**：在 ESP-IDF 工程中加入带 ESP-NN 后端的 ncnn 组件（`idf.py add-dependency espressif/ncnn`，或自行交叉编译）。
2. **拷贝组件**：把 `build\s5_deploy\esp32\` 整个目录拷到工程 `components\voice_cmd\`（或任意 component 目录）。
3. **模型文件入 Flash**：在 `CMakeLists.txt` 中加入嵌入：

   ```cmake
   idf_component_register(
       SRCS "cmd_model.cpp"
       INCLUDE_DIRS "."
       REQUIRES ncnn
       EMBED_FILES "model_int8.param" "model_int8.bin"
   )
   ```

   把 `model_int8.param` / `model_int8.bin` 放到组件目录；运行时用 `vc_model_init_mem()` 传指针（函数内部给 param 补 `\0`，权重 XIP 执行，不占 PSRAM）。也可先用 `vc_model_init_file()` 从 SPIFFS/LittleFS/SD 加载调试。
4. **接前端**：自行实现麦克风采集 → 重采样到 16 kHz 单声道 16 bit → 按 §5.1 提 Fbank → 整句 CMVN → 按 §5.2 桶补齐，得到 `[frames, 40]` float 数组。
   - 采集侧**不要做块级固定增益**：峰值归一到 -6 dBFS 即可，避免削波；模型用整句 CMVN，绝对电平不影响特征。
   - 前端数值对齐先用 `s2_dataset\ref\ref.wav` 对 `ref_feat.npy`（允许 1e-3 量级浮点误差），再谈模型精度。
5. **调用推理**：

   ```c
   #include "cmd_model.h"

   extern const uint8_t model_int8_param_start[] asm("_binary_model_int8_param_start");
   extern const uint8_t model_int8_param_end[]   asm("_binary_model_int8_param_end");
   extern const uint8_t model_int8_bin_start[]   asm("_binary_model_int8_bin_start");
   extern const uint8_t model_int8_bin_end[]     asm("_binary_model_int8_bin_end");

   void app_main(void)
   {
       int ret = vc_model_init_mem(
           model_int8_param_start, model_int8_param_end - model_int8_param_start,
           model_int8_bin_start,   model_int8_bin_end - model_int8_bin_start);
       if (ret != 0) { /* init failed */ return; }

       int frames = 0;
       float *feat = voice_frontend_capture(&frames);   /* 自己的前端 */
       vc_result_t r = vc_model_infer(feat, frames);

       if (r.valid) {
           /* r.room_id / r.action_id / r.param_id 映射到灯控协议 */
       } else {
           /* 低置信度 / 无效类，忽略 */
       }
   }
   ```

6. **menuconfig**：开启 PSRAM（建议 8 MB）；推理任务栈 ≥ 16 KB。
7. **真机验证**：先跑几条已知命令核对 `vc_room_labels / vc_action_labels / vc_param_labels` 输出；再按 §11 做对拍与统计。

---

## 11. 校验清单（集成完成后逐项确认）

- [ ] **前端对齐**：`ref.wav` 提特征与 `ref_feat.npy[:valid_frames]` 逐帧误差 ≤ 1e-3；`valid_frames=150` 之后是静音填充，不是 0。
- [ ] **模型加载**：`vc_model_init_mem` 返回 0；`ex.extract` 三个 blob 都成功。
- [ ] **blob 名**：`in0 / out0 / out1 / out2` 与 `.param` 一致；若 `ex.extract` 返回非 0，用 Netron 核对实际 blob 名。
- [ ] **变长一致性**：同一段语音满窗与短窗（按桶）推理，三头概率差应 < 2e-4；ncnn 与 torch 最大概率差 < 0.02。
- [ ] **结构化解码**：调亮度动作不会出夜灯/日灯/暖光；切模式不会出调亮/调暗。
- [ ] **拒绝路径**：静音/噪声/无关人声三头至少一头落到 INVALID 或低于阈值，`valid=0`。
- [ ] **资源**：Flash 权重、PSRAM arena、SRAM 静态占用符合 §8 预算；无栈溢出。
- [ ] **实时性**：串口读 `vc_model_last_us()`，典型句推理耗时满足产品延迟预算；`infer_us` 随帧数线性变化。
- [ ] **阈值复核**：真机 30~50 条录音后，按置信度分布复核 §7 三个阈值，必要时同步改 `model_info.h`。

### PC 侧复现/对拍命令（Python 环境）

```bash
# 全链路冒烟（无 torch/ncnn 也能跑，surrogate 仅验证数据流）
python pipeline/verify_all.py

# PC 验证（ncnn / torch / surrogate 自动探测）
python pipeline/s4_verify_pc.py --backend auto --split test

# 单条/批量推理
python pipeline/s6_infer.py path/to/命令.wav
python pipeline/s6_infer.py path/to/wav_dir --format json --out pipeline/build/infer.json

# 量化模型上板前 ncnn 推理
python pipeline/s6_infer.py a.wav --backend ncnn \
    --param pipeline/build/s5_deploy/model_int8.param \
    --bin   pipeline/build/s5_deploy/model_int8.bin
```

---

## 12. 已知限制与注意事项

1. **真机前端对齐是上板前最容易翻车的一步**：先做 `ref/` 特征数值对齐，再核对模型精度。
2. **训练语料为合成语音**（edge/CosyVoice TTS + 波形域增强），真实房间混响、远场、电视声未完全覆盖；真机置信度可能整体偏低，需域适配或重标定阈值。
3. **C++ 模板仅做过语法/接口检查**：本机无 xtensa 工具链，未执行 `-fsyntax-only`；尚未链接真实 ncnn、未上板跑过，真实精度与耗时需在 S3 环境补测。
4. **`use_esp_nn` 报错**：port 无该字段时，把 `model_info.h` 的 `VC_ENABLE_ESP_NN` 改为 0。
5. **单任务假设**：`g_net` / `g_input_buf` 为静态单实例；多任务调用需自行加锁或改用 PSRAM 缓冲。
6. **超长句兜底**：线上 VAD 最长 `max_frames` 强制断句；断句后仍判为截断的句子一律拒识，不猜后半句。
7. **新增类别**：只改 `slots.py` 的 `ROOMS / ACTIONS / PARAMS / VALID_BIND`，类别数、C 标签、绑定矩阵、数据生成自动跟随；随后从 s1 增量重跑 s2→s3→s5，不要手改 C 头文件。
8. **不要混用产物**：不同窗口/配方的 `.pt`、`.param/.bin`、`fbank_tables.h`、`meta.json` 必须来自同一次流水线运行。

---

## 附录 A. 关键文件路径速查

```
<ROOT>\pipeline\
├── config.py                         # 全局配置（特征/模型/阈值/预算）
├── slots.py                          # 类别表 + 绑定矩阵 + 解码
├── models.py                          # DS-CNN 三头模型结构
├── features.py                       # Fbank 提取 + C 表导出
├── esp32\                            # 静态 C 组件模板
└── build\
    ├── s2_dataset\
    │   ├── meta.json                  # 数据/特征/类别/划分元信息
    │   ├── fbank_tables.h            # 窗 + Mel 滤波器 C 表
    │   └── ref\ref.wav / ref_feat.npy / ref.json   # 前端对齐参考
    ├── s3_train\                      # 390 帧训练产物（当前 s5 源头）
    │   ├── model.pt
    │   └── model_meta.json
    ├── s3_train_v576\                 # 576 帧训练产物（待重新量化）
    ├── s4_fp32_1677\metrics.json      # ncnn vs torch 对拍指标
    └── s5_deploy\
        ├── model_int8.param / .bin    # ★ 上板成品（int8）
        ├── model.ncnn.param / .bin    # FP32 ncnn（对拍）
        ├── model.pt / model_meta.json
        ├── deploy.json                # blob 名/体积/MAC/预算
        ├── REPORT.md                  # 量化与预算报告
        ├── calib\ / calib_npy\       # 校准集（不上板）
        └── esp32\                     # 生成的 IDF 组件（含 model_info.h / cmd_labels.h）
```

## 附录 B. 复现量化命令（若需重新转换/量化）

```powershell
# 工作目录：<ROOT>\pipeline\build\s5_deploy
# 1) TorchScript -> ncnn（inputshape 按当前窗口填写）
pnnx model.pt inputshape=[1,1,390,40] fp16=0

# 2) 生成量化表（实测激活范围）
python <ROOT>\pipeline\gen_table.py --dir . --out model.table

# 3) int8 量化
ncnn2int8 model.ncnn.param model.ncnn.bin model_int8.param model_int8.bin model.table
```

工具链位置：`tool\pnnx-20261020-windows\pnnx.exe`、`tool\ncnn-20261020-windows-vs2019\x64\bin\ncnn2int8.exe`（脚本会自动在 PATH 和 `tool/` 下查找）。
