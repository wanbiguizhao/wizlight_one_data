# ESP32-S3 端侧推理组件（voice_cmd）

本目录是**静态模板**；运行 `python pipeline/s5_quant_deploy.py` 后，会在
`pipeline/build/s5_deploy/esp32/` 生成一份可直接放进 ESP-IDF 工程的组件，
并在其中补上两份自动生成的头文件：

| 文件 | 来源 | 说明 |
| --- | --- | --- |
| `cmd_model.h` / `cmd_model.cpp` | 本目录（静态） | ncnn 推理封装、softmax、阈值、结构化解码、耗时埋点 |
| `CMakeLists.txt` | 本目录（静态） | IDF 组件注册，依赖 `ncnn` |
| `cmd_labels.h` | s5 自动生成 | 类别中文名、`vc_bind_allowed` 绑定矩阵 |
| `model_info.h` | s5 自动生成 | 类别数、输入形状、阈值、blob 名、模型体积、栈建议 |

## 接入步骤

1. 准备带 ESP-NN 后端的 ncnn 组件（`idf.py add-dependency espressif/ncnn`
   或自行交叉编译），确认 `ncnn::Net` 的 `opt.use_esp_nn` 可用。
2. 把 `build/s5_deploy/esp32/` 整个目录拷到工程
   `components/voice_cmd/`（或任意 component 目录）。
3. 模型文件建议烧进 Flash 分区并用 `EMBED_FILES` 嵌入。把组件的
   `CMakeLists.txt` 改成：

   ```cmake
   idf_component_register(
       SRCS "cmd_model.cpp"
       INCLUDE_DIRS "."
       REQUIRES ncnn
       EMBED_FILES "model_int8.param" "model_int8.bin"
   )
   ```

   然后用 `vc_model_init_mem()` 直接传指针（函数内部会给 param 补 `\0`），
   权重 XIP 执行，不占 PSRAM。也可以先用
   `vc_model_init_file("/spiffs/model_int8.param", "...bin")` 从文件系统加载。
4. 在 `menuconfig` 里开启 PSRAM（建议 8 MB），并把调用推理的任务栈设到
   `VC_TASK_STACK_BYTES`（默认 16 KB）以上。

## 调用示例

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
    if (ret != 0) {
        ESP_LOGE("voice", "model init failed: %d", ret);
        return;
    }

    /* feat 为 [frames, 40] 的 fbank，已做整句 CMVN；frames 已补到 32 帧的整数倍 */
    int frames = 0;
    float *feat = voice_frontend_capture(&frames);   /* 你自己的麦克风前端 */
    vc_result_t r = vc_model_infer(feat, frames);    /* 按 frames 动态算 */

    if (r.valid) {
        ESP_LOGI("voice", "room=%s action=%s param=%s conf=%.2f frames=%d infer=%uus",
                 vc_room_labels[r.room_id],
                 vc_action_labels[r.action_id],
                 vc_param_labels[r.param_id], r.confidence,
                 r.frames, r.infer_us);
        /* 这里把 r.room_id / r.action_id / r.param_id 映射到灯控协议 */
    } else {
        ESP_LOGI("voice", "ignored, conf=%.2f", r.confidence);
    }
    ESP_LOGI("voice", "last forward: %u us", vc_model_last_us());
}
```

## 前端的硬性对齐要求

麦克风前端必须与 `pipeline/features.py` 完全一致，否则精度会断崖式下跌：

- 16 kHz、单声道、16 bit；
- 预加重 0.97；
- 帧长 400 点（25 ms）、帧移 160 点（10 ms）、Hamming 窗（表见 `fbank_tables.h`）；
- 512 点 FFT，功率谱取 `|X|^2 / 512`；
- 40 维 Mel，`fmin=20 Hz`、`fmax=7600 Hz`，三角滤波器边界见 `fbank_tables.h`；
- `log(max(x, 1e-10))`；
- 整句 CMVN：`(x - mean) / (std + 1e-5)`，均值/方差对**有效帧**统计；
- **按桶对齐帧数**：把有效帧数向上取整到 `VC_INPUT_BUCKET`（默认 32 帧 = 0.32 s）的整数倍，
  多出来的部分补 `s = (log(1e-10) - mean)/(std + 1e-5)` 这个静音值（**不是 0**），
  再把补齐后的 `frames` 传给 `vc_model_infer`，内部按它构造
  `ncnn::Mat(w=VC_INPUT_F, h=frames)`。`VC_INPUT_T`（默认 330 = 3.3 s）只是缓冲上限。
  为什么必须按桶：池化是 `mean+energy`（对时间长度敏感），训练、PC 验证、端侧必须喂
  **同一个 T**；训练补到 batch 最长、推理不补，会让同一句话落到两套池化特征上。
  0 在 CMVN 域代表「本句平均能量帧」，补 0 会被当成真实声音。

`pipeline/build/s2_dataset/ref/` 里有同一段 wav 的 Python 特征参考，
可以先用它逐帧对齐 C 前端，再谈模型精度。

`pipeline/build/s2_dataset/ref/` 里有同一段 wav 的 Python 特征参考，
可以先用它逐帧对齐 C 前端，再谈模型精度。

## 常见问题

- **`opt.use_esp_nn` 编译报错**：你的 ncnn port 没有该字段，把
  `model_info.h` 里的 `VC_ENABLE_ESP_NN` 改成 0，或换用带 ESP-NN 的 port。
- **`ex.extract` 返回非 0**：pnnx 转换后的输出 blob 名不叫 `room/action/param`。
  用 `pnnx` 的日志或 Netron 打开 `.param` 确认，然后重新运行
  `s5_quant_deploy.py --output-blobs 实际名字1,实际名字2,实际名字3`。
- **栈溢出**：`vc_model_infer` 内有 `VC_INPUT_T × VC_INPUT_F × 4` 字节的静态输入缓冲
  （默认 330 帧约 52.8 KB，BSS，不占栈），
  但 ncnn 推理本身仍需栈；主任务栈建议 ≥16 KB，必要时把调用放到独立任务。
- **想省算力**：`frames` 越小越快（按 32 帧一档，1.5 s 的句子只花满窗约 46% 算力）；
  如果还想再省，在 VAD 侧控制最长句（比如 2.5 s 内必须闭合），精度和延迟都会更稳。
- **参数被结构化解码改写**：`VC_DECODE_STRUCTURED=1` 时，参数只在
  `vc_bind_allowed[action]` 允许的集合（加 INVALID）里选；想回到老行为把它改成 0。
- **置信度普遍偏低**：先确认前端对齐，再按技能4 的 `predictions.csv` 调整
  `model_info.h` 里的三个阈值，不要只调一个。

