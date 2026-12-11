/*
 * ESP32 端语音指令推理接口（ncnn + ESP-NN）。
 *
 * 由技能5 复制到 build/s5_deploy/esp32/，与自动生成的
 * cmd_labels.h / model_info.h 一起编译。
 */
#ifndef VC_CMD_MODEL_H
#define VC_CMD_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int valid;              /* 1=可执行；0=低置信度/无效类/模型未初始化 */
    int room_id;            /* -1 表示不可用 */
    int action_id;
    int param_id;
    float confidence;       /* 三头 softmax 最大概率的最小值 */
    float room_conf;
    float action_conf;
    float param_conf;       /* 结构化解码时也是原始 softmax 概率（未做子集归一化） */
    int binding_fixed;      /* 1=动作-参数不匹配，已退化为「无参数」 */
    int frames;             /* 实际参与推理的帧数（截断后） */
    unsigned int infer_us;  /* 本次 ncnn 前向耗时（微秒；无定时器时为 0） */
} vc_result_t;

/* 从内存加载：param_blob 不需要以 '\0' 结尾，函数内部会补。
 * 典型做法：把 model_int8.param / model_int8.bin 用 EMBED_FILES 放进
 * Flash，运行时直接传指针，避免先拷贝到 PSRAM。 */
int vc_model_init_mem(const void *param_blob, size_t param_size,
                      const void *bin_blob, size_t bin_size);

/* 从文件系统（SPIFFS / LittleFS / SD）加载。 */
int vc_model_init_file(const char *param_path, const char *bin_path);

void vc_model_release(void);

/* 输入 fbank：[frames, VC_INPUT_F] 的 float 特征，已完成整句 CMVN。
 * frames 必须是 VC_INPUT_BUCKET（默认 32）的整数倍：前端把有效帧数向上取整到桶，
 * 多出来的部分填归一化静音值，**不要填 0**。
 * 静音值口径见 fbank_tables.h：VC_FBANK_CMVN_BAND=1 时逐 Mel 维归一化，
 * 每个频带填自己的 s[i] = (log(1e-10)-mean[i])/(std[i]+1e-5)；
 * =0 时退回标量 s = (log(1e-10)-mean)/(std+1e-5)。
 * 为什么按桶：池化（mean+energy）对时间长度敏感，训练/PC 验证/端侧必须喂同一个 T，
 * 否则同一句话会落到两套池化特征上（实测掉 9 个百分点）。
 * 本函数按 frames 动态构造 ncnn::Mat，不补零，算力随时长线性变化；
 * frames > VC_INPUT_T 时截断到 VC_INPUT_T（窗口上限）。
 * 返回结构体按值传递，内部不使用动态内存。 */
vc_result_t vc_model_infer(const float *fbank, int frames);

/* 最近一次前向的耗时（微秒），便于在串口打印端到端实时性预算。 */
unsigned int vc_model_last_us(void);

#ifdef __cplusplus
}
#endif

#endif /* VC_CMD_MODEL_H */
