/*
 * ESP32 端语音指令推理实现。
 *
 * 依赖：
 *   - ESP-IDF v5.x
 *   - 带 ESP-NN 后端的 ncnn 组件（espressif/ncnn 或自编译 port）
 *
 * 说明：
 *   - 输入只含有效帧（整句 CMVN 之后），C 侧按 frames 动态构造 ncnn::Mat，
 *     不再零填充：短句算力随时长下降，且空白帧不会被当成「均值能量帧」；
 *   - 参数头在「动作允许的参数子集」内取 argmax（结构化解码，零算力）；
 *   - 模型文件建议烧进 Flash 分区（XIP），用 vc_model_init_mem 加载；
 *   - 输入缓冲是 static，单任务调用；多任务请自己加锁或改用 PSRAM 缓冲。
 */
#include "cmd_model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cmd_labels.h"
#include "model_info.h"
#include "net.h"

#if defined(ESP_PLATFORM) || defined(ESP32)
#include "esp_timer.h"
#define VC_HAS_TIMER 1
#else
#define VC_HAS_TIMER 0
#endif

static ncnn::Net g_net;
static int g_ready = 0;
static unsigned int g_last_us = 0;

/* [VC_INPUT_T, VC_INPUT_F] float：330 帧 52.8 KB。
 * 这是「窗口上限」的扩容缓冲，实际只用前 frames 帧，不要放任务栈上。 */
static float g_input_buf[VC_INPUT_T * VC_INPUT_F];

static unsigned int vc_now_us(void)
{
#if VC_HAS_TIMER
    return (unsigned int)esp_timer_get_time();
#else
    return 0;
#endif
}

unsigned int vc_model_last_us(void)
{
    return g_last_us;
}

static int vc_configure_net(void)
{
    g_net.opt.lightmode = 1;        /* 内存复用，降低峰值 PSRAM 占用 */
    g_net.opt.num_threads = 1;      /* ESP32-S3 双核时可按需改成 2 */
#if VC_ENABLE_ESP_NN
    /* 乐鑫 ESP-NN 硬件加速；如果你的 ncnn port 没有该字段，
     * 把 model_info.h 里的 VC_ENABLE_ESP_NN 改成 0。 */
    g_net.opt.use_esp_nn = 1;
#endif
    return 0;
}

int vc_model_init_mem(const void *param_blob, size_t param_size,
                      const void *bin_blob, size_t bin_size)
{
    if (param_blob == NULL || bin_blob == NULL || param_size == 0 || bin_size == 0) {
        return -1;
    }
    vc_model_release();
    vc_configure_net();

    /* load_param_mem 只接受 C 字符串；这里自己补 '\0'，
     * 这样 EMBED_FILES 出来的二进制块（不带结尾 0）也能直接用。 */
    char *param_text = (char *)malloc(param_size + 1);
    if (param_text == NULL) {
        return -4;
    }
    memcpy(param_text, param_blob, param_size);
    param_text[param_size] = '\0';

    int ret = g_net.load_param_mem(param_text);
    free(param_text);
    if (ret != 0) {
        return -2;
    }
    if (g_net.load_model((const unsigned char *)bin_blob, bin_size) != 0) {
        return -3;
    }
    g_ready = 1;
    return 0;
}

int vc_model_init_file(const char *param_path, const char *bin_path)
{
    if (param_path == NULL || bin_path == NULL) {
        return -1;
    }
    vc_model_release();
    vc_configure_net();

    if (g_net.load_param(param_path) != 0) {
        return -2;
    }
    if (g_net.load_model(bin_path) != 0) {
        return -3;
    }
    g_ready = 1;
    return 0;
}

void vc_model_release(void)
{
    if (g_ready) {
        g_net.clear();
    }
    g_ready = 0;
}

static void vc_softmax(const float *logits, int n, float *probs)
{
    float max_logit = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    if (sum <= 0.0f || !isfinite(sum)) {
        for (int i = 0; i < n; ++i) {
            probs[i] = 1.0f / (float)n;
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        probs[i] /= sum;
    }
}

static int vc_argmax(const float *probs, int n, float *out_conf)
{
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (probs[i] > probs[best]) {
            best = i;
        }
    }
    if (out_conf != NULL) {
        *out_conf = probs[best];
    }
    return best;
}

/* 在「动作允许的参数集合 ∪ 无效类」内取 argmax。
 * 与 slots.py::decode_result(structured=True) 完全同义：
 * 光影灯做亮度调节时不可能同时给色温，把这种结构性先验直接写进解码器，
 * 不增加任何算力，只把端到端可执行率抬上去。
 * 注意置信度仍取原始 softmax 概率，不做子集归一化 —— VC_THRESHOLD_PARAM
 * 是在原始概率刻度上调出来的，重归一化等于偷偷放松阈值。 */
static int vc_argmax_param_subset(const float *probs, int n, int action_id,
                                  float *out_conf)
{
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (i == VC_INVALID_PARAM || vc_bind_allowed[action_id][i]) {
            if (best < 0 || probs[i] > probs[best]) {
                best = i;
            }
        }
    }
    if (best < 0) {                       /* 该动作没有任何合法参数：退回全局 argmax */
        return vc_argmax(probs, n, out_conf);
    }
    if (out_conf != NULL) {
        *out_conf = probs[best];
    }
    return best;
}

vc_result_t vc_model_infer(const float *fbank, int frames)
{
    vc_result_t result;
    memset(&result, 0, sizeof(result));
    result.room_id = -1;
    result.action_id = -1;
    result.param_id = -1;

    if (!g_ready || fbank == NULL || frames <= 0) {
        return result;
    }

    int copy_frames = frames < VC_INPUT_T ? frames : VC_INPUT_T;
    /* 只搬有效帧：不做 memset，也不构造定长 Mat。
     * 定长输入会让 1.3 s 的短句白算 60% 的卷积，这里按 frames 精确计算。 */
    memcpy(g_input_buf, fbank,
           (size_t)copy_frames * VC_INPUT_F * sizeof(float));

    /* ncnn::Mat(w=F, h=T, c=1)，与训练时 [1, 1, T, F] 的内存布局一致；
     * T 是动态的，ncnn 会按 h 重新推导每层输出尺寸。 */
    ncnn::Mat input(VC_INPUT_F, copy_frames, (void *)g_input_buf);

    unsigned int t0 = vc_now_us();

    ncnn::Extractor ex = g_net.create_extractor();
    if (ex.input(VC_INPUT_BLOB, input) != 0) {
        return result;
    }

    ncnn::Mat room_out;
    ncnn::Mat action_out;
    ncnn::Mat param_out;
    if (ex.extract(VC_BLOB_ROOM, room_out) != 0
        || ex.extract(VC_BLOB_ACTION, action_out) != 0
        || ex.extract(VC_BLOB_PARAM, param_out) != 0) {
        return result;
    }

    g_last_us = vc_now_us() - t0;
    result.infer_us = g_last_us;
    result.frames = copy_frames;

    if (room_out.w < VC_NUM_ROOMS || action_out.w < VC_NUM_ACTIONS
        || param_out.w < VC_NUM_PARAMS) {
        return result;
    }

    float room_probs[VC_NUM_ROOMS];
    float action_probs[VC_NUM_ACTIONS];
    float param_probs[VC_NUM_PARAMS];

    vc_softmax((const float *)room_out.data, VC_NUM_ROOMS, room_probs);
    vc_softmax((const float *)action_out.data, VC_NUM_ACTIONS, action_probs);
    vc_softmax((const float *)param_out.data, VC_NUM_PARAMS, param_probs);

    result.room_id = vc_argmax(room_probs, VC_NUM_ROOMS, &result.room_conf);
    result.action_id = vc_argmax(action_probs, VC_NUM_ACTIONS, &result.action_conf);

#if VC_DECODE_STRUCTURED
    /* 动作已定，参数只在合法子集里挑；无效类仍然保留，
     * 这样「模型认为根本没说参数」依然能被判成无效指令。 */
    if (result.action_id >= 0 && result.action_id < VC_NUM_ACTIONS) {
        result.param_id = vc_argmax_param_subset(param_probs, VC_NUM_PARAMS,
                                                result.action_id,
                                                &result.param_conf);
    } else {
        result.param_id = vc_argmax(param_probs, VC_NUM_PARAMS, &result.param_conf);
    }
#else
    result.param_id = vc_argmax(param_probs, VC_NUM_PARAMS, &result.param_conf);
#endif

    result.confidence = fminf(result.room_conf,
                              fminf(result.action_conf, result.param_conf));

    /* 无效类（负样本）过滤 */
    if (result.room_id == VC_INVALID_ROOM
        || result.action_id == VC_INVALID_ACTION
        || result.param_id == VC_INVALID_PARAM) {
        return result;
    }

    /* 置信度阈值过滤 */
    if (result.room_conf < VC_THRESHOLD_ROOM
        || result.action_conf < VC_THRESHOLD_ACTION
        || result.param_conf < VC_THRESHOLD_PARAM) {
        return result;
    }

    /* 动作-参数强绑定后处理：结构化解码开启时这里不会命中，
     * 保留是为了让老模型（VC_DECODE_STRUCTURED=0）仍能安全退化。 */
    if (!vc_bind_allowed[result.action_id][result.param_id]) {
        result.param_id = 0;
        result.binding_fixed = 1;
    }

    result.valid = 1;
    return result;
}
