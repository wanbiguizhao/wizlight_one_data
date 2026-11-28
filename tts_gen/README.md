# CosyVoice3 语气扩增：把 `data/template.csv` 变成多语气 wav 数据集

输入：`../data/template.csv`（文本阶段产物，只取 `text` 列）；输出：同一条文本的 3~5 条不同语气/语速/音量/风格音频 + 一份 manifest 对照表。

本目录是流水线的第二阶段，和文本阶段 `../text_gen/` **完全隔离**：不 import 对方模块，只通过 `data/` 目录交接文件。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `tts_config.py` | 全部配置：模型路径、参考音色池、扩增条数、指令族权重、音频参数、路径锚点 |
| `instruct_pool.py` | 语气指令池 + 分层抽样（纯 stdlib，可单独跑 `python tts_gen/instruct_pool.py` 看池子）。**不是测量脚本，主流程依赖它** |
| `tts_cosyvoice3.py` | 主流程：读 csv → 扩增计划 → 调模型 → 落 wav + manifest + failed + stats |
| `tts_fast.py` | 在 `tts_cosyvoice3.py` 之上一层加速控制：nfe/cfg/采样率/CUDA Graph/并发/派发顺序/分块计时 |
| `bench.py` | 唯一性能测量入口：分段计时（prep/llm/token2wav/flow/hift/save）+ GPU 采样 + 形状分布 + 能力探测，结果写 `bench_out/*.json` |
| `refs/` | 参考音色 wav 放这里（空目录，需要你自己放） |
| `wav_cosyvoice3/` | `tts_cosyvoice3.py` 的产物目录；`tts_fast.py` 默认写 `wav_cosyvoice3_fast/` |

> `bench.py` 合并了此前的 `bench_phases.py`、`measure_inference.py`、`measure_inference_v2.py`、
> `prob_batch.py` 四个脚本（那四个已删除）。老命令的等价写法：`bench_phases --n/--warmup`
> 直接对应 `bench.py --n/--warmup`；`prob_batch.py` 对应 `bench.py --probe`。

所有路径都锚定到文件自身位置（`tts_config.BASE_DIR` / `PROJECT_ROOT`），**从哪个目录启动脚本都一样**，
不需要先 `cd` 到项目根。相对路径按 `tts_gen/` → 项目根 的优先级解析。

## 前置条件（只差两样东西）

**1）一个参考音色 wav（必须有）**

CosyVoice3 只有 zero-shot / cross-lingual / instruct2 三种推理方式，**没有预置音色**，
instruct2 必须拿一段参考音频当音色锚点。所以没有 `refs/*.wav` 就一条都出不来。
要求：3~10 秒、单人、干净、无 BGM、单声道，上限 30 秒（源码里 `_extract_speech_token`
有 `assert <= 30s`）。放大声点/放轻点这些指令会让模型改音量和语速，但**音色锚点还是它**。

放好之后改 `tts_gen/tts_config.py`：

```python
SPK_POOL = [
    {"id": "spk_a", "gender": "", "weight": 1.0, "prompt_wav": "refs/spk_a.wav"},
]
```

**路径怎么写（推荐相对，不用绝对）**：`prompt_wav` 写"相对 `tts_gen/` 的路径"即可，
`refs/spk_a.wav` 就是指 `tts_gen/refs/spk_a.wav`。解析规则是 `tts_gen/` → 项目根 依次尝试，
绝对路径也支持但不是必需。**manifest 里记的是你配置的原值**（如 `refs/spk_a.wav`），
绝对路径只在运行时内部用（`prompt_wav_abs`），不落盘 —— 换机器、换挂载点后 manifest 依然可追溯。

### 男声 / 女声怎么设

**CosyVoice3 没有"性别"这个参数**，也没有预置音色：性别、音高、音质全部由参考音频决定，
`instruct_list` 那 26 条指令里也没有一条能改性别。所以要做男女声，就是放**两段参考音频**：

```python
SPK_POOL = [
    {"id": "spk_female", "gender": "female", "weight": 0.5, "prompt_wav": "refs/spk_female.wav"},
    {"id": "spk_male",   "gender": "male",   "weight": 0.5, "prompt_wav": "refs/spk_male.wav"},
]
```

- `gender`（`male` / `female`）会写进 manifest 新增的 **`spk_gender` 列**，方便你后续按性别分层统计、按性别切分训练/验证集。
- 两段音频的要求相同：3~10 s、单人、干净、无 BGM、单声道、≤30 s。男声的音高和这段参考锚定，音量/语速/情绪指令只是在这之上微调。
- 每条扩增会在池里挑一个音色，`spk_id` 和 `spk_gender` 都会落进 manifest。

**选色策略 `SPK_STRATEGY`**（默认 `"coverage"`，实测数据）：

| 策略 | weight 男/女 | 实际比例 | 男女都覆盖的文本 |
| --- | --- | --- | --- |
| `coverage` | 0.5 / 0.5 | 男 50.4% / 女 49.6% | **2585 / 2585** |
| `coverage` | 0.7 / 0.3 | 男 60.4% / 女 39.6% | **2585 / 2585** |
| `weight` | 0.5 / 0.5 | 男 50.4% / 女 49.6% | 2212 / 2585 |
| `weight` | 0.7 / 0.3 | 男 70.6% / 女 29.4% | 1909 / 2585 |

读法：`coverage` 保证**每条文本都同时有男声和女声**（泛化最稳），代价是 `weight` 只能微调——
因为每条文本 3~5 条、两边都得占至少 1 条，比例被拉向 50:50。想要 7:3 就别用 `coverage`，
改成 `SPK_STRATEGY = "weight"`，但同一条文本偶尔会 4 条全是男声（约 26% 的文本只覆盖一种）。
如果音色数多于变体数（例如 4 个音色但只扩 3 条），`coverage` 也只能做到部分覆盖。

### 配 3 个音色会怎样（实测）

音色池加到 3 条时，**总音频数不变**（还是 10370，条数由 `VARIANT_WEIGHTS` 决定，与音色数无关），
变的是音色分布：

| 配置 | 每个音色的条数 | 每文本覆盖的音色数 |
| --- | --- | --- |
| coverage，等权 1/1/1 | 女 3446 (33.2%) / 男 3469 (33.5%) / 童 3455 (33.3%) | **3 个：2585/2585** |
| coverage，权重 0.6/0.2/0.2 | 女 4158 (40.1%) / 男 3095 (29.8%) / 童 3117 (30.1%) | **3 个：2585/2585** |
| weight，权重 0.6/0.2/0.2 | 女 6156 (**59.4%**) / 男 2093 (20.2%) / 童 2121 (20.5%) | 1 个：353 / 2 个：1481 / 3 个：751 |

三条结论：

1. **3 个音色能吃满 `coverage` 的全部好处**：每条文本 3~5 条 ≥ 音色数 3，所以 2585 条文本
   全都拿到了三种音色的版本。这是做说话人泛化最划算的配置（加一个音色不增加总条数，只重排归属）。
2. **`coverage` 下权重被严重稀释**：配置 0.6/0.2/0.2，实测只有 40.1/29.8/30.1。
   因为"每个音色至少占一条"是硬约束，权重只在 n=4/5 多出来的那几个名额上起作用。
   想要 6:2:2 必须用 `SPK_STRATEGY="weight"`——那才能得到 59.4/20.2/20.5。
3. **`weight` 策略的代价**：13.7%（353 条）的文本只有一种音色，29% 的文本只有两种。
   如果你在意"每句话都能覆盖三种音色"，就别用它。

边界：音色数 ≥ `VARIANT_MIN` 时 coverage 必然全覆盖；音色数 > `VARIANT_MIN`（例如 4 个音色、
但 29% 的文本只扩 3 条）就无法保证全覆盖，只能做到"尽量覆盖"。

**2）模型和代码仓库**

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
conda create -n cosyvoice python=3.10 -y
conda activate cosyvoice
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
# 只下 CosyVoice3
python -c "from modelscope import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')"
```

然后把 `tts_config.py` 的 `MODEL_DIR` 指到这个目录（或直接写 ModelScope id 让它自动下），
`COSYVOICE_ROOT` 写成 CosyVoice 仓库根目录（或设同名环境变量）。

**Windows 提示**：官方 `requirements.txt` 里的 `WeTextProcessing` 依赖 `pynini`，
Windows 上基本装不上。本脚本默认 `TEXT_FRONTEND = False`，走的是"不做文本规整"的分支，
绕开了这个依赖（CosyVoice3 本身有内置的数字/符号读法能力）。如果安装仍卡住，
最省事的做法是 WSL2 / Linux 跑。**这台机器没有 NVIDIA GPU**，0.5B 在 CPU 上能跑但很慢（见下）。

## 三条命令

以下命令在项目根目录执行（在 `tts_gen/` 里去掉 `tts_gen/` 前缀一样能跑，路径不依赖 cwd）：

```bash
# 1. 先看计划，不加载模型（秒级，用来确认扩增策略）
python tts_gen/tts_cosyvoice3.py --dry-run --limit 100

# 2. 小样本试水，确认音色/指令在你耳朵里是有效的
python tts_gen/tts_cosyvoice3.py --limit 5

# 3. 全量：2585 条唯一文本 × 3~5 = 10370 条音频（dry-run 实测平均 4.01 条/文本）
python tts_gen/tts_cosyvoice3.py
```

断点续跑、多卡分片：

```bash
python tts_gen/tts_cosyvoice3.py --resume              # 跳过已完成
python tts_gen/tts_cosyvoice3.py --shard 0/4           # 另开进程跑 1/4、2/4、3/4
```

## 常用参数

| 参数 | 含义 |
| --- | --- |
| `--dry-run` | 只生计划，不碰模型 |
| `--limit N` / `--offset N` | 取前 N 条唯一文本 / 从第 N 条开始 |
| `--shard i/n` | 按 `row_id % n == i` 切片，用于多 GPU 或长时间分批 |
| `--resume` | manifest 里有且 wav 存在就跳过 |
| `--variants 3-5` / `--variants 4` | 改扩增条数 |
| `--include-dialect` | 打开 17 种方言族（默认关，命令词数据建议关） |
| `--extra-instruct-file f.txt` | 追加自定义指令，一行一条 |
| `--speed 1.0` `--speed-jitter 0.1` | 模型内置语速与随机扰动 |
| `--text-frontend` | 启用文本规整（会把数字/符号读化，可能让 wav 与 csv 文本不一致） |
| `--fp16` | 省显存（已实测不采用，保留开关） |

## 派发顺序：为什么"一开头全是同一个声音"

`tts_fast.py` 的 `--sort` 决定作业执行顺序，三个选项：

| `--sort` | 行为 | 前 200 条的音色分布（3 音色，30576 条计划实测） |
| --- | --- | --- |
| `balanced`（默认） | 按（指令, 文本长度）归组，组内**音色轮转** | 64 / 68 / 68，三种交替 |
| `spk`（旧行为） | 按（音色, 指令, 长度）排序 | **200 / 0 / 0**，另一种音色要到第 **9868** 条才出现 |
| `none` | 按 row_id 原序 | 67 / 71 / 62 |

`spk` 模式的问题是 `spk_id` 参与首键且按字符串排序：`spk_female` < `spk_male` < `spk_male2`，
于是**整批前 1/3 全是 female**（30576 条里前 9868 条）。中途停下、或只抽查前几百条，看到的
就是"数据全是女声"。默认已改为 `balanced`。

之所以能把音色从首键拿掉：参考音频特征已被 `register_cached_speakers` 预计算进
`spk2info`，运行时按 id 命中，不再需要"相邻作业同音色"来省时间；而"同长度聚一起"
这条收益保留在（指令, 长度）这两个键上。

`--sort` 只改执行顺序，不改文件名（`job_basename` 用 row_id/variant/spk），所以**换成
`balanced` 后 `--resume` 仍然能正确跳过已完成的条目**，不会重跑也不会漏。

## `--nfe` / `--cfg` 到底能改到什么

这两个参数原来只做属性反射，在 CosyVoice3 上会打"没有找到任何注入点"。查过仓库源码后：

| 参数 | 真实位置 | 能否不改源码注入 |
| --- | --- | --- |
| `inference_cfg_rate`（CFG） | `flow_matching.py:31` 存成 `CausalConditionalCFM` 的实例属性，`:117` 参与 `((1+cfg)·v - cfg·v_uncond)` | ✅ 直接 `setattr` |
| `n_timesteps`（NFE） | **`flow.py:409` 的调用点字面量** `self.decoder(..., n_timesteps=10, ...)` | ✅ 现在改为包 `flow.decoder.forward` 强制覆盖 |

之前失败是因为 NFE 压根不是属性，反射必然找不到；不是"只能改源码"。现在
`--nfe` 走"包 decoder.forward"这条路，已验证 6→4→8 反复切换都生效且不套娃。

要点：**一个数据集内不要混用不同 nfe**。nfe 不同等于两套生成分布，混在一起训练等于
给模型引入一个与任务无关的隐变量。要么全程默认 10，要么全程 6。

## 分块计时与 ETA（`--report-every` / `--live` / `timing_chunks.csv`）

默认每 50 条打一批汇总，同时往 `timing_chunks.csv` 追加一行：

```
[batch 3] 101-150/397  50 条 用 1分14秒  1.48s/条  音频 106.3s  RTF 0.70  ok=50 fail=0 skip=0
           累计 0.67 条/s | 本批速率 0.68 条/s | 剩 247 条 ETA 6分06秒（约 14:22:31 结束）
```

| 字段 | 口径 |
| --- | --- |
| 本批"用 X" | 这一批的墙钟总时长，含失败重试的 `sleep(1)` |
| `s/条` | 本批墙钟 / 本批条数，最直观的"一条多久" |
| `音频` / `RTF` | 本批产出音频总秒数；RTF = 墙钟 / 音频秒数，<1 表示比实时快 |
| `ETA` + 约几点结束 | 用**最近一批**的速度外推，不用累计平均 |

为什么 ETA 不用累计平均：启动阶段含模型预热和前几条的 CUDA 初始化，累计平均会被早期的
慢速拖住，跑了几千条之后 ETA 仍然偏长。用"最近一批"外推，机器状态一变就会立刻反映。

`timing_chunks.csv` 列：`chunk, first_idx, last_idx, items, ok, fail, skip, wall_sec,
sec_per_item, audio_sec, rtf, finished_at`，可直接用来对比 nfe=10 与 nfe=6 的加速效果。

`--live` 会在每处理完一条时用 `\r` 原地刷新一行倒计时：

```
  312/397 ok=312 1.47s/条 剩约 2分05秒
```

注意 CosyVoice 内部每句都会打 tqdm 进度条，`--live` 会和那些行抢同一行。日志要留档就
别开 `--live`；只是盯着终端看进度再开。条数少的调试跑（`--limit`）用 `--report-every 5`
更有用。
| `--vllm` | LLM 段走 vLLM 合批引擎；首次运行会把 LLM 导出到 `<model_dir>/vllm`（数分钟） |
| `--trt` | flow decoder 走 TensorRT；首次现场构建 engine，需要装 tensorrt，`--fp16` 时上游提示 DiT 有性能问题 |
| `--concurrency N` | 并发合成线程数，默认 1（原串行路径）；建议配合 `--vllm` 用 4~8 |
| `--empty-cache-every N` | 每 N 条主动清一次显存缓存；默认 0 = 全程不清（模型内部的逐条清空也一起禁用） |
| `--shutdown-after` | 全部跑完后延迟关机，离线批处理机用；`--dry-run` 时自动忽略 |
| `--shutdown-delay N` | 延迟多少秒关机，默认 60 |

**关于"跑完自动关机"**：

```bash
python tts_gen/tts_cosyvoice3.py --resume --shutdown-after --shutdown-delay 120
```

- 执行顺序是 `main()` 正常返回 → 排入关机 → `sys.exit(退出码)`。**关机调用必须写在 `sys.exit` 之前**，
  写在它后面永远执行不到（`sys.exit` 抛 `SystemExit` 直接终止进程）。
- **中途异常不关机**：模型加载失败、参考音频缺失、Ctrl+C 都不会走到排入关机那一步，方便查日志。
  这是刻意收紧的语义——配错一次就把机器关掉、连报错都看不到，代价太大。
- 只合成成功/失败都算"跑完"，都会关机；失败条数会写进 `failed.csv`，退出码为 1。
- 延迟是留给你后悔的时间：Windows 上打断它执行 `shutdown /a`，POSIX 上 `shutdown -c`。
- Windows 走 `shutdown /s /t N`（秒）；POSIX 的 `shutdown` 只支持分钟粒度，脚本会向上取整。
  没有管理员/root 权限时命令会失败，脚本会打印返回码，不会静默。

## 性能基准与调优（实测数据，n=100，24 kHz，fp16=False）

| 并发 | 墙钟/100 条 | 单条墙钟 | 相对 1 并发 | 单条延迟 | GPU 均值 | 显存峰 |
| --- | --- | --- | --- | --- | --- | --- |
| workers=1 | 174.6 s | 1.746 s | 1.00x | 1.738 s | 34.6% | 5052 MB |
| workers=2 | 142.9 s | 1.429 s | 1.22x | 2.844 s | 41.2% | 5198 MB |
| workers=4 | 175.2 s | 1.752 s | 1.00x | 6.938 s | 33.4% | 5400 MB |

平均音频 2.79 s，RTF（单条）= 1.738/2.79 ≈ 0.62，功耗均值 105/115/99 W。

**读数与结论**：

1. **GPU 没打满，瓶颈在 CPU 侧喂数据。** 1 并发时 GPU 均值 34.6%（P90 65%），说明单条内部是"算一阵、等一阵"；如果瓶颈在 GPU 算力，加并发时利用率应该冲上 80%+，实际 2→4 并发反而从 41.2% 掉到 33.4%。
2. **2 并发是"确实重叠了"，4 并发是"在抢资源"。** 2 并发时两条 lane 都满载（sum/wall = 1.99）且吞吐真的 +22%，说明 CPU 准备能和 GPU 计算重叠；但 4 并发时 lane 满载 3.96、吞吐却回到 1.00x、单条延迟 4 倍，典型超订。
3. **所以"加 worker"不是正确杠杆，最多到 2。** 想再快，得削 CPU 侧的死活。
4. **成本 ∝ 音频时长。** 平均 2.79 s 里含 `spd_slow`（约 11% 样本）这类被指令拉长的结果；全量 10370 条 ≈ 1.3 GB、约 5.0 小时（1 并发）/ 4.1 小时（2 并发）。

### 已落地的两项固定开销削减

1. **禁用逐条 `torch.cuda.empty_cache`。** 上游 `CosyVoiceModel.tts()` 每合成一条结束都会
   `torch.cuda.empty_cache()` + 当前流同步；1 万条就是 1 万次分配器清空（cudaFree 后再 cudaMalloc）。
   24G 卡峰值只有 5G 左右，余量足够，所以本脚本默认 `--empty-cache-every 0` 把它关掉，
   只在 OOM 重试时手动清。要保守一点就改成 `--empty-cache-every 500`。
2. **单进程多线程 + manifest 有序写。** `--concurrency N` 让这一条的 LLM 解码和另一条的
   flow/hift 重叠；worker 只做合成，wav 落盘与 manifest 追加由主线程按计划顺序串行完成，
   所以 `manifest.csv` 的行序与 `--concurrency 1` 完全一致，下游按行号对账不受影响。

**按收益排序的杠杆**（已按探针实测结果修订，旧的"特征复用"设想已被数据否掉）：

| 杠杆 | 前提 | 预期 | 结论 |
| --- | --- | --- | --- |
| 合批解码（vLLM 引擎） | 现在是 batch=1 逐 token 解码，GPU 只忙 35% | 一次解码服务多条文本，摊薄每 token 的同步开销 | **首选**：`--vllm --concurrency 4~8`，首次导出 `vllm/` |
| 禁用逐条 empty_cache | 上游 `tts()` 每条都清一次分配器 | 去掉 1 万次 cudaFree/cudaMalloc + 流同步 | 已实现，默认开（`--empty-cache-every 0`） |
| 单进程多线程 | 单线程时 LLM 与 flow/hift 串行 | 两段重叠；配 vLLM 时才能真合批 | 已实现（`--concurrency`），需实测 |
| 2 进程并行 | 单进程只吃满一小部分 CPU 与 GPU | 实测 +22% 吞吐（3.94h→相对 1 进程） | 无 vLLM 时的兜底，**上限就是 2** |
| 参考音频特征复用 | 探针显示可缓存部分仅 5.6% | 全量只省约 0.29 h | 已实现为 `spk2info` 缓存，收益有限，不是主杠杆 |
| fp16 | — | — | **已实测，不采用** |

**fp16 已实测过，结论是不采用，不再作为候选。** 上面三档基准也全部是 fp32，
后续调优不要再往这个方向绕；`--fp16` 开关保留但默认 `False`。

### 分段探针实测结果（n=45，参考音色固定）

> 这是**旧版探针**的口径：`GPU 生成 model.tts` 把 LLM 解码和 flow/hift 合在一起算。
> `bench.py` 会把 `llm`（含 token 数/首 token 延迟）与 `token2wav`
> （flow / hift 分列）拆开，并以 50ms 间隔采样 GPU 利用率——先跑它，再决定上 vLLM
> 还是 TRT / token2wav 合批。

```
平均音频 2.26s   平均墙钟 1.799s   RTF 0.796
  CPU 准备(textnorm+frontend)  0.101 s   5.6%
  GPU 生成 model.tts          1.693 s  94.1%
  落盘 torchaudio.save        0.004 s   0.2%
  └ 明细：文本 tokenize 0.001s / prompt 语音特征 0.003s /
          prompt speech token 0.010s / 音色 embedding 0.088s（4.9%）
```

三条结论：

1. **特征复用被否掉。** 可缓存部分合计 0.101 s/条（5.6%），全量 10370 条只能省 0.29 h。
   收益远小于"自建缓存和上游特征定义漂移"带来的风险，不做。
2. **瓶颈确实在 `model.tts` 里，但不是"GPU 算力不够"。** 这 1.693 s 里 GPU 实际只忙约 35%——
   因为现在是 **batch=1 的自回归解码**：每个 speech token 都要一次 host 同步 + kernel launch，
   单条解码是带宽/延迟受限，GPU 大面积空转是这种跑法的正常形态。所以 fp16（省算力）没用，
   加 worker（复制更多 batch=1）到 2 就到顶。
3. **唯一能摊薄这批逐 token 开销的是"一次解码服务多条文本"，也就是合批。**
   这件事在 CosyVoice 里对应 `LOAD_VLLM=True`（把 LLM 段换成 vLLM 引擎，带 paged attention /
   CUDA graph），它不是重写代码，是个配置开关 —— 但**能不能跨请求合批取决于上游实现**，必须实测。

按实测口径换算：10370 条 ≈ **5.18 h**（1 进程）/ **4.25 h**（2 进程）。

### 下一步实验（按顺序做，每步只变一个变量）

| # | 配置 | 看什么 |
| --- | --- | --- |
| A | 基线 `--limit 20`（默认已禁用逐条 empty_cache） | 单条墙钟、GPU 均值，作为对照 |
| B | `--limit 20 --vllm` | vLLM 能否装上；单条延迟与吞吐的变化 |
| C | `--limit 40 --vllm --concurrency 4` | 对比 A 的吞吐倍率与 GPU 均值（目标 >70%） |
| D | 不开 vLLM，两个进程各 `--shard 0/2`、`--shard 1/2`，各 10 条 | 与 C 比总墙钟，选成本最低的方案 |

**跑并行时注意**：
- 同一进程内的 `--concurrency` 不需要分目录，manifest 由主线程有序写。
- 多个**进程**仍然**不要**写同一个 `manifest.csv`（append 会交错，wav 也可能同名覆盖）。
  每个分片给一个独立输出目录，例如 `--out-dir wav_cosyvoice3/shard0`，跑完再合并 manifest。

**先量再调**（统一入口 `bench.py`，把原来的 bench_phases / measure_inference / v2 / prob_batch 合并成一份）：

```bash
python tts_gen/bench.py --n 10 --warmup 2                    # 分段 + GPU 利用率 + 形状分布
python tts_gen/bench.py --n 10 --warmup 2 --no-empty-cache   # 对比逐条清空的成本
python tts_gen/bench.py --n 10 --warmup 2 --vllm             # vLLM 路径同样能拆
python tts_gen/bench.py --n 10 --warmup 2 --nfe 6 --cfg 1.1  # 加速参数的真实收益
python tts_gen/bench.py --probe                              # 只探测结构/签名/batch=1/vLLM
```

每次运行都会往 `tts_gen/bench_out/` 写一份 JSON（分段均值、GPU 采样、逐条原始数据、
形状分布、注入参数），拿两份 JSON 就能直接对比 nfe=10 与 6、开/关 empty_cache。

判读口径：LLM 占比 >60% 且 GPU 没打满 → 上 vLLM 合批；flow+hift 占比 >40% → 先试
`LOAD_TRT=True` 或对 token2wav 合批；CPU 准备 >15% → 做预取/缓存。
（`bench.py` 跑完会按这几条自动打印结论，不用自己算。）

## 产物

```
wav_cosyvoice3/
├── 0000/000001_v0_spk_a_emo_happy.wav    # 每 1000 条一个桶，避免单目录上万文件
├── 0000/...
├── manifest.csv    # 权威对照表：wav ↔ text ↔ 指令 ↔ 音色 ↔ 时长/rms
├── manifest_dryrun.csv  # --dry-run 生成，只有计划、没有音频，用来先审策略
├── failed.csv      # 合成失败的条目与原因，可捞出单独重跑
└── stats.json      # 指令族分布、条数、耗时、当时用的配置
```

已按当前配置（`--dry-run` 全量跑的实测结果）生成的计划是 **10370 条**，实际分布：
`neutral 23.1% / spd_slow 13.0% / spd_fast 12.6% / vol_soft 12.4% / vol_loud 11.9% /
emo_sad 9.3% / emo_angry 9.0% / emo_happy 8.7%`（`style` 族权重当前为 0，已关闭）。
注意**实际占比不等于 `GROUP_WEIGHTS` 的配置值**：因为抽族时优先去重，`neutral` 只有一个条目、
又几乎每轮都会被轮到，所以会被"抬"到 23.1%。这是刻意的——中性朗读是命令词数据里最该多给的。
想让占比严格贴合权重，就只能接受同一维度重复出现，改动点在 `instruct_pool._weighted_groups`。

**权重到底在哪些地方生效**（`_weighted_groups` 是"按权重、不重复地轮"，不是独立抽样）：
当前打开的族只有 4 个（neutral / emotion / volume / speed），所以

| 该文本扩几条 | 抽族结果 | 权重起作用的位置 |
| --- | --- | --- |
| 3 条 | 4 个族里中 3 个 | 决定**跳过哪个族** |
| 4 条 | 4 个族全中 | **权重完全不起作用**，四族各 1 条 |
| 5 条 | 4 个族 + 1 个重复 | 决定**重复哪个族** |

也就是说 `emotion 0.30` 和 `volume 0.20` 的差别（1.5 倍）只体现在约 30% 的 3 条文本和 30% 的
5 条文本上，所以实测被拉平成 `emotion 27.0% / speed 25.6% / volume 24.3% / neutral 23.1%`。

`neutral` 反而低于 25% 还有第二个原因：它**只有 1 条指令**。5 条扩增里如果第二轮又抽到
neutral，池里已没有第二条互不相同的指令，`sample_variants` 会回退到别的族去取（见
`instruct_pool.py` 第 123~129 行），这一条就记在了别的族名下。

### 一条文本到底扩几条，是怎么定的

`tts_gen/tts_cosyvoice3.py::plan_jobs` 里，**每条文本单独播种**，再按 `VARIANT_WEIGHTS` 抽一个数：

```python
rng = random.Random(f"{cfg.SEED}:{text_seed_tag(item['text'])}")   # 种子 = SEED + 文本md5 前8位
n = rng.choices(list(cfg.VARIANT_WEIGHTS), weights=list(cfg.VARIANT_WEIGHTS.values()), k=1)[0]
```

所以：

- **每条文本的条数是固定的、可复现的**——同一 `SEED` 下永远是同一个数，第几遍跑都一样，
  这也是 `--resume` 能准确跳过已完成条目的原因（不会因为条数变了而错位）。
- 当前配置 `VARIANT_MIN=3 / MAX=5 / VARIANT_WEIGHTS={3:0.3, 4:0.4, 5:0.3}`，实测分布：

| 条数 | 文本数 | 占比 |
| --- | --- | --- |
| 3 条 | 756 | 29.2% |
| 4 条 | 1043 | 40.3% |
| 5 条 | 786 | 30.4% |

  → 2585 × 4.01 = **10370 条**。

- **想查某条文本会出几条**：直接读全量 `manifest_dryrun.csv`（`--dry-run` 跑一次就生成），
  按 `text` 计数即可，不用加载模型。
- **想改条数**：`--variants 4`（全部 4 条）、`--variants 3-5`；或改 `VARIANT_WEIGHTS`
  （例如 `{3:0.5, 4:0.5, 5:0.0}` 就是一半 3 条一半 4 条）。

**`VARIANT_MIN/MAX` 与 `VARIANT_WEIGHTS` 的关系（曾经是个静默坑，已修）**：
早期代码里 `plan_jobs` 只读 `VARIANT_WEIGHTS`，`VARIANT_MIN/MAX` 只做合法性检查——
所以把 `MIN=MAX=3` 而 `VARIANT_WEIGHTS` 还写着 3/4/5 时，**照样会混出 4 条和 5 条，且不报错**。
现在 `tts_config.resolve_variant_weights()` 让 `MIN/MAX` 成为唯一权威：

| 配置 | 实际抽样权重 | 10370 → ? |
| --- | --- | --- |
| `MIN=3 MAX=5`，`{3:.3,4:.4,5:.3}` | `{3:.3, 4:.4, 5:.3}` | 10370 条（不变） |
| `MIN=MAX=3`，`{3:.3,4:.4,5:.3}` | `{3:1.0}`，日志提示忽略 `[4, 5]` | **7755 条**（2585×3） |
| `MIN=4 MAX=5`，`{3:.3,4:.4,5:.3}` | `{4:.571, 5:.429}` | 按 4/5 两档重排 |
| `MIN=MIN=2`，区间内无权重 | 等权兜底 `[2]` 或 MIN~MAX 每档等权 | 按兜底档数 |

注意 `MIN=MAX=3` 虽然解决了条数，但也把**每文本的族覆盖从 4 个降到 3 个**（4 族里必然跳过 1 个），
泛化比 4 条弱一点——这是"少 25% 数据量"换来的。想稳妥减量，优先 `--limit` 降文本条数，
而不是压每文本的扩增数。
- 一个边界：**实际条数还受指令池容量限制**。当前可用指令 8 条（neutral 1 + emotion 3 +
  volume 2 + speed 2），扩 5 条没问题；但如果你把族关到只剩少数几条、又要求 n 更大，
  `sample_variants` 会把 n 压到池容量（`if n > budget: n = budget`），实际生成的条数会
  **少于计划**——这时 `manifest.csv` 的行数会少于 `manifest_dryrun.csv` 的计划数，属预期行为，
  不是丢条。启动时会打印 `[warn] 可用指令只有 N 条…`，不会闷着不说。

  | 打开的族 | 可用指令 | 每文本实际条数 | 总音频 |
  | --- | --- | --- | --- |
  | 只有 `neutral=1` | 1 | **1** | 2585 |
  | `neutral 0.8 + speed 0.2` | 3 | **3** | 7755 |
  | 当前默认 4 族 | 8 | 3 / 4 / 5 | 10370 |
  | 再加上 style（5 族） | 10 | 3 / 4 / 5 | 10370 |

- **只留 `neutral` 会退化成"零扩增"**：不是"同一条重复 3~5 次"，而是条数被压成 **1**，
  每条文本只有一条中性朗读，2585 条全部 `instruct_tag=neutral`、指令文本只有 1 种。
  若单音色且 `SPEED_JITTER=0`，这批数据对泛化没有任何贡献，只是"每句读一遍"。
- **另一个反直觉点**：当条数被压到正好等于池容量时，**权重彻底失效**。
  例如 `neutral 0.8 + speed 0.2`，实测每条文本都是 `neutral + 快 + 慢` 各一条——
  语速占了 66% 的样本，与配置的 0.2 毫无关系。原因是凑满 n 必须把所有可用指令都用一遍。
  要控比例，前提是 **n > 池容量**。

manifest 关键列：

| 列 | 说明 |
| --- | --- |
| `wav_relpath` | 相对 `wav_cosyvoice3/` 的路径，用 `/` 分隔 |
| `text` | 文本标签，与输入 csv 完全一致（默认不规整文本就是为了守住这一点） |
| `instruct_tag` / `instruct_group` | `emo_happy` / `emotion` 这样的短标签，方便按维度切分 |
| `instruct_text` | 真正送进模型的指令字面，复现用 |
| `spk_id` / `prompt_wav` | 这次用的参考音色 |
| `duration_sec` / `rms` | 质量门：过短、过长、近似静音会标 `status=warn` 但仍保留 |
| `row_id` / `seed_tag` / `variant_idx` | 可复现标识：同 seed 下重跑结果一致 |
| `src_*` | 输入 csv 的原列（action / room_mask / mode_mask / act_label …），整行搬过来 |

## 设计取舍（这几条决定了数据能不能用）

1. **只扩语气，不改文本。** 每条文本 3~5 条音频，文本是同一个标签，音频是它的不同韵律实现——这正是 ASR 泛化需要的样本对。文本改写留给 `paraphrase.py`，两件事不要混在一起做。
2. **指令只在 CosyVoice3 训练过的族里抽。** 官方指令集合见 `cosyvoice/utils/common.py::instruct_list`（方言 17、音量 2、语速 2、情绪 3、风格 2），格式必须是 `You are a helpful assistant. …<|endofprompt|>`。写"用慵懒沙哑的语调"这种自由文本模型没见过，大概率被忽略甚至让韵律崩掉，所以 `instruct_pool.py` 里全部用官方原文。
3. **抽族优先去重。** 一条抽 4 条时，尽量落在 4 个不同维度（情绪 / 音量 / 语速 / 风格），而不是 4 条全撞在情绪上；纯独立抽样会让分布退化。
4. **每条文本单独播种。** `random.Random(f"{SEED}:{md5(text)}")`，所以重跑同一份 csv 组合完全一致，中断后 `--resume` 不会错位，也不会因为换了 `--limit` 就把别的文本的指令洗掉。
5. **按 chunk 拼接。** `inference_instruct2` 是生成器，文本一旦被切句会 yield 多个 chunk，必须 `torch.cat(dim=1)` 拼回一条，否则一句话散成几个文件、时长也对不上。
6. **默认关文本规整。** 打开后 "3" 会读成"三"、角落符号会被替换，wav 和 csv 里的标签就对不上了（对识别训练是隐性错标）。
7. **不用 `add_zero_shot_spk` 做缓存。** 按当前源码，`frontend_zero_shot` 在给了 `zero_shot_spk_id` 时直接 `{**spk2info[id]}`，`instruct_text` 根本不会被写进 `model_input`——也就是说缓存音色会把语气指令一起丢掉。想省那几次 ONNX 前向，只能自己改 frontend，不值得。

## 已知限制（都写在这，别事后惊讶）

- **必须自备参考音色**，且音色单一的话，1 万条听起来就是一个人。要做说话人多样性，就多放几段 `refs/*.wav`，脚本会按条随机挑。
- **短句 + 长指令**：`inference_zero_shot` 里有 `len(i) < 0.5*len(prompt_text)` 的告警，我们的文本只有 6~12 字、指令反而更长，可能触发 `this may lead to bad performance` 的日志。属于已知现象，出现时不代表失败，但要听样本确认。
- **吞吐已实测**（GPU 机器，n=100，见上面的基准表）：单条均值 1.738 s、平均音频 2.79 s，
  10370 条约 5.0 h（1 并发）/ 4.1 h（2 并发）；3 万条约 14.6 h / 11.9 h。
  并发只开到 2，4 并发是超订（吞吐不升、延迟四倍）。本机（无 GPU）跑不了真实推理，只能验证不加载模型的部分。
- **合批只走上游的 vLLM 路径**（`--vllm`）：官方 `inference_instruct2` 是逐句接口，
  本脚本不重写 model 层。`--concurrency` 负责同时投递多个请求；不开 vLLM 时它只重叠
  CPU 准备/flow-hift，不会把 LLM 变成 batch>1。首次 `--vllm` 会把 LLM 导出到
  `<model_dir>/vllm`（数分钟），导出会原地改写内存里的 LLM 头，属于上游设计。
- **方言 / 风格默认关**：`style_peppa`、`style_robot` 会让可懂度下降，做唤醒词/命令词训练时混入比例建议 ≤5%，做鲁棒性测试才放开。
- **质量门只是标注**：`status=warn` 的样本不会被自动删除（`DROP_OUT_OF_RANGE` 可改）。建议先抽查 `warn` 那批再决定要不要剔。

## 建议的下一步

1. 先放 1~2 段 `refs/*.wav`，跑 `python tts_cosyvoice3.py --limit 5`，把 15 条音频听一遍，重点听 `emo_angry`、`spd_fast`、`vol_loud` 和你实际设备上的识别率。
2. 确认有效后再放全量。全量前建议把 `--include-dialect` 保持关闭，先把 1 万条"同音色多语气"跑稳。
3. 想要音色多样性，再补 `refs/spk_b.wav` 之类，用 `--resume` 重跑不会覆盖已有结果（路径里有 `spk_id`，会新增一组）。
