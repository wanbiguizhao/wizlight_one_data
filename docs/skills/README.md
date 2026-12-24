# Skills 汇总 —— 可复用工作方法沉淀

> 整理日期：2026-12-23。来源：2026-11 至 2026-12 期间本项目（wizlight_one_data / wizlight_one）
> 历次对话中沉淀的工作经验与任务结论。每个 skill 是一个独立的「适用场景 → 关键做法 → 踩过的坑 → 可复用产物」卡片，
> 动手前先读对应卡片，避免重复踩坑；有新结论时回写更新。

## 与其他文档的关系

- `pipeline/README.md`：各阶段（技能1~10）的**操作手册**，讲怎么跑。
- `docs/*.md`（operations_log / pilot_real_fusion / feature_frontier_ablation / real_domain_solution 等）：**实验记录与结论留档**，讲跑出了什么。
- 本目录 `docs/skills/`：**方法论沉淀**，讲遇到某类问题时该怎么想、怎么查、哪些路已经证伪。

## Skill 清单

| # | 文件 | 一句话 | 典型触发场景 |
|---|------|--------|--------------|
| 1 | [01-data-contract-audit-import.md](01-data-contract-audit-import.md) | 流水线数据契约审计与就地导入 | 判断 A 阶段产物能否喂 B 阶段；上游已跑完不想重跑 |
| 2 | [02-memmap-streaming-dataset.md](02-memmap-streaming-dataset.md) | 内存受限下流式构建数据集 | 提特征被 SIGKILL(137)，宿主 free 却显示内存充裕 |
| 3 | [03-controlled-ab-eval.md](03-controlled-ab-eval.md) | 受控消融实验与小样本评测口径 | 想验证某改动有没有用；n=20 真实卷上几个点的差异算不算数 |
| 4 | [04-real-clip-fusion-training.md](04-real-clip-fusion-training.md) | 真实录音融合训练全流程 | 把板端/人工录音混入 TTS 合成语料做二次训练 |
| 5 | [05-int8-quant-debug.md](05-int8-quant-debug.md) | int8 量化精度攻坚与验收 | 量化后掉点；调 scale/阈值没效果；上板前验收 |
| 6 | [06-head-error-diagnosis.md](06-head-error-diagnosis.md) | 多头模型单头错误根因诊断与头的去留 | 房间头真实域偏低；讨论能否裁掉某个分类头 |
| 7 | [07-firmware-switch-side-effects.md](07-firmware-switch-side-effects.md) | 固件编译开关与状态机回退的副作用审计 | 用宏裁剪状态机分支；待机形态切换后灯态异常 |
| 8 | [08-audio-hiss-diagnosis.md](08-audio-hiss-diagnosis.md) | 板端录音底噪分层诊断 | 录音有沙沙声，要定位是采集/环境/AFE/硬件 |
| 9 | [09-remote-server-ops.md](09-remote-server-ops.md) | 远程训练服务器核验与本地-服务器同步 | 登录 GPU 服务器；远端实验前确认代码/数据/特征口径一致 |

## 使用约定

1. 卡片里的「已证伪」结论（如 WSOLA 变速、ncnn BinaryOp 调 scale、物理拷贝过采样）不要在没有新证据时重新尝试。
2. 卡片引用的脚本路径以仓库当前代码为准；脚本用法细节看文件头 docstring 与 `pipeline/README.md`。
3. 涉及评测的红线（固定评测卷永不进训练/校准、口径一致、小样本噪声带）在 3/4/5/6 号卡片中反复出现，是同一套原则的不同侧面。