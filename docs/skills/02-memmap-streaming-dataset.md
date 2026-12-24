# Skill 2：内存受限下流式构建数据集（memmap）

来源：经验 `memmap-streaming-dataset-build-oom`（2026-11-11），已落地到 `pipeline/s2_build_dataset.py`。

## 适用场景

把上万条音频提特征并保存成大 npy 数组，在 1–2 GB cgroup 的容器（如 AutoDL 无卡模式）里跑到快结束被杀（exit=137），
而宿主 `free -h` 显示还有几百 GB 可用；又不想分批跑（分批会破坏按样本分组划分 train/val/test 的一致性）。

## 关键做法

1. **先看容器配额而不是宿主内存**：`cat /sys/fs/cgroup/memory.max`（v2）或 `memory/memory.limit_in_bytes`（v1）。
   跑的时候 `python -u ... > /tmp/x.log 2>&1; echo "exit=$?"`，`exit=137` 即 SIGKILL。
2. **两段式流式写盘**：第一段只生成样本计划（源路径、标签、增强序号等元信息），在计划层用 `rng.permutation` 打乱；
   第二段逐条算特征，直接写进 `open_memmap` 的切片，每写完 flush。峰值内存 =「一条特征 + 计划元信息」，与样本数无关；
   产物仍是标准 .npy，普通 `np.load` 可读。
3. 标签/元信息用**同一 permutation** 对齐另存；校验用 `np.load(path, mmap_mode="r")` 分块扫描，不要整份载入。
4. 量化校准集等子集：写完后按索引从 memmap 读那几行再 stack，不要重新整体载入。
5. **增强可复现性**：若原实现用一条全局 rng 顺序消费做增强，改流式后遍历顺序不再稳定会换掉增强波形；
   改由 `(seed, 样本键, 增强序号)` 派生独立 Generator。

## 踩过的坑

- 宿主 free 的大内存和容器 2 GB 配额无关，按宿主判断会走错方向。
- 「每 N 条打印进度」时最后一条进度通常不是死亡点：特征循环能跑完，真正崩溃在随后的打乱/堆叠阶段；`tail -40` 看日志正好切掉前面上下文，最易误判。
- `np.stack(list).astype(np.float32)` 在 list 仍存活时各复制一份，峰值约 3 倍；`.astype` 默认 `copy=True`，dtype 相同也复制。
- 输出接管道时 stdout 是块缓冲，SIGKILL 时缓冲全丢，表现为「一个字都没打印」，易误读成脚本没执行。
- `memory.events`/`oom_control` 字段随 cgroup 版本不同，`oom_kill 0` 不能否定 OOM，`exit=137` 才是硬证据。

## 可复用模板

```python
xm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n,) + shape)
for i, it in enumerate(items):
    xm[i, 0] = extract(it)      # 一次只持有一条特征
    if (i + 1) % 200 == 0: print(i + 1, "/", n)
xm.flush(); del xm
```

实测：32000 采样点、128×40 特征、300 条样本峰值常驻约 64 MB；2 GB 容器一次跑完 8930 条无需 `--max-samples` 分批。
更大规模按「与样本数无关」性质外推，未实测。