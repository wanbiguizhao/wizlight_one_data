# Skill 9：远程训练服务器核验与本地-服务器同步

来源：远程服务器上下文核验（2026-12-21）、特征消融与融合训练期间的同步实践。
登录方式、路径、产物清单等**具体参数**见 `docs/remote_server_context.md`（本卡片只沉淀方法，不复制凭据）。

## 适用场景

登录 GPU 训练服务器跑实验；本地改代码后要在远端复现；远端实验结果与本地对不上。

## 关键做法

1. **Windows 侧 SSH 私钥权限**：pem 放工作区权限过宽会报 `UNPROTECTED PRIVATE KEY FILE` 并被忽略。
   复制到 `~/.ssh/` 后收紧 ACL：
   ```powershell
   icacls "$env:USERPROFILE\.ssh\<key>.pem" /inheritance:r
   icacls "$env:USERPROFILE\.ssh\<key>.pem" /grant:r "$($env:USERNAME):(R)"
   ```
   公钥认证被拒时先查服务器 `authorized_keys` 是否**存在**（曾整文件不存在）；重装用仓库根目录的 `setup_ssh_key.ps1`（幂等，本地保留不入库）。
   注意服务器可能用非标准端口（具体值见本地留档，不在本文档记录）。
2. **登录后先做环境核验再跑实验**：Python 解释器绝对路径（conda 环境）、torch 版本与 `cuda_available`、
   GPU 型号/显存/占用、磁盘余量。GPU 可能按阶段开关，`nvidia-smi` 无输出不代表机器坏了。
3. **远端实验前先同步代码**：`git push` + 服务器 `git pull`；曾本地领先一个 commit（max_frames 576），
   服务器仍跑 390 帧旧配置，实验白做。关键源码用 MD5 对比确认本地/服务器一致。
4. **磁盘紧张时清理已否决的旧数据集**：删除前确认结论已留档（如 d2/sa 变体、旧窗口 npy），一次释放了约 15.8G。
5. **口径红线**（与 Skill 3/4 同源）：
   - 特征归一化 `--cmvn` 在 s2/s3/s6/s7 必须一致，端侧 fbank 同步；
   - `max_frames` 修改后必须重建 s2 数据集，旧 checkpoint 不能混用；
   - 固定评测卷（real_eval 等）永不进训练/校准；
   - 本地与服务器产物条数可能不同（合成集以服务器为准），对比前先核对。

## 踩过的坑

- 服务器上下文摘要里的 Git 状态、磁盘余量是**快照**，隔几天复用前先重新核验，不要直接当现状。
- 未跟踪文件（build/、生成的 csv/wav）不随 git 同步，需要单独 scp/上传；上传后校验 CRC/MD5。
- WSOLA 保音高变速已在远端实验证伪并回退（真实域 0.667→0.533），不要重新开启。