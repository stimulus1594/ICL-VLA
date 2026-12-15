# Failure History ±45° 实验进度

## 2026-12-15 · M0 输入核查

- 主机：`t-20261213223828-vfmwb-worker-0`，单节点 8 × NVIDIA H20，每卡 97,871 MiB，驱动 535.261.03。开始时 8 卡均为空闲，未操作现有 keep-alive 等其他作业。
- 任务目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_45`。
- 输入仓库：`stimulus1594/ICL-VLA`，`main` 提交 `2f214bc021d0e805840deabaf7ef760e8ca6f2a6`；11 个原始文件逐个与 Git blob SHA-1 校验一致。下载记录见 `SOURCE.json`。
- 本机原工作区提交：`35c6fe401ba77729b4a4497b90bdd46720cf0130`，起始 `git status --short` 为空。
- 已阅读 `GOAL.md`、`README.md`、启动器、实验和统计实现。保持原始代码与模型权重，只在新目录写入。
- 冻结检查点：`latent_e51/ll/outputs/checkpoints/e51_h/run/9999/params`，存在。只运行评测，不训练、不推送远端。
- 共享卷：`/high_perf_store3/evad-autolabeling/fuhu/shared`，LIBERO 场景和 LeRobot 元数据存在。Python 使用 `conda_envs/openpi`。
- 磁盘：工作卷可用约 2.6 PiB，`/tmp` 可用约 1.5 TiB。
- 已执行 `bash run.sh plan`：6 个正式任务各 15 初态（35–49）；goal07、spatial04 各 2 个复核初态（35、36），不计入主表。
- `CUDA_VISIBLE_DEVICES` 未设置，默认 0–7；`NVIDIA_VISIBLE_DEVICES` 是节点分配的 8 个 UUID。已通过 CUDA Driver API、EGL device query 和 sysfs 核对 PCI 映射，见 `device_mapping.json`。设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，CUDA 0–7 对应 EGL `6,7,4,5,2,3,0,1`；各槽位推理和渲染使用同一物理卡。
- 获取故障：GitHub SSH 连接未返回，已终止本任务的读取进程；GitHub API 未认证配额耗尽。改用 HTTPS 获取提交树和固定提交的 raw 文件，逐文件校验。Git 2.25.1 的 sparse clone / partial-clone archive 出错，保留临时诊断目录；未改原工作区 Git 元数据。

## 初始执行顺序（均已完成）

1. 记录输入和冻结权重指纹、CUDA/EGL 设备映射，复算旧存档。
2. 单个后台主进程执行 `bash run.sh h20`，保存 `results8/driver.log` 和 PID；通过 CPU、路径、8 路 JAX/EGL 预检后启动评测。
3. 跟进 6 + 2 个任务的首次推理、同向重放、配对统计与跨卡复核。
4. 检查全部交付物，写中文 `CONCLUSION.md`，逐项审计 M0–M4。

## M0 存档复算与启动配置

- 执行 `python summary.py archive archive_recount --ll /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll`，复算的 `archive.csv`、`reference.json` 均与下载版本逐字节相同。旧结果确认：首试 13/90，首败 77；第二次 own 28/77、empty 6/77；四次累计 56/90、26/90。
- 启动配置保存在 `launch_h20.sh`。保持 0–7 CUDA 顺序，只纠正 EGL 映射；CPU BLAS/OpenMP 线程限制为 1，避免八进程启动时线程过量。正式输出 `results8/`，仅启动一个主进程。
- 冻结检查点（含训练状态）和旧评测输入的预运行 SHA-256 已保存到 `inputs_before.json`，结束后已复核。

## 07:56 UTC · M1 首次预检与兼容修复

- 07:56:19 UTC 启动主进程 PID 3032675；10 项 CPU 测试全部通过（4.953 秒）。
- 07:56:26 UTC 路径/渲染补丁导入预检退出，未启动策略推理、未写正式任务结果。原因是本机 robosuite `binding_utils.py` 把 EGL 编号与 `CUDA_VISIBLE_DEVICES` 的字符串编号直接比较，错误假设两套设备枚举一致；CUDA 0 / EGL 6 的正确物理配对触发断言。
- 修复只改新目录的 `launch_h20.sh`：CUDA 使用同一物理顺序的完整 GPU UUID，EGL 继续使用已核对的索引。启动器原生支持 UUID；无需修改 robosuite、旧评测实现或权重，仍由 8 路预检验证每进程恰有 1 个 JAX GPU 和参考渲染像素和。物理设备顺序未改变，沿用尚无任务结果的 `results8/`。
- 原始日志保留在追加写入的 `results8/driver.log`，首次失败的状态快照保留到 `results8/faults/20261215T075626_preflight/`。
- `inputs_before.json` 已完成：检查点共 57 个文件，33,813,695,634 字节，SHA-256 基线于 07:56:07 UTC 完成，早于首次启动。

## 07:58–08:00 UTC · M1 渲染设备复查

- 第二次主进程 PID 3034132 已于 07:58:03 UTC 终止，仍未进入正式任务。
- 8 路检查中，EGL 0、1、2、3、6 的双相机像素和均为参考值 17989059、18617173；EGL 4 为 17988479、18617015，EGL 5 为 17990836、18617667，均被严格检查拒绝，未作为策略失败计数。
- CUDA 槽位 1 的 UUID 字符串不含其 EGL 索引 7，仍触发 robosuite 的旧字符串检查；UUID 本身不能完整解决两套编号冲突。
- 按 M1「用可用设备重测」调整：8 个推理槽位仍使用原来的 8 个 CUDA UUID，渲染槽位改为 `6,2,7,3,2,3,0,1`。8 个推理设备彼此独立；部分渲染在其他物理卡上进行，EGL 2、3 各承担两路。CUDA/EGL 的真实 PCI 对应关系保留，未修改旧代码、库或断言。EGL 7 此前未通过导入，须在新轮预检中验证。
- 因 EGL 设备分配改变，正式候选输出换成全新 `results8_verified/`。先前两轮日志及失败状态继续保留在 `results8/`。

## M1 预检通过，进入 M2

- 新轮主进程 PID 3041566，独立输出 `results8_verified/`，精确的启动时间见 `driver.log`。
- 10 项 CPU 测试、路径与 colorspace 补丁检查通过。全部 8 个槽位各见恰好 1 张 JAX H20，8 路 EGL 双相机像素和均精确匹配 17989059、18617173，详见 `logs/render_0.log` 至 `render_7.log`。
- 8 个工作进程均已启动：3048049–3048054 为正式任务，3048055、3048056 为独立跨卡复核。所有评测源文件保持下载原样，版本指纹 `01729afeac664856bf30`。
- 最终设备安排见 `selected_mapping.json`，运行时版本见 `run_environment.json`。JAX/JAXLIB 0.5.3，MuJoCo 3.8.1，robosuite 1.4.1，NumPy 1.26.4，Python 3.11.16。

## 08:04–08:06 UTC · M2 持续跟进

- 6 个正式工作进程持续运行；2 个复核进程已正常结束，文件位于 `results8_verified/replicas/`。
- 已用 `verify_rows(..., replica=True)` 验收两个复核文件：4 个初态完整、正负角度均覆盖。四个初态的 first、own、empty 轨迹摘要全部与旧存档相同（12/12）；与本次主结果的完整跨卡比对将在任务文件落盘后由主进程进行。
- 所有槽位已通过首次模型推理和至少一个完整首败的 same 逐帧重放检查，当前未发现新异常。
- 补充只读分析脚本 `analyze_details.py`，在主进程完成后核对精确配对计数、90 个唯一初态、8 路渲染、4 个复核、原始文件指纹，并输出逐初态角度和存档差异表。`plot_results.py` 仅用于完成后的静态科学图表，不改实验条件。

## 08:20–08:30 UTC · M3 统计和 M4 交付

- 主进程于 08:20:56.437670 UTC 完成，`results8_verified/status.json.phase=complete`。6 个正式任务和 2 个复核任务均 exit 0，主进程及工作进程已退出。
- 有效轮起于 07:59:50 UTC，总用时 21 分 6.4 秒；正式评测及自动计分 20 分 43.4 秒；从首次预检启动计入两次工程排查为 24 分 37.4 秒。
- 已逐条验收 90 个唯一主初态；首败实际为 77，五组各 77 条配对，正式策略执行 475 次、历史重放 154 段。独立复核 4 个初态、24 次策略执行、8 段历史重放，未计入主表。
- `replica_check.json` 为 `ok=true`，4/4 的首试、各重试轨迹摘要、历史命令/状态哈希和前五步命令在不同 CUDA 卡完全一致。覆盖正负角度及 spatial04 的家具重置。
- 90 个首试及 77 个 own、empty 共 244 个轨迹摘要与旧存档全部相同；原始 `archive.csv` 与 `reference.json` 的复算也逐字节相同。
- 五组成功数 empty 6、own 28、same 5、opposite 3、fit 68，分母均为 77。主比较 same−opposite +2.597 个百分点，McNemar p=0.6875，任务内配对重采样 5,000 次的 95% 区间为 [−3.9,+7.8] 个百分点。
- 预设方向翻转 15/77；五组合向量均无近零排除。估计角绝对误差中位数 2.595°，0 次回退。补充描述 same 相对 opposite 朝纠偏方向变化 73/77，中位数 6.019°，未作为新增确认性检验。
- 08:21:49 UTC 完成运行后 SHA-256/大小/修改时间复核：检查点 57 个文件、33,813,695,634 字节，加上旧代码和评测输入共 72 个文件全部不变。结果见 `results8_verified/inputs_unchanged.json`。原始 Git 已跟踪工作区文件未改动。
- 已执行 `FH_OUT="$PWD/results8_verified" bash run.sh score8`，成功重算正式报表，日志为 `score8.log`。
- 已执行 `python analyze_details.py results8_verified`，独立验收通过，生成 `diagnostics.json`、`mechanism.csv`、`direction_pairs.csv`、`archive_comparison.csv`。补充分析不参与策略推理。
- 使用原 OpenPI 环境运行 `plot_results.py`，静态 PNG/PDF 图表已导出并目视核对，图像与原始计数一致。
- 中文报告已完成于 `results8_verified/CONCLUSION.md`，回答 GOAL.md 的四项问题，包含固定任务、奇偶绑定、短历史重采样、单检查点、探索性统计等限制。完整数值另见 `report.md`、`pairs.csv`、`metrics.json`。
- 最终交付目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_45/results8_verified`。原失败预检目录 `results8/` 和全部故障日志保留；未训练、未推送、未操作其他作业。
