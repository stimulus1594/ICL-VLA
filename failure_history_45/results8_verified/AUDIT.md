# M0–M4 完成验收

验收对象为 GitHub main 提交 `2f214bc021d0e805840deabaf7ef760e8ca6f2a6` 的 GOAL.md 所规定的完整实验。正式数据来自 `results8_verified/`；两次失败预检保留于上一级 `results8/`，未计入策略结果。

| 要求 | 当前证据 | 结果 |
|---|---|---|
| 下载 main 的完整 failure_history_45，保留输入版本 | `../SOURCE.json` 列出 11 个文件的 Git blob SHA-1 和 SHA-256；`diagnostics.json.verified=true` 包含逐文件校验 | 通过 |
| M0 环境、单节点 8×H20、空间、路径、命令和故障留档 | `../PROGRESS.md`、`../run_environment.json`、`../device_mapping.json`、`../selected_mapping.json`、`driver.log` | 通过 |
| 只启动一个主入口，八个固定槽位，原环境只读，独立缓存 | `launch.json` 的 6+2 映射、`../launch_h20.sh`、`logs/`、进程观测记录；旧源码未改 | 通过 |
| 复用 e51_h 9999，不训练、不改权重及旧实验 | 8 份任务元数据的检查点/代码指纹一致；`inputs_unchanged.json` 对检查点 57 文件及其他输入共 72 文件验证 SHA-256、大小、修改时间全部不变；Git 已跟踪文件无差异 | 通过 |
| M1 执行 plan 与 h20，经 CPU、路径、JAX/EGL 预检 | `driver.log`：10 项 CPU 测试通过，8 路 probe exit 0；`logs/render_0.log` 至 `render_7.log` 均只有一个 JAX H20 且参考像素和为 17989059、18617173 | 通过 |
| 异常渲染排查，不把异常画面计作策略失败 | 两次预检均在正式任务启动前终止；保留原日志；调整后使用新输出和完整重测；未降低验收阈值 | 通过 |
| M2 固定六任务初态 35–49，另有两个任务 35、36 的复核 | 6 个主 JSON 各有 15 个唯一初态；`replicas/` 两份各有 2 个；`diagnostics.json` | 通过 |
| 冻结策略、seed 7、10 步等待、5 步重规划、原语言和成功判据、奇偶 ±45° | 原始实验/评测源码保持不变；`verify_rows` 验收全部任务元数据、角度、重试种子及条件 | 通过 |
| 首试成功跳过；失败后五分支共享重试噪声及原始环境 | 原始 `trial` 和 `run_attempt` 实现；每条任务记录的五分支、重试 seed、scene、初始姿态、reset RNG、真实角度和上下文长度均通过检查 | 通过 |
| 同命令 25 步真实双相机/状态重放，同向逐帧一致，反向响应不同 | 每个首败都通过原始 `replay_prefix` 逐帧断言；命令哈希存在且同向/反向状态哈希不同；前缀提前终止会使任务失败，本轮均正常完成 | 通过 |
| fit 只用 24 个命令/位移对估计，不读取真实偏差校正 | 原始 `estimate_deg` / `Probe` 实现；`mechanism.csv` 记录估计及误差；全部 77 条 fit 首五步与旋转后的 empty 命令最大误差 1.11×10⁻¹⁶ | 通过 |
| M3 恰有 90 个主初态，五组实际 F 条，90+5F 次执行及 2F 次重放 | `checks.csv` 90 行，`queries.csv` 77 行，F=77；`diagnostics.json`：五组各 77、475 次策略执行、154 段重放；复核 24 次策略/8 段重放单列 | 通过 |
| 旧结果复算和具体初态/轨迹对照 | `../archive_recount/` 与原 archive/reference 逐字节一致；`archive_comparison.csv` 244 行全部匹配；90/90 查询一致，无差异初态 | 通过 |
| 主比较 same−opposite、精确双侧 McNemar、两边独有数、任务内 5000 次配对重采样区间及任务差值 | `pairs.csv` 42 行、`metrics.json`、`report.md`；仅 same 4、仅 opposite 2、p=0.6875，区间 [−3.9,+7.8] 个百分点，六项任务差值齐全 | 通过 |
| 五个额外配对比较，保留原分子分母并标为探索性 | `pairs.csv`、`report.md`、`CONCLUSION.md`：same−empty、opposite−empty、own−empty、fit−empty、same−fit 均给出 | 通过 |
| 前五步 XY 命令有向偏转、同初态双向翻转有效分母、近零、估计误差和回退 | `queries.csv`、`mechanism.csv` 385 行、`diagnostics.json`；预设翻转 15/77，各组近零 0，估计绝对误差中位数 2.595°、回退 0 | 通过 |
| 4 条跨卡复核覆盖正负角度及家具重置，不并入主表 | `replica_check.json`：4 条 `different_cuda=true`、`mismatches=[]`，`ok=true`、`counts_in_main=false`；独立 fingerprint 再次核对 | 通过 |
| 主进程统一计分，完整报表可复算 | 自动 score 后 `phase=complete`；`score8.log` 记录再次执行 score8 成功，独立分析验收成功 | 通过 |
| M4 所有指定产物 | `launch.json`、`logs/`、6 个任务 JSON、`replicas/`、`replica_check.json`、`checks.csv`、`queries.csv`、`pairs.csv`、`metrics.json`、`report.md`、`CONCLUSION.md` 均存在且非空 | 通过 |
| 中文结论四问、设备映射、耗时、异常及复现情况，负结果也交付 | `CONCLUSION.md` 回答四问并含原始分子分母、主检验、机制、显式校正重合比例、限制、设备表、实测耗时、故障和复现路径 | 通过 |
| 最终状态、作业终止与文件固定 | `status.json.phase=complete`，8 个工作进程 exit 0，主进程和工作进程句柄均已消失；最终文件指纹见 `ARTIFACTS.sha256` | 通过 |

补充的 same 对 opposite 直接命令角差与 fit 成功重合比例为描述性分析，已与预设主比较及方向翻转指标分别标注；没有据此追加确认性检验或调整实验参数。
