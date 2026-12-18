# 第六轮 D 进度

开始检查 UTC：2026-12-16T15:09:24.431674+00:00

本地主机：[local-host-redacted]（仅本地，交付时移除）。Git：e4be068b7b317ef4a5233873734b6e5fe8ab6db1。

发布协议：`c33cfdc42caa49e62786b2007862345937ce45f3a35e2751accaf0b31bd34953`。在 failure_history_calibration/ 阅读 GOAL.md 和 D/GOAL.md，首先运行 bash run.sh D plan，输出 run_v1/plan.log。

- M0：原版 check8 通过，23参数/7运行时源码/8参考源码/分词器和归一化匹配，本轮8测试通过，8个独立H20/EGL0..7参考渲染通过。
- M1：原版 pilot session58915，PID724498，8子进程731001..731008，仍在运行，禁止重复启动；首败已出现。
- 为满足成本分解，将在D内新增外部计时入口，发布源码和协议文件不修改、不伪造指纹。单独冻结计时器哈希，另建 measured_v1/D/run_v1 重新 plan/check8/pilot。仅记录/同步计算，不改变策略输出、任务、初态、方法、种子或控制；跨卡与37度anchor将检验确定性。
- 只执行D，无训练、无外部访问、无自动上传。八项Holm由分发端合并，本机仅报告D原始p与待合并状态，不等待其他角色。

- 2026-12-16T17:39:53.717195+00:00：M2 完成。计时版 formal 540 条首试、331 首败、24 条 replica、8 pilot，stage=scored；8路 worker/驱动正常退出。独立 audit6 逐行通过，±37 anchor 180/180。M4 主比较：adaptive−plus -4.52pp [−8.87,0.00], p=0.09314；adaptive−own +15.08pp [6.96,23.27], p=0.00193。telemetry 976676 个事件，保存模型前向/缓存/仿真/整次调用计时及XLA日志。
