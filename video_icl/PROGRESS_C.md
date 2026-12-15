# PROGRESS_C

## C-M0 环境 — 2026-11-29T18:07:58Z — t-20261129233914-d5f44-worker-0
- GPU: 8 × 空闲 (每张 3 MiB, 0%)。
- 渲染自检 (libero_spatial 任务 0, 初始状态 0, 10 步 dummy 后, 每张卡 CUDA_VISIBLE_DEVICES=g MUJOCO_EGL_DEVICE_ID=g; 脚本 logs/C/render_check.py, 复用 B 的): 俯视 std 50.255–50.266, 腕部 std 63.293–63.299, 8 张卡一致 (gpu0,1,3,4,5,7 完全相同; gpu2,6 差 <0.012, 噪声级)。
- 结论: C-M0 通过。等待 state/M2_DONE (每 10 分钟查一次)。

## C-M3 冒烟测试通过 — 2026-11-29T19:50:07Z — t-20261129233914-d5f44-worker-0
- state/M2_DONE 已出现 (A, commit 05f398a, tag video_icl_m2)。设置: state/M3_SETTINGS 的默认值 (16 帧, demo_siglip_grad 开, 4 卡, batch 32), 不用第 7 节退路, 不写 M3_SETTINGS_C。
- 脚本 scripts_C/smoke.sh (vid_a_robot 在 GPU 0-3, vid_b_robot 在 GPU 4-7 同时跑, 各训 300 步, --task_limit 2)。日志 logs/C/smoke/。
- vid_a_robot: loss 0.609 (步 0) -> 0.133 (步 250), 中位 3.37 s/步, 峰值 14.3 GB/卡。
- vid_b_robot: loss 0.967 (步 0) -> 0.089 (步 250), 中位 4.40 s/步 (两个训练同时跑), 峰值 23.0 GB/卡。均无 OOM/NaN, 均低于 5 s/步。
- 闭环 S1 各 1 个 episode, r1 和 r4 都跑完 (0/1, 只验证流程): outputs/eval/<cfg>/smoke/{r1,r4}/libero_spatial/task_03.json; demo=robot_video, LeRobot 1278, 16 帧 top_image; argv[0]=cf_colorspace_eval。
- 下一步: 启动 scripts_C/driver.sh (M4 训练 -> 8.7 中途检查 -> M5 探针和门槛 -> M6 评测), 日志 logs/C/driver.log。

## 2026-11-29 19:50:07 C-M4 trainings running (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- vid_a_robot s42 on GPUs 0-3, vid_b_robot s42 on GPUs 4-7; logs logs/<cfg>/s42/train.log; checkpoints outputs/checkpoints/<cfg>/s42

## 2026-11-30 05:25:09 C-M4 8.7 check of vid_a_robot at step 10000 (10 trials per cell, not a formal result) (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- | cond | TS1 | TO1 | S1 | O1 | total | | --- | --- | --- | --- | --- | --- | | r4 | 9/10 [60-98%] | 7/10 [40-89%] | 6/10 [31-83%] | 4/10 [17-69%] | 26/40 = 65.0% [49.5-77.9%] | | r6 | 0/10 [0-28%] | 0/10 [0-28%] | 0/10 [0-28%] | 0/10 [0-28%] | 0/40 = 0.0% [0.0-8.8%] | 
- files outputs/eval/vid_a_robot/s42/mid_10000/

## 2026-11-30 08:25:09 C-M4 8.7 check of vid_b_robot at step 10000 (10 trials per cell, not a formal result) (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- | cond | TS1 | TO1 | S1 | O1 | total | | --- | --- | --- | --- | --- | --- | | r4 | 9/10 [60-98%] | 8/10 [49-94%] | 0/10 [0-28%] | 0/10 [0-28%] | 17/40 = 42.5% [28.5-57.8%] | | r6 | 4/10 [17-69%] | 1/10 [2-40%] | 0/10 [0-28%] | 0/10 [0-28%] | 5/40 = 12.5% [5.5-26.1%] | 
- files outputs/eval/vid_b_robot/s42/mid_10000/

## 2026-11-30T15:48:33Z — t-20261129233914-d5f44-worker-0
- vid_a_robot 已训完 (19999 存在), vid_b_robot 还需约 4 小时。为不让 GPU 0-3 空等, 手动启动 scripts_C/early_a.sh: vid_a_robot 的探针、训练任务评测 (r1,r4,r6) 和留出任务评测 (r1-r6) 先在 GPU 0-3 上跑; 之后 driver.sh 的 M5/M6 会读到已有结果文件并跳过, 门槛 (8.4) 仍由 driver 判定。

## 2026-11-30 16:49:57 C-M4 trainings running (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- vid_a_robot s42 on GPUs 0-3, vid_b_robot s42 on GPUs 4-7; logs logs/<cfg>/s42/train.log; checkpoints outputs/checkpoints/<cfg>/s42

## 2026-11-30T16:50:02Z — t-20261129233914-d5f44-worker-0 GPU 2 的 EGL 问题
- early_a 里落在 GPU 2 的所有评测进程 (训练任务 r4 TO1/TO2、r6 TS1, 留出 r3/r5/r6 共 12 个) 报 "blank camera image ... broken EGL rendering" 失败 (logs/vid_a_robot/s42/eval_{train,held}/); 其余 GPU 上的进程正常。单进程自检 GPU 2 现在渲染正常 (std 50.26/63.30), 所以只在多进程同时起时出问题。决定: 评测避开 GPU 2 (GOAL 第 2 节允许), 失败的格子在 GPU 0,1,3 上重跑 (scripts_C/retry_a.sh); driver.sh 的 M5/M6 改为 EVG=0,1,3,4,5,6,7、每卡 2-3 个进程、最多 3 遍重跑 (vid_eval 跳过已完成的格子)。训练不受影响 (训练在 GPU 0-3/4-7 正常)。
- 重启 driver.sh (旧 driver 被我 kill, 训练进程独立运行未受影响; M4 循环可重入)。

## 2026-11-30 17:15:45 C-M4 trainings running (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- vid_a_robot s42 on GPUs 0-3, vid_b_robot s42 on GPUs 4-7; logs logs/<cfg>/s42/train.log; checkpoints outputs/checkpoints/<cfg>/s42

## 2026-11-30T18:13:42Z — t-20261129233914-d5f44-worker-0 vid_a_robot 结果 (GPU 0,1,3 上重跑完, 先于 driver 做完)
- 重跑时发现失败进程留下的 .claim 文件会让后续一遍跳过该格子 (vid_eval 退出码 0 但 "FAILED"), 已删除无 json 的 claim 后重跑; driver.sh 的 runeval 现在每遍前自动清理并固定跑 3 遍。
- 训练任务 (8.4): r1 194/200 = 97.0% (门槛 140/200 通过), r4 198/200, r6 0/200。
- 留出任务 (S1 S2 O1 O2, 50 次/格): r1 78/200 (35,0,19,24); r2 2/200; r3 3/200; r4 83/200 (31,1,22,29); r5 2/200; r6 0/200。表: outputs/eval/vid_a_robot/s42/{train,held}/table.md (driver 会生成)。
- 探针: outputs/eval/vid_a_robot/s42/probe.json (其他任务视频使 MAE 0.116 -> 0.124, 屏蔽 -> 0.179)。
- 等 vid_b_robot 训完, driver 接着做它的探针/门槛/留出评测。

## 2026-11-30 20:10:46 C-M4 trainings finished (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- vid_a_robot: loss 0.617 (step 0) -> 0.062 (step 19950), median 3.30 s/step, peak 14.3 GB; vid_b_robot: loss 1.208 (step 0) -> 0.048 (step 19950), median 4.34 s/step, peak 23.0 GB; 

## 2026-11-30 20:13:08 C-M5 probe done (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- outputs/eval/vid_a_robot/s42/probe.json, outputs/eval/vid_b_robot/s42/probe.json

## 2026-11-30 20:45:20 C-M5 training-task gate passed (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
-  vid_a_robot r1 194/200; vid_b_robot r1 193/200; tables outputs/eval/<cfg>/s42/train/table.md; checks outputs/report/check_<cfg>_s42_train.json

## 2026-11-30 21:28:22 C-M6 evaluations done (auto: scripts_C/driver.sh, t-20261129233914-d5f44-worker-0)
- vid_a_robot: | cond | S1 | S2 | O1 | O2 | total | | --- | --- | --- | --- | --- | --- | | r1 | 35/50 [56-81%] | 0/50 [0-7%] | 19/50 [26-52%] | 24/50 [35-61%] | 78/200 = 39.0% [32.5-45.9%] | | r2 | 2/50 [1-13%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 2/200 = 1.0% [0.3-3.6%] | | r3 | 3/50 [2-16%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 3/200 = 1.5% [0.5-4.3%] | | r4 | 31/50 [48-74%] | 1/50 [0-10%] | 22/50 [31-58%] | 29/50 [44-71%] | 83/200 = 41.5% [34.9-48.4%] | | r5 | 2/50 [1-13%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 2/200 = 1.0% [0.3-3.6%] | | r6 | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/200 = 0.0% [0.0-1.9%] | 
- vid_b_robot: | cond | S1 | S2 | O1 | O2 | total | | --- | --- | --- | --- | --- | --- | | r1 | 2/50 [1-13%] | 2/50 [1-13%] | 0/50 [0-7%] | 2/50 [1-13%] | 6/200 = 3.0% [1.4-6.4%] | | r2 | 10/50 [11-33%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 10/200 = 5.0% [2.7-9.0%] | | r3 | 2/50 [1-13%] | 1/50 [0-10%] | 0/50 [0-7%] | 2/50 [1-13%] | 5/200 = 2.5% [1.1-5.7%] | | r4 | 2/50 [1-13%] | 1/50 [0-10%] | 0/50 [0-7%] | 2/50 [1-13%] | 5/200 = 2.5% [1.1-5.7%] | | r5 | 1/50 [0-10%] | 1/50 [0-10%] | 0/50 [0-7%] | 2/50 [1-13%] | 4/200 = 2.0% [0.8-5.0%] | | r6 | 8/50 [8-29%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 8/200 = 4.0% [2.0-7.7%] | 
- protocol checks 0 problems

## 2026-11-30T21:29:57Z — t-20261129233914-d5f44-worker-0 C-M6 完成
- 留出任务 r1-r6 两个模型都跑完 (每格 50 次), 协议核对 0 个问题; vid_a_robot r4 83/200 对 r5 2/200; vid_b_robot r4 5/200, r5 4/200。门槛 r1: 194/200 和 193/200 (>=140)。
- summary_C.md 写在 outputs/report/summary_C.md, state/C_DONE 已写。C 的全部里程碑 (C-M0, M3, M4, M5, M6) 完成。
