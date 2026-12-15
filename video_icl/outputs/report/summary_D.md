# summary_D: vid_a_ds / vid_b_ds (human-video demos, separate demo SigLIP), seed 42

Machine D (t-20261129224425-xl5lq-worker-0). Generated 2026-11-30 22:41:03 UTC by `logs/D/scripts/summary_D.py` from the files listed in the last section; numbers are "successes / trials [Wilson 95% interval, %]". Code: branch `video_icl_D`, tag `video_icl_D_m2` (922336b). Execution record: `PROGRESS_D.md`.

## 要点（手写，数字都来自下面各节的表）

- **训练任务门槛两个都通过**（第 5 节）：h1 合计 vid_a_ds 191/200 = 95.5%，vid_b_ds 187/200 = 93.5%，都不低于 70%。训练任务上只给视频（h4）也接近满分（185/200、191/200），什么都不给（h6）只有 6/200、25/200。所以在训练任务上，两个模型都是从视频认出要做哪个任务。
- **留出任务的成功率很低，有差别的只有 S1**（第 6 节）。O1 在所有条件下都是 0/50，S2 和 O2 每个条件最多 2/50。
  - vid_a_ds：h4 16/200（S1 14/50），h5 5/200，h6 3/200。h4 对 h5 是 14 比 3（p = 0.013），h4 对 h6 是 14 比 1（p = 0.00098）（第 7 节）。换成同任务的另两条视频（h7）是 16/200、17/200，和 h4 相当。
  - vid_b_ds：h4 9/200（S1 7/50），**h5 反而是 36/200（S1 34/50）**，h4 对 h5 是 3 比 30（p = 1.4e-6）。S1 换成同任务的 demo_01、demo_02（h7）是 35/50、27/50。也就是说，vid_b_ds 在 S1 上确实读了视频，但成功率主要看给的是哪一条视频：S1 自己的 demo_00 偏偏最差，S2 的 demo_00 和 S1 的另两条都好得多。给指令时也一样：h1 6/50，h3（S2 的视频）44/50。
- **离线探针**（第 8 节，不给指令）：换成配对任务的视频，预测动作的平均变化是 vid_a_ds 0.0256、vid_b_ds 0.0241。CF-A' 换示范图像时只有 0.0003–0.0006（`contextflow_pi05/outputs/report/CFA2.md`）。分任务看，变化都集中在 Spatial：S1、S2 是 0.04–0.06，O1、O2 是 0.0006–0.0014。所以两个模型都读了视频，但只在 Spatial 两个任务上；Object 两个任务的视频几乎没被读。
  - 误差这边：vid_a_ds 换成配对任务的视频后 MAE 增加 0.0025（S1 0.1299 → 0.1371）。vid_b_ds 的 MAE 反而降了 0.0006，S1 是 0.1187 → 0.1123，换成 S1 的 demo_01 降到 0.1074。这和闭环里 S1 demo_00 最差是一致的。
  - 屏蔽示范时变化最大（0.148、0.097），打乱帧序几乎没影响（0.0004、0.0007）。
- **给指令（h1）也不高**：vid_a_ds 18/200，vid_b_ds 9/200。作为参照，只给指令的 B0 是 20/200（GOAL.md 第 9 节；A 复制的 `outputs/baselines/b0`）。
- **demo_img**（第 3 节）：冒烟 300 步后 23 个张量都离开了 pi05_base 的值，相对 L2 变化中位数 4.3e-4（vid_a_ds）和 4.6e-4（vid_b_ds）。训练中一直在变，到第 19999 步中位数是 4.4e-3 和 3.5e-3，和当前图像的 SigLIP（4.2e-3、3.5e-3）同一个量级。两套 SigLIP 互不相同。
- **代价**（第 2 节）：每步 3.29 s（vid_a_ds）和 4.37 s（vid_b_ds），JAX 峰值 16.4 GB/卡和 24.2 GB/卡，都在 4 张卡上。和对照模型的比较在 REPORT_D.md。
- **注意**：vid_a_ds 训完后照任务书第 3 节在 0–3 号卡上马上评测。因为这台机器的 EGL 设备顺序和 CUDA 不同（`PROGRESS_D.md` 11-30 08:50），渲染落在了 vid_b_ds 训练用的 4–7 号卡上，vid_b_ds 第 15250–15700 步慢到 5.5–6.5 s/步，一共多花约 13 分钟。结果不受影响。
- 留出任务评测用的人手视频（每条取 16 帧中的 8 帧）：`outputs/report/held_videos_D.png`。S1 的 demo_00、demo_01、demo_02 和 S2 的 demo_00 看上去都是先拿起黑碗、再放到盘子上；单看画面，看不出 demo_00 为什么最差。

## 1. Settings actually used

| model | control | demo frames | demo SigLIP | demo path gradient | GPUs (FSDP) | batch | steps | lr | seed | instruction dropout | code |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | vid_a | 16 | separate (demo_img) | yes (demo_img trained) | 0,1,2,3 (4) | 32 | 20000 | cosine, warmup 1000, peak 2.5e-05, end 2.5e-06 | 42 | 0.5 | 922336b video_icl_D_m2 |
| vid_b_ds | vid_b | 16 | separate (demo_img) | yes (demo_img trained) | 4,5,6,7 (4) | 32 | 20000 | cosine, warmup 1000, peak 2.5e-05, end 2.5e-06 | 42 | 0.5 | 922336b video_icl_D_m2 |

All from `outputs/checkpoints/<model>/s42/train_config.json` (one line per start; the last line is shown) and the launch lines of the training logs. state/M3_SETTINGS: 16 frames, demo path with gradient, no fallback of GOAL.md 7; no M3_SETTINGS_B / M3_SETTINGS_C existed when D started.

## 2. Training

| model | launches | last step | loss at 0 / 1k / 5k / 10k / 15k / last | s/step median [p10, p90] | wall hours | JAX peak GB / GPU | nvidia-smi GB / GPU (max, median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 1 | 19950 | 0.6184 / 0.1438 / 0.0986 / 0.0840 / 0.0712 / 0.0626 | 3.29 [3.27, 3.34] | 18.5 | 16.4 | 34.5, 34.5 (GPUs [0, 1], 111 snapshots) |
| vid_b_ds | 1 | 19950 | 1.0389 / 0.1352 / 0.0941 / 0.0760 / 0.0592 / 0.0483 | 4.37 [4.34, 4.43] | 24.5 | 24.2 | 68.5, 66.5 (GPUs [4, 5, 6, 7], 147 snapshots) |

Loss: mean training loss of the 50 steps before each log line (the logged "last" is the step shown). s/step: wall seconds per step between log lines (includes data loading and checkpoint saving), the first logged step of each start (compilation) left out; wall hours = sum over the log lines. JAX peak: `peak_mem_gb` of the log (largest peak_bytes_in_use over the process's GPUs). nvidia-smi: memory in use on the model's GPUs that ran no evaluation process during training (0-1 for vid_a_ds, 4-7 for vid_b_ds), every 10 minutes (`logs/D/monitor.log`); it includes what the XLA allocator keeps reserved. The vid_b_ds maximum includes the EGL render contexts of D's mid-checks and of the vid_a_ds evaluation, which landed on GPUs 4-7 (EGL device order, PROGRESS_D.md 11-30 08:50); the median is the training alone. Curves: `outputs/report/train_curves_D.png`.

## 3. demo_img against pi05_base's SigLIP

| model | checkpoint | tower | tensors changed | relative L2 change min / median / max | smallest fraction of changed elements |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | outputs/checkpoints/vid_a_ds/smoke/299 | demo_img | 23/23 | 3.77e-05 / 4.26e-04 / 6.06e-03 | 0.869 |
| vid_a_ds | outputs/checkpoints/vid_a_ds/smoke/299 | PaliGemma/img | 23/23 | 6.43e-05 / 6.68e-04 / 1.07e-02 | 0.886 |
| vid_a_ds | outputs/checkpoints/vid_a_ds/s42/19999 | demo_img | 23/23 | 4.00e-04 / 4.41e-03 / 7.40e-02 | 0.886 |
| vid_a_ds | outputs/checkpoints/vid_a_ds/s42/19999 | PaliGemma/img | 23/23 | 5.05e-04 / 4.25e-03 / 7.82e-02 | 0.906 |
| vid_b_ds | outputs/checkpoints/vid_b_ds/smoke/299 | demo_img | 23/23 | 3.43e-05 / 4.56e-04 / 5.59e-03 | 0.867 |
| vid_b_ds | outputs/checkpoints/vid_b_ds/smoke/299 | PaliGemma/img | 23/23 | 6.11e-05 / 6.68e-04 / 9.37e-03 | 0.883 |
| vid_b_ds | outputs/checkpoints/vid_b_ds/s42/19999 | demo_img | 23/23 | 4.10e-04 / 3.52e-03 / 7.23e-02 | 0.887 |
| vid_b_ds | outputs/checkpoints/vid_b_ds/s42/19999 | PaliGemma/img | 23/23 | 4.96e-04 / 3.54e-03 / 6.82e-02 | 0.901 |

relative L2 change = |W - W_pi05base| / |W_pi05base| per tensor (`logs/D/scripts/demo_img_check.py`; files `outputs/report/demo_img_check_<model>_{smoke,s42}_D.json`). Both towers start from pi05_base's PaliGemma/img (unit test 3 of D-M2).

During training (every saved checkpoint, `outputs/report/demo_img_check_<model>_s42_<step>_D.json`; step 19999 is the final file above): median relative L2 change from pi05_base's SigLIP, demo_img / PaliGemma/img. All 23 tensors of both towers had changed at every step unless noted.

| model | 2000 | 4000 | 6000 | 8000 | 10000 | 12000 | 14000 | 16000 | 18000 | 19999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 1.9e-03 / 2.0e-03 | 2.9e-03 / 2.8e-03 | 3.5e-03 / 3.6e-03 | 3.9e-03 / 3.9e-03 | 4.1e-03 / 4.0e-03 | 4.3e-03 / 4.1e-03 | 4.4e-03 / 4.1e-03 | 4.5e-03 / 4.1e-03 | 4.5e-03 / 4.2e-03 | 4.4e-03 / 4.2e-03 |
| vid_b_ds | 1.5e-03 / 2.0e-03 | 2.2e-03 / 2.7e-03 | 2.7e-03 / 2.9e-03 | 3.1e-03 / 3.2e-03 | 3.3e-03 / 3.4e-03 | 3.5e-03 / 3.5e-03 | 3.5e-03 / 3.5e-03 | 3.5e-03 / 3.5e-03 | 3.5e-03 / 3.5e-03 | 3.5e-03 / 3.5e-03 |

## 4. Mid-training check (step 10000, 10 trials each, GOAL.md 8.7; not a result)

**vid_a_ds**

| cond | TS1 | TO1 | S1 | O1 | total (40) |
| --- | --- | --- | --- | --- | --- |
| h4 (task's video, no instruction) | 7/10 [40, 89] | 9/10 [60, 98] | 3/10 [11, 60] | 0/10 [0, 28] | 19/40 = 47.5% [32.9, 62.5] |
| h6 (no demo, no instruction) | 0/10 [0, 28] | 0/10 [0, 28] | 0/10 [0, 28] | 0/10 [0, 28] | 0/40 = 0.0% [0.0, 8.8] |

**vid_b_ds**

| cond | TS1 | TO1 | S1 | O1 | total (40) |
| --- | --- | --- | --- | --- | --- |
| h4 (task's video, no instruction) | 9/10 [60, 98] | 8/10 [49, 94] | 5/10 [24, 76] | 0/10 [0, 28] | 22/40 = 55.0% [39.8, 69.3] |
| h6 (no demo, no instruction) | 1/10 [2, 40] | 6/10 [31, 83] | 0/10 [0, 28] | 0/10 [0, 28] | 7/40 = 17.5% [8.7, 31.9] |

## 5. Training-task gate (GOAL.md 8.4; h1 total must be at least 70%)

**vid_a_ds** (h1 total 191/200 = 95.5%: gate PASSED)

| cond | TS1 | TS2 | TO1 | TO2 | total (200) |
| --- | --- | --- | --- | --- | --- |
| h1 (task's video + instruction) | 49/50 [90, 100] | 45/50 [79, 96] | 49/50 [90, 100] | 48/50 [87, 99] | 191/200 = 95.5% [91.7, 97.6] |
| h4 (task's video, no instruction) | 49/50 [90, 100] | 42/50 [71, 92] | 46/50 [81, 97] | 48/50 [87, 99] | 185/200 = 92.5% [88.0, 95.4] |
| h6 (no demo, no instruction) | 6/50 [6, 24] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 6/200 = 3.0% [1.4, 6.4] |

**vid_b_ds** (h1 total 187/200 = 93.5%: gate PASSED)

| cond | TS1 | TS2 | TO1 | TO2 | total (200) |
| --- | --- | --- | --- | --- | --- |
| h1 (task's video + instruction) | 50/50 [93, 100] | 41/50 [69, 90] | 47/50 [84, 98] | 49/50 [90, 100] | 187/200 = 93.5% [89.2, 96.2] |
| h4 (task's video, no instruction) | 50/50 [93, 100] | 44/50 [76, 94] | 48/50 [87, 99] | 49/50 [90, 100] | 191/200 = 95.5% [91.7, 97.6] |
| h6 (no demo, no instruction) | 1/50 [0, 10] | 12/50 [14, 37] | 12/50 [14, 37] | 0/50 [0, 7] | 25/200 = 12.5% [8.6, 17.8] |

## 6. Held-out tasks (GOAL.md 8.2; 50 trials, init states 0-49, seed 7, replan 5, colour fix)

**vid_a_ds**

| cond | S1 | S2 | O1 | O2 | total (200) |
| --- | --- | --- | --- | --- | --- |
| h1 (task's video + instruction) | 15/50 [19, 44] | 1/50 [0, 10] | 0/50 [0, 7] | 2/50 [1, 13] | 18/200 = 9.0% [5.8, 13.8] |
| h2 (no demo + instruction) | 8/50 [8, 29] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 8/200 = 4.0% [2.0, 7.7] |
| h3 (paired task's video + instruction) | 3/50 [2, 16] | 0/50 [0, 7] | 0/50 [0, 7] | 2/50 [1, 13] | 5/200 = 2.5% [1.1, 5.7] |
| h4 (task's video, no instruction) | 14/50 [17, 42] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 16/200 = 8.0% [5.0, 12.6] |
| h5 (paired task's video, no instruction) | 4/50 [3, 19] | 0/50 [0, 7] | 0/50 [0, 7] | 1/50 [0, 10] | 5/200 = 2.5% [1.1, 5.7] |
| h6 (no demo, no instruction) | 3/50 [2, 16] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 3/200 = 1.5% [0.5, 4.3] |
| h7_d1 (task's demo_01, no instruction) | 12/50 [14, 37] | 2/50 [1, 13] | 0/50 [0, 7] | 2/50 [1, 13] | 16/200 = 8.0% [5.0, 12.6] |
| h7_d2 (task's demo_02, no instruction) | 15/50 [19, 44] | 0/50 [0, 7] | 0/50 [0, 7] | 2/50 [1, 13] | 17/200 = 8.5% [5.4, 13.2] |
| h7 (demo_01 + demo_02 together) | 27/100 [19, 36] | 2/100 [1, 7] | 0/100 [0, 4] | 4/100 [2, 10] | 33/400 = 8.2% [5.9, 11.4] |

**vid_b_ds**

| cond | S1 | S2 | O1 | O2 | total (200) |
| --- | --- | --- | --- | --- | --- |
| h1 (task's video + instruction) | 6/50 [6, 24] | 2/50 [1, 13] | 0/50 [0, 7] | 1/50 [0, 10] | 9/200 = 4.5% [2.4, 8.3] |
| h2 (no demo + instruction) | 1/50 [0, 10] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 1/200 = 0.5% [0.1, 2.8] |
| h3 (paired task's video + instruction) | 44/50 [76, 94] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 46/200 = 23.0% [17.7, 29.3] |
| h4 (task's video, no instruction) | 7/50 [7, 26] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 9/200 = 4.5% [2.4, 8.3] |
| h5 (paired task's video, no instruction) | 34/50 [54, 79] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 36/200 = 18.0% [13.3, 23.9] |
| h6 (no demo, no instruction) | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| h7_d1 (task's demo_01, no instruction) | 35/50 [56, 81] | 0/50 [0, 7] | 0/50 [0, 7] | 1/50 [0, 10] | 36/200 = 18.0% [13.3, 23.9] |
| h7_d2 (task's demo_02, no instruction) | 27/50 [40, 67] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 29/200 = 14.5% [10.3, 20.0] |
| h7 (demo_01 + demo_02 together) | 62/100 [52, 71] | 1/100 [0, 5] | 0/100 [0, 4] | 2/100 [1, 7] | 65/400 = 16.2% [13.0, 20.2] |

## 7. Paired tests inside D (two-sided exact McNemar, 200 (task, init state) pairs of the held-out tasks)

| model | comparison | first | second | only first | only second | p |
| --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | h4 vs h5 | 16/200 | 5/200 | 14 | 3 | 0.013 |
| vid_a_ds | h4 vs h6 | 16/200 | 3/200 | 14 | 1 | 0.00098 |
| vid_a_ds | h1 vs h2 | 18/200 | 8/200 | 15 | 5 | 0.041 |
| vid_a_ds | h1 vs h3 | 18/200 | 5/200 | 16 | 3 | 0.0044 |
| vid_b_ds | h4 vs h5 | 9/200 | 36/200 | 3 | 30 | 1.4e-06 |
| vid_b_ds | h4 vs h6 | 9/200 | 0/200 | 9 | 0 | 0.0039 |
| vid_b_ds | h1 vs h2 | 9/200 | 1/200 | 8 | 0 | 0.0078 |
| vid_b_ds | h1 vs h3 | 9/200 | 46/200 | 3 | 40 | 3.0e-09 |

only first / only second: pairs where only the first / only the second condition succeeded.

## 8. Offline probe (GOAL.md 8.6; mean over S1 S2 O1 O2, 24 query frames per task)

MAE: mean absolute error of the first 5 predicted actions (7 dims, unnormalised) against the recorded actions; change: mean absolute difference to the prediction with the task's true video under the same instruction setting.

**vid_a_ds** (`outputs/eval/vid_a_ds/s42/probe.json`)

| instruction | demo | MAE | change | MAE - MAE(true) |
| --- | --- | --- | --- | --- |
| without | true | 0.1165 | 0.0000 | +0.0000 |
| without | other_task | 0.1190 | 0.0256 | +0.0025 |
| without | masked | 0.1712 | 0.1477 | +0.0547 |
| without | shuffled | 0.1165 | 0.0004 | -0.0000 |
| without | same_task_other | 0.1166 | 0.0016 | +0.0001 |
| with | true | 0.1179 | 0.0000 | +0.0000 |
| with | other_task | 0.1204 | 0.0256 | +0.0024 |
| with | masked | 0.1628 | 0.1397 | +0.0448 |
| with | shuffled | 0.1179 | 0.0004 | -0.0000 |
| with | same_task_other | 0.1180 | 0.0017 | +0.0001 |

Per task, without instruction, other_task: S1 change 0.0598, MAE 0.1299 -> 0.1371; S2 change 0.0412, MAE 0.1364 -> 0.1392; O1 change 0.0006, MAE 0.1159 -> 0.1159; O2 change 0.0007, MAE 0.0837 -> 0.0838

**vid_b_ds** (`outputs/eval/vid_b_ds/s42/probe.json`)

| instruction | demo | MAE | change | MAE - MAE(true) |
| --- | --- | --- | --- | --- |
| without | true | 0.1150 | 0.0000 | +0.0000 |
| without | other_task | 0.1144 | 0.0241 | -0.0006 |
| without | masked | 0.1414 | 0.0969 | +0.0263 |
| without | shuffled | 0.1150 | 0.0007 | -0.0000 |
| without | same_task_other | 0.1120 | 0.0132 | -0.0030 |
| with | true | 0.1139 | 0.0000 | +0.0000 |
| with | other_task | 0.1134 | 0.0214 | -0.0005 |
| with | masked | 0.1416 | 0.0973 | +0.0277 |
| with | shuffled | 0.1139 | 0.0007 | +0.0001 |
| with | same_task_other | 0.1114 | 0.0132 | -0.0025 |

Per task, without instruction, other_task: S1 change 0.0398, MAE 0.1187 -> 0.1123; S2 change 0.0543, MAE 0.1372 -> 0.1416; O1 change 0.0011, MAE 0.1169 -> 0.1169; O2 change 0.0014, MAE 0.0872 -> 0.0868

## 9. Protocol checks

- vid_a_ds held: `contextflow.vid_eval check`: 32 files, 0 problems; independent re-check (`summary_D.py`): 32/32 files, 0 problems
- vid_a_ds train: `contextflow.vid_eval check`: 12 files, 0 problems; independent re-check (`summary_D.py`): 12/12 files, 0 problems
- vid_a_ds mid_10000: `contextflow.vid_eval check`: 8 files, 0 problems; independent re-check (`summary_D.py`): 8/8 files, 0 problems
- vid_b_ds held: `contextflow.vid_eval check`: 32 files, 0 problems; independent re-check (`summary_D.py`): 32/32 files, 0 problems
- vid_b_ds train: `contextflow.vid_eval check`: 12 files, 0 problems; independent re-check (`summary_D.py`): 12/12 files, 0 problems
- vid_b_ds mid_10000: `contextflow.vid_eval check`: 8 files, 0 problems; independent re-check (`summary_D.py`): 8/8 files, 0 problems

vid_eval check verifies for every file: suite and task, number of trials, init states 0..n-1, seed 7, replan 5, demo arguments and the demo actually used (LIBERO-Ego video or none) against the condition, config, checkpoint, the colour fix (argv[0] = cf_colorspace_eval) and the success count. The independent re-check repeats this with its own code, including the expected LIBERO-Ego video of every condition (own task's demo_00 / demo_01 / demo_02, the paired task's demo_00, or none) and the checkpoint step.

## 10. Files

- vid_a_ds: checkpoints `outputs/checkpoints/vid_a_ds/s42/{10000,19999}`; results `outputs/eval/vid_a_ds/s42/{held,train,mid_10000}/<cond>/<suite>/task_XX.json` (videos next to them), probe `outputs/eval/vid_a_ds/s42/probe.json`, checks `outputs/eval/vid_a_ds/s42/check_{held,train}.json`; training log `logs/D/train_vid_a_ds_s42.log`; evaluation logs `logs/D/eval_vid_a_ds/` and `logs/D/after_train_vid_a_ds.log`.
- vid_b_ds: checkpoints `outputs/checkpoints/vid_b_ds/s42/{10000,19999}`; results `outputs/eval/vid_b_ds/s42/{held,train,mid_10000}/<cond>/<suite>/task_XX.json` (videos next to them), probe `outputs/eval/vid_b_ds/s42/probe.json`, checks `outputs/eval/vid_b_ds/s42/check_{held,train}.json`; training log `logs/D/train_vid_b_ds_s42.log`; evaluation logs `logs/D/eval_vid_b_ds/` and `logs/D/after_train_vid_b_ds.log`.
- smoke runs (D-M3): `outputs/checkpoints/<model>/smoke/299`, `outputs/eval/<model>/smoke/`, `logs/D/smoke_<model>.log`.
- this summary: `outputs/report/summary_D.md`, numbers `outputs/report/summary_D.json`, curves `outputs/report/train_curves_D.png`; scripts `logs/D/scripts/`.

