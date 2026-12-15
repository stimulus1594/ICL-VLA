Held-out tasks, successes out of 200 (4 tasks x 50), recounted from the per-trial records (scripts/closed_loop.py, outputs/report/closed_loop.json)

| run | paper | c1 | c3 | c1 - c3 | per task c1 (S1 S2 O1 O2) | per task c3 | GOAL.md | table.md | source / note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cf_a_s42 | CF-R | 34 | 0 | 34 | 0 0 13 21 | 0 0 0 0 | 34/0 | - | contextflow_pi05/outputs/eval/cf_a/c1 + c3; with instruction |
| cf_b_s42 | CF-P | 31 | 27 | 4 | 24 7 0 0 | 24 3 0 0 | 31/27 | - | contextflow_pi05/outputs/eval/cf_b/c1 + c3; with instruction |
| cf_a2_s42 | CF* | 138 | 0 | 138 | 35 30 25 48 | 0 0 0 0 | 138/0 | - | demo_swap/outputs/eval/cf_a2/all_task + all_mm; with instruction; demo_swap run, S1 and S2 rendered without the colour-space fix (original rendering) |
| cf_a2_demo_siglip_s42 | CF*+DS | 145 | 0 | 145 | 19 41 37 48 | 0 0 0 0 | 145/0 | - | contextflow_pi05/outputs/eval/cf_a2_demo_siglip_19999/task + mismatch; with instruction |
| cf_a2_full_s42 | CF* (full action expert) | 91 | - | - | 14 0 36 41 | - | 91/- | - | contextflow_pi05/outputs/eval/cf_a2_full_19999/task; with instruction; c3 not measured |
| vid_a_s42 | V-R, human video | 2 | 9 | -7 | 0 2 0 0 | 9 0 0 0 | 2/9 | 2/9 | video_icl/outputs/eval/vid_a/s42/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_a_s43 | V-R, human video | 5 | 9 | -4 | 4 0 0 1 | 7 0 0 2 | 5/9 | 5/9 | video_icl/outputs/eval/vid_a/s43/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_a_ds_s42 | V-R+DS | 16 | 5 | 11 | 14 1 0 1 | 4 0 0 1 | 16/5 | 16/5 | video_icl/outputs/eval/vid_a_ds/s42/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_a_robot_s42 | V-R, robot video | 83 | 2 | 81 | 31 1 22 29 | 2 0 0 0 | 83/2 | 83/2 | video_icl/outputs/eval/vid_a_robot/s42/held/r4 + r5; no instruction; r4 = the task's video, r5 = the paired held-out task's video |
| vid_b_s42 | V-P, human video | 22 | 26 | -4 | 13 1 0 8 | 16 1 0 9 | 22/26 | 22/26 | video_icl/outputs/eval/vid_b/s42/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_b_s43 | V-P, human video | 42 | 39 | 3 | 12 9 0 21 | 10 7 0 22 | 42/39 | 42/39 | video_icl/outputs/eval/vid_b/s43/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_b_ds_s42 | V-P+DS | 9 | 36 | -27 | 7 1 0 1 | 34 1 0 1 | 9/36 | 9/36 | video_icl/outputs/eval/vid_b_ds/s42/held/h4 + h5; no instruction; h4 = the task's video, h5 = the paired held-out task's video |
| vid_b_robot_s42 | V-P, robot video | 5 | 4 | 1 | 2 1 0 2 | 1 1 0 2 | 5/4 | 5/4 | video_icl/outputs/eval/vid_b_robot/s42/held/r4 + r5; no instruction; r4 = the task's video, r5 = the paired held-out task's video |
