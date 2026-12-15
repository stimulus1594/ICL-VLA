# PROGRESS_B

## B-M0 环境 — 2026-11-29T18:06:42Z — t-20261129233922-d9r42-worker-0
- GPU: 8 × 空闲 (nvidia-smi: 每张 3 MiB, 0%)。
- 渲染自检 (libero_spatial 任务 0, 初始状态 0, 10 步 dummy 后, 每张卡 CUDA_VISIBLE_DEVICES=g MUJOCO_EGL_DEVICE_ID=g): 8 张卡全部 俯视 std=50.26, 腕部 std=63.29，完全一致。脚本 logs/B/render_check.py。
- 注意: 评测时 MUJOCO_EGL_DEVICE_ID 必须等于 CUDA_VISIBLE_DEVICES 中的物理卡号。
- 结论: B-M0 通过。等待 state/M2_DONE (每 10 分钟查一次)。
## B-M3 — 2026-11-29T19:15:46Z — t-20261129233922-d9r42-worker-0
- M2_DONE 已出现 (commit 05f398a)，读 M3_SETTINGS: 默认设置，16 帧，siglip_grad 开。
- 启动 vid_b 冒烟 (GPU0-3, 300 步, task_limit 2)，日志 logs/vid_b/smoke/train.log
- B-M3 通过 (2026-11-29T19:50:36Z): vid_b 冒烟 300 步 (task_limit 2): loss 0.853→0.286(50)→0.170(100)→0.119(200)→0.113(250); 4.34 s/步 (<5), 峰值显存 22.97 GB/卡; 未用第 7 节退路, 与 M3_SETTINGS 一致，无需写 M3_SETTINGS_B。日志 logs/vid_b/smoke/train.log。
  闭环 (S1, 1 次, h1 和 h4, 220 步跑完, vid_eval check 0 problems): outputs/eval/vid_b/smoke。成功 0/1 (300 步冒烟模型, 不期望成功)。
## B-M4 训练 — 2026-11-29T19:50:36Z
- 启动 vid_b s42 (GPU0-3) 和 s43 (GPU4-7)，setsid nohup，--resume。日志 logs/vid_b/train_s{42,43}.log，checkpoint outputs/checkpoints/vid_b/s{42,43}。预计 20k×4.3s≈24 h。
- 评测卡: 训练期间 8 卡全占用，中途检查 (10k 步) 需 1-2 张卡，会短暂共用，结果会记录。
- 2026-11-30T08:19:38Z s42 到 10000 步，存档 outputs/checkpoints/vid_b/s42/10000。中途检查 (8.7, 每项 10 次, GPU0 与训练共用, 训练该段 5-8 s/步): h4: TS1 10/10, TO1 8/10, S1 2/10, O1 0/10; h6: TS1 7/10, TO1 8/10, S1 2/10, O1 0/10。结果 outputs/eval/vid_b/s42/mid_10000。留出任务上 h4≈h6，尚未见视频起作用；按 8.7 不改训练配置，只记录。
- 2026-11-30T08:57:49Z s43 10000 步中途检查 (GPU4 共用): h4: TS1 9/10, TO1 8/10, S1 4/10, O1 0/10; h6: TS1 10/10, TO1 9/10, S1 6/10, O1 0/10。outputs/eval/vid_b/s43/mid_10000。同样 h4≈h6。
- 2026-11-30T20:17:50Z 两个种子训完 20k 步，存档 s42/{10000,19999}, s43/{10000,19999}。
- 2026-11-30T20:23:10Z 离线探针 (8.6) 完成: outputs/eval/vid_b/s{42,43}/probe.json。启动训练任务门槛 (8.4) h1,h4,h6 × TS1,TS2,TO1,TO2 × 50 次，outputs/eval/vid_b/s{42,43}/train。
- 2026-11-30T20:48:26Z 训练任务门槛 (8.4) 完成，h1 合计 s42 198/200, s43 见 summary_B.md，均 ≥70% 通过。启动留出任务评测 (8.2) h1-h6,h7_d1,h7_d2 × 4 任务 × 50 次，outputs/eval/vid_b/s{42,43}/held。
## B-M5/B-M6 完成 — 2026-11-30T21:48:53Z — t-20261129233922-d9r42-worker-0
- 门槛 (8.4): h1 s42 198/200, s43 191/200，通过。探针 (8.6): 换视频不改变动作 (≈0.001)。
- 留出任务评测 (8.2) 两个种子全部条件完成，vid_eval check 0 problems。h4: s42 22/200, s43 42/200；h5: 26/39；h6: 34/51；O1 全为 0。
- 配对检验: h4 vs h5 p=1 (400 对)；h4 vs h6 p=0.019 (h6 更好)；h1 vs h2 p=0.89；h1 vs h3 p=0.41。
- 写好 outputs/report/summary_B.md 和 state/B_DONE。
