# PROGRESS_A（机器 A，负责人）

主机：t-20261126001512-qkjhj-worker-0。所有时间都是 UTC。

## 2026-11-29 18:05 A-M0 环境（部分通过：GPU 不空闲，已停下来问）

- **GPU 不空闲。** 8 张 H20 都被另一个会话的 `cf_a2_demo_siglip` 训练占着：pid 1433904，8 卡 FSDP，每卡 20.5 GB，利用率 100%。日志在 `contextflow_pi05/logs/train_cf_a2_demo_siglip.log`。18:05 时在 4.5k/20k 步，1.8 s/步，预计 11-30 约 02:00 训完。训完后 `contextflow_pi05/logs/after_a2_demo_siglip.sh`（pid 1434787）还要在 8 张卡上跑 c1/c2/c3 评测和探针。
  - 按第 12 节"M0 不通过：卡不够"，18:05 用 send_message（warning）问了用户 A 从 M3 起用哪些卡。这两个进程我没有动。
  - 不用 GPU 的部分（M0 其余项、M1、M2）先做。
- **渲染自检**（`python -m contextflow.render_check`，结果在 `outputs/report/render_check.json`，日志 `logs/m0_render_check.log`）。做法：libero_spatial 任务 0，初始状态 0，env seed 7，10 步等待后取送进策略的 224×224 图。8 张卡渲染出的图逐像素相同：俯视标准差 50.26，腕部 63.29。只用 EGL，约 10 秒，对另一个训练没有影响。所以 8 张卡评测都能用。
- **worktree**：`git -C contextflow_pi05/code worktree add video_icl/code -b video_icl ad998e2`。原工作区仍在 `contextflow` 分支（ce84a63），没有改动。
- **env.sh**：`video_icl/env.sh` 照 `contextflow_pi05/env.sh` 抄，改了三处：PYTHONPATH 第一项换成 `$VID_ROOT/code`；末尾加 `$ZW_ROOT/embodied_icl`；加 `export VID_ROOT`。
- **原有 12 个单元测试**：在 ad998e2 上跑 `JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_contextflow.py`，结果 12 passed，用时 611 s。日志 `logs/m0_unit_tests.log`。

## 2026-11-29 18:23 A-M1 数据（通过）

- 脚本 `contextflow/prep_ego.py`（commit 73fdea5）。`extract` 用 48 个进程，35 秒抽完 2,000 条视频。`check` 逐个核对 2,000 个文件，0 个问题。日志 `logs/m1_extract.log`、`logs/m1_check.log`，汇总 `outputs/report/ego_frames_summary.json`。
  - 做法：用 PyAV 解码 mp4。每条视频取 N=16 和 N=32 两组帧，下标都是 `round(linspace(0, n−1, N))`，首尾帧都在。用 `openpi_client.image_tools.resize_with_pad` 缩到 224×224，保持宽高比、补黑边：640×480 缩成 224×168，上下各补 28 行。
  - 存成 `data/ego_frames/<suite>/task<NN>/demo_<KK>.npz`（np.savez，不压缩），键是 `frames16`、`idx16`、`frames32`、`idx32`、`n_frames`、`n_frames_manifest`。总共 14.45 GB。
  - 只读视频像素。hdf5（手部关节、头部位姿）和标定文件都没有读。
- **验收**：
  - 2,000 条全部抽出。解码帧数等于 manifest 的 `n_frames`，也等于视频流报的帧数。两组下标都等于 `round(linspace(0, n−1, N))`。
  - 没有黑屏：所有帧里画面区域均值最低 63.3，标准差最低 31.5；补边像素全是 0。
  - 检查图 `outputs/report/ego_frames_check.png`：每个套件 2 条（task 0 的 demo_00，以及一个留出任务或最后一个任务的 demo_25），各取首、中、尾三帧。我看过了，8 条都能看到人手和手臂，场景正常，没有黑屏。有几条的首帧里手还没进画面，中、尾帧里都有。
  - 留出任务视频时长的中位数：S1 4.91 s，S2 4.34 s，O1 4.70 s，O2 5.14 s。
- **任务对应**：LIBERO-Ego 的 `(suite, task_id)` 就是 `libero4/suite_map.json` 的 `(suite, suite_task_id)`。脚本逐个核对过，40 个指令完全一致。下表的角色列来自 `splits.json`：
  - train 是 `text_train_task_indices` 里的 36 个任务；
  - S1/S2/O1/O2 是 `held_out`；
  - 括号里的 TS1/TS2/TO1/TO2 是 `train_eval_tasks`。

| LeRobot task_index | cf_task_id | suite | suite_task_id = LIBERO-Ego task_id | LIBERO-Ego 目录 | 角色 | 指令 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 100 | libero_10 | 4 | libero_10/task04 | train | put the white mug on the left plate and put the yellow and white mug on the right plate |
| 1 | 101 | libero_10 | 6 | libero_10/task06 | train | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| 2 | 102 | libero_10 | 9 | libero_10/task09 | train | put the yellow and white mug in the microwave and close it |
| 3 | 103 | libero_10 | 2 | libero_10/task02 | train | turn on the stove and put the moka pot on it |
| 4 | 104 | libero_10 | 7 | libero_10/task07 | train | put both the alphabet soup and the cream cheese box in the basket |
| 5 | 105 | libero_10 | 0 | libero_10/task00 | train | put both the alphabet soup and the tomato sauce in the basket |
| 6 | 106 | libero_10 | 8 | libero_10/task08 | train | put both moka pots on the stove |
| 7 | 107 | libero_10 | 1 | libero_10/task01 | train | put both the cream cheese box and the butter in the basket |
| 8 | 108 | libero_10 | 3 | libero_10/task03 | train | put the black bowl in the bottom drawer of the cabinet and close it |
| 9 | 109 | libero_10 | 5 | libero_10/task05 | train | pick up the book and place it in the back compartment of the caddy |
| 10 | 110 | libero_goal | 8 | libero_goal/task08 | train | put the bowl on the plate |
| 11 | 111 | libero_goal | 9 | libero_goal/task09 | train | put the wine bottle on the rack |
| 12 | 112 | libero_goal | 3 | libero_goal/task03 | train | open the top drawer and put the bowl inside |
| 13 | 113 | libero_goal | 6 | libero_goal/task06 | train | put the cream cheese in the bowl |
| 14 | 114 | libero_goal | 2 | libero_goal/task02 | train | put the wine bottle on top of the cabinet |
| 15 | 115 | libero_goal | 5 | libero_goal/task05 | train | push the plate to the front of the stove |
| 16 | 116 | libero_goal | 7 | libero_goal/task07 | train | turn on the stove |
| 17 | 117 | libero_goal | 1 | libero_goal/task01 | train | put the bowl on the stove |
| 18 | 118 | libero_goal | 4 | libero_goal/task04 | train | put the bowl on top of the cabinet |
| 19 | 119 | libero_goal | 0 | libero_goal/task00 | train | open the middle drawer of the cabinet |
| 20 | 120 | libero_object | 9 | libero_object/task09 | train (TO1) | pick up the orange juice and place it in the basket |
| 21 | 121 | libero_object | 4 | libero_object/task04 | train (TO2) | pick up the ketchup and place it in the basket |
| 22 | 122 | libero_object | 1 | libero_object/task01 | train | pick up the cream cheese and place it in the basket |
| 23 | 123 | libero_object | 3 | libero_object/task03 | train | pick up the bbq sauce and place it in the basket |
| 24 | 124 | libero_object | 0 | libero_object/task00 | train | pick up the alphabet soup and place it in the basket |
| 25 | 125 | libero_object | 7 | libero_object/task07 | **O1** | pick up the milk and place it in the basket |
| 26 | 126 | libero_object | 2 | libero_object/task02 | train | pick up the salad dressing and place it in the basket |
| 27 | 127 | libero_object | 6 | libero_object/task06 | train | pick up the butter and place it in the basket |
| 28 | 128 | libero_object | 5 | libero_object/task05 | **O2** | pick up the tomato sauce and place it in the basket |
| 29 | 129 | libero_object | 8 | libero_object/task08 | train | pick up the chocolate pudding and place it in the basket |
| 30 | 130 | libero_spatial | 6 | libero_spatial/task06 | train (TS1) | pick up the black bowl next to the cookie box and place it on the plate |
| 31 | 131 | libero_spatial | 4 | libero_spatial/task04 | train (TS2) | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| 32 | 132 | libero_spatial | 5 | libero_spatial/task05 | train | pick up the black bowl on the ramekin and place it on the plate |
| 33 | 133 | libero_spatial | 7 | libero_spatial/task07 | train | pick up the black bowl on the stove and place it on the plate |
| 34 | 134 | libero_spatial | 0 | libero_spatial/task00 | train | pick up the black bowl between the plate and the ramekin and place it on the plate |
| 35 | 135 | libero_spatial | 3 | libero_spatial/task03 | **S1** | pick up the black bowl on the cookie box and place it on the plate |
| 36 | 136 | libero_spatial | 8 | libero_spatial/task08 | **S2** | pick up the black bowl next to the plate and place it on the plate |
| 37 | 137 | libero_spatial | 1 | libero_spatial/task01 | train | pick up the black bowl next to the ramekin and place it on the plate |
| 38 | 138 | libero_spatial | 2 | libero_spatial/task02 | train | pick up the black bowl from table center and place it on the plate |
| 39 | 139 | libero_spatial | 9 | libero_spatial/task09 | train | pick up the black bowl on the wooden cabinet and place it on the plate |

- **训练用的人手视频是 36 × 50 = 1,800 条**：上表 36 个 train 任务，每个 50 条（`ego_frames_summary.json` 的 `training_videos`）。
- **4 个留出任务的 200 条已排除**：`libero_spatial/task03`、`libero_spatial/task08`、`libero_object/task07`、`libero_object/task05` 各 50 条，只在评测时用作示范。M2 的数据代码会检查这一点：训练任务里出现留出任务就报错，单元测试也覆盖了。

## 2026-11-29 19:09 A-M2 代码（通过）

- **提交**：`video_icl` 分支 05f398a，已打 tag `video_icl_m2`。从现在起 `video_icl/code` 冻结。M1 的脚本在前一个提交 73fdea5。
- **单元测试**：`JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests`，19 passed，用时 1118 s（原有 12 个 + 新增 7 个）。日志 `logs/m2_unit_tests.log`。新增的 7 个在 `contextflow/tests/test_video.py`：
  1. `test_demo_tokens_64`：四个真实配置都是 64 个示范 token，来自一路 16 帧；只有图像压缩器（4 层、64 query、宽 1024、16 头、16 个时间位置编码、1 路相机），没有状态和动作压缩器。还核对了各配置的初始化、状态输入、示范来源、指令 dropout、步数、batch、存档目录。小模型实算也是 64 个 token。
  2. `test_attention_mask_video`：示范块内部双向，看不到当前块和动作；当前块看得到示范；状态和动作 token 看得到全部；padding 被屏蔽；示范被屏蔽时谁都看不到它。
  3. `test_masked_demo_content_irrelevant_video`：示范被屏蔽时，换掉视频帧，动作和 loss 逐位相同；不屏蔽时会变；用 KV 缓存和不用结果一样。
  4. `test_demo_siglip_grad`：只对示范 token 求和再求梯度，开关打开时 SigLIP 拿到的梯度范数是 1.8e5，关闭时正好是 0。在训练 loss 里，开和关的 SigLIP 梯度差 9.4（总范数 36.5），说明示范这一路确实贡献了梯度。vid 配置的可训练参数里包括 SigLIP。
  5. `test_train_3_steps_save_reload_and_policy_modes`：debug_vid 用真实数据和人手视频训 3 步，保存、重新加载、采样都正常。再用这个 checkpoint 逐个检查评测策略的 6 种示范：S1 上 `human`→task03/demo_00；`--demo_index 2`→demo_02；`human_mismatch`→task08/demo_00；`robot_video`→LeRobot 1278 号的俯视 16 帧；`robot_video_mismatch`→1280；`none`。O2 的 mismatch 是 O1（task07）。视频模型拒绝 CF 的示范模式。
  6. `test_no_held_out_tasks_or_videos_in_training`：人手视频和机器人视频两种来源都只有 36 个训练任务、251,068 帧。随机抽 3,000 个样本：人手视频都来自同一任务的 LIBERO-Ego 目录，机器人视频都来自同一任务的另一条示范。人手视频正好 1,800 条，没有留出任务的；训练任务里混进留出任务时，两种来源都报错。
  7. `test_seeds_change_demos_and_dropout_reproducibly`：种子相同时，两个 epoch 的样本顺序、指令 dropout、抽到的视频完全一样；种子不同时都不同。同一帧在不同 epoch 抽到的视频不同。dropout 比例在 0.4–0.6 之间。被去掉指令的样本，token 和评测时 `--no_prompt` 的输入完全一样。vid_b 的格式下去掉指令后是 `Task: , State: ...`。
- **CPU 试运行**（不算单元测试）：
  - 在 debug_vid checkpoint 上跑通了 `vid_probe`。
  - 在 S1 上用 `vid_eval run/check/table` 各跑 1 个 h1 和 h4 闭环 episode：220 步跑完，`check` 0 个问题，结果文件里记了 `argv[0]=cf_colorspace_eval`。这次模型在 CPU 上，只有 EGL 渲染用了 GPU 7，约 2 分钟。
  - 训练锁的 6 种情况都按预期处理。
  - 训练命令行的覆盖项都核对过。

### 改动和我做的决定

- **model.py**：
  - `ContextFlowConfig` 新增四个配置项：`demo_modalities`、`demo_cameras`、`demo_image_queries`、`demo_siglip_grad`。
  - 视频版只有一路画面，键名叫 `"video"`（`VIDEO_CAMERA`）。人手视频和机器 C 的机器人俯视视频都走这一路。
  - `demo_siglip_grad` 的类默认值是 False，这样 cf_a2 等旧配置的行为不变；四个 vid 配置都设成 True。
- **data.py**：
  - 新增 `human_demo_arrays`（读 `frames16`）和 `robot_video_demo_arrays`（取 `top_image.npy` 的 `round(linspace(0, n−1, 16))` 帧）。
  - `CFDataset` 新增 `demo_source`（robot / human / robot_video）、`prompt_dropout`、`seed`。
  - 人手视频：在同一任务的 50 条里均匀随机抽一条。机器人视频：在同一任务的其他示范里均匀随机抽一条。
  - **随机数**：每个样本用 `np.random.default_rng([seed, epoch, 帧下标])`。新加的 `EpochSampler` 把 epoch 编进下标（`epoch × N + i`），样本顺序也由 (seed, epoch) 决定。这样可复现，换种子会变，每个 epoch 也会变。原来用的是 torch 的 shuffle 加不设种子的 rng。
  - **指令 dropout**：把指令换成空串，和评测的 `--no_prompt` 完全一样。vid_a 的文字只剩 BOS 和换行，vid_b 是 `Task: , State: ...;\nAction: `。
  - **训练时没有屏蔽示范**：GOAL 没有要求。所以 h2、h6（屏蔽示范）是训练时没见过的输入，这和 CF 的 c2 一样，报告里会写明。
- **config.py**：
  - `vid_a`：CF-A' 的上下文专家（随机初始化，MLP 4096），连续状态 token。
  - `vid_b`：CF-B 的上下文专家（pi05_base，Gemma 2B），状态写进文字。
  - `vid_a_robot`、`vid_b_robot`：示范来源换成 robot_video，其余同上。
  - 四个都是：SigLIP 参与训练（`freeze_siglip=False`），示范这一路回传梯度，动作专家用 gemma_300m_lora（LoRA rank 32，基座冻结），指令 dropout 0.5，20k 步，batch 32，cosine 1000/2.5e-5→2.5e-6，AdamW（梯度裁剪 1.0），不用 EMA，每 2000 步存一次，保留第 10000 步和最后一步。
  - checkpoint 存到 `video_icl/outputs/checkpoints/<模型>/<exp>`，数据仍是 `contextflow_pi05/data/libero4`。
  - `debug_vid` 是 CPU 用的小模型。
- **train.py**：
  - `--seed` 决定模型初始化、数据顺序、示范选择、指令 dropout 和扩散噪声。
  - 第 7 节的退路做成命令行参数：`--demo_frames 8`、`--demo_siglip_grad 0`。推理时策略从 checkpoint 读示范帧数，梯度开关对推理没有影响，所以退一步也不用改代码。第一个退路（SigLIP remat）在 openpi 里本来就开着：Pi0 建 SigLIP 时用 `scan=True`、`remat_policy="nothing_saveable"`。
  - 训练锁写在 train.py 里：vid 配置启动时写 `state/locks/<配置>_<exp>.lock`（主机名、PID、时间），每 5 分钟更新。遇到别的主机 30 分钟内更新过的锁，或者本机进程还活着的锁，就拒绝启动。
  - 每次启动往 `<ckpt>/train_config.json` 追加一行实际配置。日志每行加上 `step_time`（距上一行的平均墙钟秒数/步）和 `peak_mem_gb`（本进程各卡显存峰值的最大值）。
- **policy.py / eval_libero.py**：
  - `--demo` 新增 `human`、`human_mismatch`、`robot_video`、`robot_video_mismatch`，以及 `--demo_index 1|2`。`none` 和 `--no_prompt` 不变。
  - 结果 json 的 `demo` 字段记录用了哪条视频或哪条机器人示范；另外记录 `argv` 和主机名，`argv[0]=cf_colorspace_eval` 说明渲染修正生效。
- **vid_eval.py**：
  - 每个（条件, 任务）单独起一个 `eicl.cf_colorspace_eval` 进程，4 个任务都用渲染修正。每张卡可以跑几个进程，已经有结果的跳过。
  - 条件 h1–h6、h7_d1、h7_d2、r1–r6 的定义写在文件开头。
  - 结果放在 `<out_root>/<条件>/<suite>/task_XX.json`。
  - `check` 逐个核对协议：次数、初始状态 0–49、seed 7、replan 5、示范和条件对应、config、checkpoint、渲染修正。`table` 输出成功次数和 Wilson 区间。
- **vid_probe.py**：第 8.6 节的离线探针。
  - 查询帧：每个留出任务取第 1–3 条机器人示范（第 0 条是评测用的固定示范），每条 8 帧。
  - 示范：正确视频、配对任务的视频、屏蔽、打乱帧序、同任务的另一条视频，有指令和无指令各一组。
  - 记录：前 5 步动作和真实动作的 MAE，以及和"正确视频"预测相比的变化。每个条件用同一个噪声。
- B 和 C 可以直接用 `vid_eval`、`vid_probe`，这样三台机器的方法一致。

### M3_SETTINGS

- 19:09 写了 `state/M3_SETTINGS`：第 6 节的默认设置，不用第 7 节的任何退路。内容是 16 帧，示范这一路回传梯度，SigLIP remat 本来就开着，4 卡，batch 32。
- 本机 GPU 还被占着，A 自己的 vid_a 冒烟测试还没做。先写默认设置，是为了不让 B、C 干等。
- vid_b 的上下文专家是 Gemma 2B，比 vid_a 重，SigLIP 的负担一样。如果默认设置跑不动，B 的冒烟测试会先发现。A 测完 vid_a 后会在这里确认；只有 vid_a 超过 5 s/步或显存不够时才改这个文件。

## 2026-11-29 19:17 A 的 M3–M6 交给无人值守的驱动脚本

- 冻结后 A 自己的脚本都放在 `video_icl/scripts_A/`，不改 `video_icl/code`：
  - `driver.sh`：主驱动；
  - `smoke.sh`：M3 冒烟测试；
  - `train.sh`：单个种子的训练；
  - `trainlog.py`：解析训练日志，判定冒烟测试是否通过；
  - 之后的 `report.py`：M7 报告。
- `driver.sh`（pid 2919720，日志 `logs/vid_a/driver.log`）按顺序做下面这些事，每一步做完留标记 `logs/vid_a/m<N>.done`，重启时跳过做完的步：
  0. 等另一个会话的两个进程（训练 1433904、评测脚本 1434787）退出，并且每张卡显存占用连续两次（隔 1 分钟）低于 4 GB。平台的 keep-alive 进程只占 2 GB，检测到别的 GPU 进程会自动让开。
  1. **M3**：`smoke.sh` 在 GPU 0–3 和 4–7 上同时各训一个 300 步（种子 42 和 43），两个训练并行，这样测到的速度和正式训练一样。然后用第 299 步各跑 1 个 S1 闭环 episode（h1、h4）。判定标准写在 `trainlog.py smoke` 里，结果在 `outputs/report/m3_smoke_vid_a.json`：
     - 有第 299 步的 checkpoint；
     - 最后两条日志的平均 loss 低于第 0 步的一半；
     - 中位数不超过 5 s/步；
     - 没有 OOM，没有 NaN；
     - 两个 episode 都跑完。
  2. **M4**：s42 用 GPU 0–3，s43 用 GPU 4–7。训练进程死在第 19999 步之前会自动 `--resume`，最多 3 次。第 10000 步存档后，在同一组训练卡的最后一张上（卡上至少空 20 GB 才开始）做 8.7 中途检查：TS1、TO1、S1、O1 上的 h4 和 h6，各 10 次，每张卡 2 个进程。
  3. **M5**：先做探针，再做训练任务门槛：h1、h4、h6，各 50 次。h1 合计低于 140/200（70%）就停。
  4. **M6**：8.2 的 8 组条件（h1–h6、h7_d1、h7_d2），两个种子各占 4 张卡，每张卡 4 个进程。然后核对协议参数，0 个问题才写 `state/A_DONE`。
- 任何一步不通过，驱动就停下，并在本文件追加一条"driver stopped"，由我接手排查。

## 2026-11-29 19:25 A 等 GPU，按选项 (1)；B、C、D 已开始

- 用户 19:07 写的 `GOAL_D.md`（机器 D 的任务书）第 1 节写明："A 的卡要晚一些才空出来……预计 11-30 约 02:00 UTC 训完，之后自动评测约半小时。A 的 vid_a 要到那以后才开训。"这就是我 18:05 问题里的选项 (1)：等另一个会话的任务结束，不停它们。驱动脚本就是这么做的。
- 19:15–19:21 B、C 读到 `M2_DONE` 和 `M3_SETTINGS`，开始冒烟测试，用的是默认设置。锁文件：`vid_b_smoke`、`vid_a_robot_smoke`、`vid_b_robot_smoke`。
  - B 的 vid_b 冒烟测试前 25 步约 4.3–4.6 s/步，第 0 步显存峰值 23 GB（`logs/vid_b/smoke/train.log`，只读）。vid_b 是最重的模型，在 5 s/步以内。
- 新出现的机器 D（t-20261129224425-xl5lq，任务书 `GOAL_D.md`）做补充实验 vid_a_ds、vid_b_ds，即示范帧用独立的 SigLIP。D 用自己的 `code_D` 和输出目录，用 A 的 `vid_eval`、`vid_probe`，自己写 REPORT_D.md，不改 A 的 REPORT.md。A 这边不用为 D 做什么，只是 D 的 M7 要等 `A_DONE`。
- M3 之后 A 自己的结果和比较基线：
  - 第 9 节的已有结果复制了一份到 `outputs/baselines/`（b0、b1_paper、b1、cf_a2，以及 embodied_icl 里 B0、B1 修正渲染后重测的 O1/O2），来源列在 `outputs/baselines/SOURCES.md`，这样报告里的数字都能在 `video_icl/outputs/` 下找到。复制时核对过每个文件都是 50 次、初始状态 0–49、seed 7。
  - 合计：B0 20/200，B1（学习率 2.5e-6）165/200，B1（2.5e-5）117/200，CF-A' 138/200，和第 9 节一致。
- M7 报告生成器 `scripts_A/report.py` 已写好，用合成的结果文件试过。它按结果文件里的 `args`（config、checkpoint、demo、demo_index、no_prompt）判断模型、种子和条件，不依赖目录结构。输出：
  - 结果表，带 Wilson 95% 区间；
  - 8.5 的全部配对精确 McNemar 检验，和 scipy 的 binomtest 结果逐位相同；
  - 门槛表、探针表、训练表和训练曲线；
  - 汇总数字 `outputs/report/numbers.json`。

## 2026-11-29 19:46 B、C 的冒烟测试：默认设置跑得动（只读它们的日志）

- B 和 C 的机器和 A 同型号（8×H20），都是 4 卡 FSDP、batch 32、默认设置（16 帧，示范这一路回传梯度）。下面的 s/步取第 50–250 步日志行的 `step_time`，显存是 `peak_mem_gb`：

| 模型 | 机器 | 同时跑几个训练 | s/步 | 每卡显存峰值 | loss：第 0 步 → 第 250 步 | 日志 |
| --- | --- | --- | --- | --- | --- | --- |
| vid_b | B | 1 | 4.34 | 23.0 GB | 0.853 → 0.113 | `logs/vid_b/smoke/train.log` |
| vid_a_robot | C | 2 | 3.37 | 14.3 GB | 0.609 → 0.133 | `logs/C/smoke/train_vid_a_robot.log` |
| vid_b_robot | C | 2 | 4.39 | 23.0 GB | 0.967 → 0.089 | `logs/C/smoke/train_vid_b_robot.log` |

- 三个都在 5 s/步以内，显存远小于 97 GB，所以 `state/M3_SETTINGS` 的默认设置不用改。vid_a 和 vid_a_robot 的计算量相同，A 的冒烟测试预计也在 3.4 s/步左右，20k 步约 19 小时。A 自己的冒烟测试照常做，结果写在这里。

## 2026-11-30 02:28:49 A-M0: GPUs are free now (auto: scripts_A/driver.sh, t-20261126001512-qkjhj-worker-0)
- the other session's pids 1433904 and 1434787 have exited; every GPU below 4 GB in 2 checks one minute apart (logs/vid_a/gpus_free_at_start.txt)

## 2026-11-30 02:49:15 A-M3 smoke test passed (auto: scripts_A/driver.sh, t-20261126001512-qkjhj-worker-0)
- smoke: loss 0.611 (step 0) -> 0.138 (mean of the last 2 log lines), median 3.29 s/step, peak 14.3 GB per GPU; smoke_s43: loss 0.908 (step 0) -> 0.131 (mean of the last 2 log lines), median 3.30 s/step, peak 14.3 GB per GPU; S1 episode: h1 220 steps, success 0, h4 220 steps, success 0; details outputs/report/m3_smoke_vid_a.json
- settings: GOAL.md 6 defaults (state/M3_SETTINGS unchanged)

## 2026-11-30 02:49:15 A-M4 trainings running (auto: scripts_A/driver.sh, t-20261126001512-qkjhj-worker-0)
- vid_a s42 on GPUs 0-3 (pid 3130942), s43 on GPUs 4-7 (pid 3130957); logs logs/vid_a/s42/train.log, logs/vid_a/s43/train.log; checkpoints outputs/checkpoints/vid_a/s42, s43

## 2026-11-30 03:00 A-M3 冒烟测试（通过），M3_SETTINGS 确认不变；A-M4 训练开始

- 02:22 另一个会话的评测脚本结束，02:28 驱动确认 8 张卡都空了（每张 3–4 MiB，`logs/vid_a/gpus_free_at_start.txt`），A-M0 的"GPU 空闲"到这时才满足。
- **冒烟测试**：vid_a 真实尺寸，前 2 个训练任务（libero_10 的 task04、task06，74 条示范、18,827 帧），300 步，batch 32，两个训练同时跑（GPU 0–3 种子 42，GPU 4–7 种子 43）。判定结果在 `outputs/report/m3_smoke_vid_a.json`，日志在 `logs/vid_a/smoke/`。
  - 种子 42：loss 0.611（第 0 步）→ 0.273（50）→ 0.176（100）→ 0.160（150）→ 0.142（200）→ 0.135（250）。
  - 种子 43：loss 0.908 → 0.280 → 0.176 → 0.152 → 0.138 → 0.124。两个都明显下降。
  - 速度：中位数 3.29 / 3.30 s/步（第 50–250 步）。
  - 显存：JAX 统计的峰值每卡 14.3 GB。nvidia-smi 显示每卡 35 GB，那是分配器预留的，不是实际用量。
  - 和 C 的 vid_a_robot 一致（3.37 s/步，14.3 GB），所以 `state/M3_SETTINGS` 的默认设置不变：16 帧，示范这一路回传梯度，SigLIP remat 本来就开着。
- **闭环**：用第 299 步各跑 1 个 S1 episode，h1 用 `human` 加指令，h4 用 `human` 不加指令。两个都跑满 220 步，都没成功；冒烟模型本来就不指望成功。示范是 `libero_spatial/task03/demo_00` 的 16 帧，`argv[0]=cf_colorspace_eval`。结果在 `outputs/eval/vid_a/smoke/{h1,h4}/libero_spatial/task_03.json`。
- **A-M4**：02:49 开始正式训练。
  - s42 用 GPU 0–3（pid 3130942），s43 用 GPU 4–7（pid 3130957）。
  - 数据：1,516 条示范、251,068 帧、36 个任务，示范来源 human，指令 dropout 0.5。
  - 锁文件 `state/locks/vid_a_s42.lock`、`vid_a_s43.lock` 每 5 分钟更新一次。
  - 第 100 步时 3.3 s/步，loss 0.31 / 0.30。预计第 10000 步约 12:00 UTC，第 19999 步约 21:15 UTC。

## 2026-11-30 09:05 本机 EGL 设备顺序和 CUDA 顺序不同（D 08:50 先发现），对 A 的结果没有影响

- 实测方法：设 `CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，建一个 LIBERO 环境渲染，看哪张物理卡的显存多了 537 MiB。结果：EGL 0→物理卡 6，3→5，4→2，7→1，和 D 机器上测到的一样。robosuite 按 `MUJOCO_EGL_DEVICE_ID` 去取 `eglQueryDevicesEXT()` 列表里的第几个；不设这个变量时，用的是 `CUDA_VISIBLE_DEVICES` 的数字，结果相同。
- **结果不受影响。** M0 渲染自检对 8 个 EGL 设备都渲染过，也就是 8 张物理卡全覆盖，图像逐像素相同。推理用的就是 `CUDA_VISIBLE_DEVICES` 指定的卡。
- **只影响卡的共用。** 第 10000 步的中途检查：s42 的推理在 GPU 3，渲染落在物理卡 5（s43 的训练卡）；s43 的推理在 GPU 7，渲染落在物理卡 1（s42 的训练卡）。每次 2 个渲染进程，约 10 分钟。按 D 的实测，训练会慢约 11%，合计损失约 1 分钟，可以接受，不改驱动。
- M5、M6 评测时训练已经结束：s42 的评测推理在 0–3 号卡、渲染在 6、7、4、5；s43 的反过来。每张卡上的负载是均衡的。

## 2026-11-30 12:24:16 A-M4 8.7 check of vid_a s42 at step 10000 (10 trials per cell, not a formal result) (auto: scripts_A/driver.sh, t-20261126001512-qkjhj-worker-0)
- | cond | TS1 | TO1 | S1 | O1 | total | | --- | --- | --- | --- | --- | --- | | h4 | 7/10 [40-89%] | 10/10 [72-100%] | 0/10 [0-28%] | 1/10 [2-40%] | 18/40 = 45.0% [30.7-60.2%] | | h6 | 0/10 [0-28%] | 0/10 [0-28%] | 0/10 [0-28%] | 0/10 [0-28%] | 0/40 = 0.0% [0.0-8.8%] | 
- files outputs/eval/vid_a/s42/mid_10000/

## 2026-11-30 12:24:16 A-M4 8.7 check of vid_a s43 at step 10000 (10 trials per cell, not a formal result) (auto: scripts_A/driver.sh, t-20261126001512-qkjhj-worker-0)
- | cond | TS1 | TO1 | S1 | O1 | total | | --- | --- | --- | --- | --- | --- | | h4 | 7/10 [40-89%] | 10/10 [72-100%] | 0/10 [0-28%] | 0/10 [0-28%] | 17/40 = 42.5% [28.5-57.8%] | | h6 | 0/10 [0-28%] | 0/10 [0-28%] | 3/10 [11-60%] | 0/10 [0-28%] | 3/40 = 7.5% [2.6-19.9%] | 
- files outputs/eval/vid_a/s43/mid_10000/

## 2026-11-30 12:30 A-M4 中途检查（8.7，第 10000 步，每格 10 次，不算正式结果）

- 第 10000 步 12:01 存好，12:04 驱动开始检查：s42 在 GPU 3、s43 在 GPU 7，各 2 个进程，12:24 跑完。结果在 `outputs/eval/vid_a/s{42,43}/mid_10000/`，表在同目录的 `table.md`。

| 种子 | 条件 | TS1 | TO1 | S1 | O1 | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | h4（本任务人手视频，不给指令） | 7/10 | 10/10 | 0/10 | 1/10 | 18/40 |
| 42 | h6（什么都不给） | 0/10 | 0/10 | 0/10 | 0/10 | 0/40 |
| 43 | h4 | 7/10 | 10/10 | 0/10 | 0/10 | 17/40 |
| 43 | h6 | 0/10 | 0/10 | 3/10 | 0/10 | 3/40 |

- 读法：
  - 在训练任务上，不给指令时视频已经起作用：两个种子 h4 都是 17/20，h6 都是 0/20。
  - 在留出任务 S1、O1 上，h4 只有 0–1/10，人手视频基本没有带到没见过的任务上。
  - 只是 10 次的快速检查，按 8.7 不据此改训练。
  - 同一时间点的参照：C 的 vid_a_robot（机器人俯视视频）r4 在 S1 6/10、O1 4/10；D 的 vid_a_ds（独立 SigLIP）h4 在 S1 3/10、O1 0/10。
- 代价：检查期间两个训练都从 3.29 s/步降到 4.4–5.7 s/步（第 10200–10300 步的日志行），s43 在第 10400 步已经恢复到 3.28 s/步，约损失 5 分钟。预计 21:30 UTC 左右训完。

## 2026-11-30 17:01 驱动换成 driver2.sh：评测前先做多进程渲染检查，失败的格子自动重跑

- 起因：C 在 16:50 报告，它那台机器的 GPU 2 在多个评测进程同时启动时，渲染出空白画面（eval_libero 的空白首帧检查让这些进程直接失败），单进程自检时又是正常的。A 的 M0 自检每张卡只起了 1 个进程，查不出这种情况。
- `scripts_A/driver2.sh`（pid 3403687，日志仍写 `logs/vid_a/driver.log`）的阶段和标记文件都和 `driver.sh` 一样，有三处改动：
  1. 重新进入 M4 时，不再重复写"trainings running"。
  2. M5 之前，每张卡同时起 4 个渲染进程，各渲染一帧 M0 自检用的画面。只有 4 帧的像素和都等于 M0 的值（17989059 / 18617173）的卡才拿来评测，检查脚本是 `scripts_A/egl_ok.py`。通过的卡对半分给 s42 和 s43，每张卡 3 个评测进程。
  3. 每次 `vid_eval run` 最多跑 3 遍。`vid_eval` 会跳过已经有结果文件的格子，所以只重跑失败的。
- 旧驱动 `driver.sh`（pid 2919720）17:01 停掉。两个训练进程（3130942、3130957）是用 setsid 单独起的，没有受影响。M3 和第 10000 步中途检查的标记都还在，新驱动不会重做。

## 2026-11-30 18:34 驱动换成 driver3.sh：重跑前清掉失败进程留下的 claim 文件

- 起因：C 在 18:13 报告，失败的评测进程会留下 `task_XX.claim`。`eval_libero` 默认 6 小时内都认这个 claim，于是下一遍重跑会直接跳过这个格子。
- `scripts_A/driver3.sh` 只比 driver2 多一处：每一遍 `vid_eval run` 之前，删掉 A 自己结果目录（`outputs/eval/vid_a/s<种子>/<train|held>`）里没有对应 `task_XX.json` 的 `.claim`。这些目录只有 A 写，而且上一遍的进程这时都已经退出，所以这样删是安全的。driver2 停掉，driver3 接着跑 M4 的等待循环，两个训练进程没有受影响。

## 2026-11-30 21:19:50 A-M4 trainings finished (auto: scripts_A/driver3.sh, t-20261126001512-qkjhj-worker-0)
- s42: loss 0.618 (step 0) -> 0.063 (step 19950), median 3.29 s/step, peak 14.3 GB; s43: loss 0.927 (step 0) -> 0.062 (step 19950), median 3.28 s/step, peak 14.3 GB; 

## 2026-11-30 21:19:59 EGL check before the evaluations (auto: scripts_A/driver3.sh, t-20261126001512-qkjhj-worker-0)
- 4 render processes started at once on every GPU (CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k, libero_spatial task 0, init state 0); GPUs whose 4 frames all equal the M0 frame (pixel sums 17989059 / 18617173): 0 1 2 3 4 5 6 7; files logs/vid_a/egl_multi_*.txt

## 2026-11-30 21:21:46 A-M5 probe done (auto: scripts_A/driver3.sh, t-20261126001512-qkjhj-worker-0)
- outputs/eval/vid_a/s42/probe.json, outputs/eval/vid_a/s43/probe.json (logs/vid_a/s*/probe.log)

## 2026-11-30 21:37:27 A-M5 training-task gate passed (auto: scripts_A/driver3.sh, t-20261126001512-qkjhj-worker-0)
-  s42 h1 189/200; s43 h1 197/200; tables outputs/eval/vid_a/s42/train/table.md, s43/train/table.md; protocol checks outputs/report/check_vid_a_s*_train.json

## 2026-11-30 21:55 A-M4 训完、A-M5 门槛和探针（通过）

- **训练**：两个种子都训完 20k 步，02:49 → 21:15，约 18.4 小时，中间没有中断。
  - s42：loss 0.618 → 0.063（第 19950 步）。s43：loss 0.927 → 0.062。
  - 中位数 3.29 / 3.28 s/步，JAX 峰值每卡 14.3 GB。
  - 保留了第 10000 步和第 19999 步，日志 `logs/vid_a/s{42,43}/train.log`。
- **评测前的渲染检查**：每张卡同时起 4 个渲染进程，8 张卡渲染出的 32 帧全都等于 M0 那一帧，所以 8 张卡都用来评测（`logs/vid_a/egl_multi_*.txt`）。
- **训练任务门槛（8.4）**：第 19999 步，每格 50 次。`vid_eval check` 两个种子各 12 个文件，0 个问题（`outputs/report/check_vid_a_s{42,43}_train.json`）。

| 种子 | 条件 | TS1 | TS2 | TO1 | TO2 | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | h1（视频 + 指令） | 49 | 41 | 49 | 50 | **189/200 = 94.5%**，通过 |
| 42 | h4（只给视频） | 50 | 44 | 50 | 49 | 193/200 = 96.5% |
| 42 | h6（什么都不给） | 0 | 0 | 0 | 0 | 0/200 |
| 43 | h1 | 50 | 47 | 50 | 50 | **197/200 = 98.5%**，通过 |
| 43 | h4 | 49 | 40 | 50 | 48 | 187/200 = 93.5% |
| 43 | h6 | 14 | 0 | 35 | 48 | 97/200 = 48.5% |

  - 读法：在训练任务上，不给指令时模型完全能从人手视频认出要做哪个任务（h4 93–97%）。
  - s43 的 h6 有 97/200，s42 是 0：什么都不给时，s43 在 Object 场景里有一个默认动作，基本都去抓番茄酱（TO2 48/50）。这是种子之间的差别，h6 在训练里从来没出现过。
- **离线探针（8.6）**：`outputs/eval/vid_a/s{42,43}/probe.json`，4 个留出任务 × 3 条机器人示范 × 8 帧，同一个噪声。下表是不给指令时 4 个任务的平均（括号里是 s43）：
  - 正确视频：MAE 0.1283（0.1144）。
  - 换成配对任务的视频：动作变化 0.0183（0.0285），MAE 0.1272（0.1123），**没有变大**。分任务看，S1、S2 的变化是 0.03–0.07，O1、O2 只有 0.0006–0.0025。也就是说，在 Object 留出任务上，模型几乎分不出两个任务的视频。
  - 屏蔽示范：变化 0.1994（0.0883），MAE 0.2199（0.1295），明显变差。屏蔽示范在训练里没出现过，模型依赖示范 token 的存在。
  - 打乱帧序：变化 0.0006（0.0005），模型不看帧的顺序。
  - 换同任务的另一条视频：变化 0.0052（0.0187）。
  - 有指令时结果差不多：配对视频的变化 0.0171（0.0251），MAE 不变。
  - 结论：按 8.6 的读法，配对任务的视频没有让无指令时的误差变大，所以在留出任务上，vid_a 没有从人手视频里读出"做哪个任务"。和门槛结果放在一起看：它在训练任务上能用视频认任务，但没有推广到没见过的任务。
- M6 的 8 组条件 21:37 开始，两个种子各用 4 张卡。

## 2026-11-30 22:21:59 A-M6 evaluations done, state/A_DONE written (auto: scripts_A/driver3.sh, t-20261126001512-qkjhj-worker-0)
- s42: | cond | S1 | S2 | O1 | O2 | total | | --- | --- | --- | --- | --- | --- | | h1 | 0/50 [0-7%] | 1/50 [0-10%] | 0/50 [0-7%] | 0/50 [0-7%] | 1/200 = 0.5% [0.1-2.8%] | | h2 | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/200 = 0.0% [0.0-1.9%] | | h3 | 6/50 [6-24%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 6/200 = 3.0% [1.4-6.4%] | | h4 | 0/50 [0-7%] | 2/50 [1-13%] | 0/50 [0-7%] | 0/50 [0-7%] | 2/200 = 1.0% [0.3-3.6%] | | h5 | 9/50 [10-31%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 9/200 = 4.5% [2.4-8.3%] | | h6 | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/200 = 0.0% [0.0-1.9%] | | h7_d1 | 0/50 [0-7%] | 1/50 [0-10%] | 0/50 [0-7%] | 0/50 [0-7%] | 1/200 = 0.5% [0.1-2.8%] | | h7_d2 | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/200 = 0.0% [0.0-1.9%] | 
- s43: | cond | S1 | S2 | O1 | O2 | total | | --- | --- | --- | --- | --- | --- | | h1 | 3/50 [2-16%] | 0/50 [0-7%] | 0/50 [0-7%] | 6/50 [6-24%] | 9/200 = 4.5% [2.4-8.3%] | | h2 | 7/50 [7-26%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 7/200 = 3.5% [1.7-7.0%] | | h3 | 10/50 [11-33%] | 0/50 [0-7%] | 0/50 [0-7%] | 4/50 [3-19%] | 14/200 = 7.0% [4.2-11.4%] | | h4 | 4/50 [3-19%] | 0/50 [0-7%] | 0/50 [0-7%] | 1/50 [0-10%] | 5/200 = 2.5% [1.1-5.7%] | | h5 | 7/50 [7-26%] | 0/50 [0-7%] | 0/50 [0-7%] | 2/50 [1-13%] | 9/200 = 4.5% [2.4-8.3%] | | h6 | 5/50 [4-21%] | 0/50 [0-7%] | 0/50 [0-7%] | 0/50 [0-7%] | 5/200 = 2.5% [1.1-5.7%] | | h7_d1 | 31/50 [48-74%] | 0/50 [0-7%] | 0/50 [0-7%] | 3/50 [2-16%] | 34/200 = 17.0% [12.4-22.8%] | | h7_d2 | 39/50 [65-87%] | 0/50 [0-7%] | 0/50 [0-7%] | 3/50 [2-16%] | 42/200 = 21.0% [15.9-27.2%] | 
- protocol checks outputs/report/check_vid_a_s{42,43}_held.json: 0 problems

## 2026-11-30 22:45 A-M6 评测完成、A-M7 汇总报告完成

- **A-M6**：21:37–22:21 跑完 8.2 的 8 组条件（h1–h6、h7_d1、h7_d2），两个种子各 32 个结果文件，都没有失败或重跑。
  - `vid_eval check` 逐个核对：50 次、初始状态 0–49、seed 7、replan 5、示范和条件对应（h4 是本任务的 demo_00，h5 是配对任务的 demo_00，h7 是 demo_01/02）、config、第 19999 步的 checkpoint、渲染修正。两个种子都是 0 个问题，见 `outputs/report/check_vid_a_s{42,43}_held.json`。
  - 我另写了一段脚本，不经过 report.py，直接读结果文件，重算了几项关键检验，结果完全一样。
  - 22:21:59 驱动写了 `state/A_DONE`。
  - 留出任务合计（每格 200 次，s42 / s43）：h1 1 / 9，h2 0 / 7，h3 6 / 14，**h4 2 / 5**，h5 9 / 9，h6 0 / 5，h7_d1 1 / 34，h7_d2 0 / 42。
- **B_DONE（21:48）和 C_DONE（21:29）都已出现**。读了 `summary_B.md`、`summary_C.md`：两台机器都用默认设置，没有写 `M3_SETTINGS_B/C`，协议核对都是 0 个问题。
- **A-M7**：`outputs/report/REPORT.md` 由 `scripts_A/report.py` 生成，读 296 个结果文件，0 个问题。各节内容：
  1. 结论，逐条回答第 0 节的 5 个问题；
  2. 结果总表：4 个模型 × 各自的条件，每个任务一列，两个种子分开，再加平均和合并，下面紧接着第 9 节的已有结果；
  3. 8.5 的全部配对检验；
  4. 训练任务门槛；
  5. 离线探针；
  6. 训练曲线、每步时间、显存和第 7 节的实际设置；
  7. 中途检查；
  8. 和论文、和 CF-A' 的不一致之处。
- **可追溯性**：表里的数都由脚本从 `video_icl/outputs/` 下的文件算出，结论里的数都出自这些表，我逐条核对过。具体来源：
  - 结果文件 `outputs/eval/**`；
  - 已有结果的快照 `outputs/baselines/`，论文的数字抄在 `outputs/baselines/paper_contextflow.json`；
  - 训练日志逐行解析后存在 `outputs/report/train_logs.json`，曲线图 `train_curves.png`；
  - 实际设置 `outputs/checkpoints/*/s*/train_config.json`；
  - 汇总数字 `outputs/report/numbers.json`；
  - 本机的 EGL 设备映射 `outputs/report/egl_map_A.json`（8 个都测了，和 D 的一致）；
  - 时间线 `outputs/report/timeline_A.json`。
- **结论要点**：
  1. 只看人手视频、不给指令时，两个模型在留出任务上都没有显著高于对照。vid_a 合并 h4 7/400，对 h5 p = 0.027（给错视频反而更好），对 h6 p = 0.77；vid_b 合并 h4 64/400，对 h5 p = 1，对 h6 p = 0.019（什么都不给反而更好）。在训练任务上，只给视频能达到 93.5–99.0%。
  2. 给指令时，人手视频没有带来额外提升：h1 对 h2，vid_a p = 0.61，vid_b p = 0.89。
  3. vid_a 的 h1 是 2.5%，vid_b 是 17.0%。B0 是 10.0%，B1 是 82.5%，CF-A' 是 69.0%。
  4. 随机初始化的上下文专家更会读视频：探针里换成配对任务的视频，动作变化是 vid_b 的 12–29 倍；机器人视频诊断模型 r4 对 r5 是 83/200 对 2/200。pi05_base 初始化的 vid_b_robot 是 5/200 对 4/200。
  5. 随机初始化时，问题出在人手视频和头戴视角的差距：同一初始化下 r4 83/200，h4 2/200，p = 1.9e-22。pi05_base 初始化时，只靠视频本身在这个设置下就学不会。
- **代码**：共享代码 `video_icl/code` 一直停在 tag `video_icl_m2`（05f398a），没有未提交的改动。冻结后 A 自己的脚本放在 `video_icl/scripts_A/`，执行的就是这一份；按冻结规则另建了 worktree `video_icl/code_A`（分支 `video_icl_A`，commit a7b633e），存了一份完全相同的副本，`diff -r` 无差别。
