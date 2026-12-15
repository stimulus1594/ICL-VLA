# 任务书：只用人手视频做示范的 ContextFlow-π0.5（LIBERO-Ego，三台机器）

给三台 8×H20 机器上的 goal 会话使用，写于 2026-11-29。三台机器分别叫 A、B、C，分工见第 3 节。每台机器只做自己那一部分，通过共享盘上的标记文件协调。

下文所有路径都在共享 vePFS 上，`/high_perf_store3/users/fuhu/zero-wam` 记作 `$ZW`，`$ZW/video_icl` 记作 `$VID`。

## 0. 目标

在 ContextFlow-π0.5 上，示范**只包含一段人手视频的画面**（LIBERO-Ego 的头戴视角视频），不给任何状态、动作或手部追踪数据。在 LIBERO 的 4 个留出任务上回答下面 5 个问题：

1. **只看视频、不给指令**，机器人能不能完成训练时没见过的任务？成功率是否显著高于"给错任务的视频"和"什么都不给"？这是主问题。
2. 给指令时，人手视频还能不能带来额外提升？
3. 和已有结果差多少：只给指令的 B0 是 10.0%，用这条示范微调 100 步的 B1 是 82.5%，用机器人示范状态和动作的 CF-A' 是 69.0%。
4. 上下文专家随机初始化（论文做法）和用 pi05_base 的预训练权重，哪一个更能读懂视频？
5. 如果人手视频效果不好，原因是只靠视频本身就学不会，还是人手和头戴视角跟机器人差得太多？机器 C 用机器人视频做示范的诊断模型回答这个问题。

**完成标准**：
- 第 11 节的里程碑全部通过验收。
- `$VID/outputs/report/REPORT.md` 里有第 10 节要求的全部结果。
- 报告里的每个数字都能追溯到 `$VID/outputs/` 下的文件。

## 1. 背景：为什么这样设计

- **现有模型不读示范图像。** CF-A'（`contextflow_pi05` 的配置 `cf_a2`）在 4 个留出任务上是 138/200（每个任务 50 次：S1 35、S2 30、O1 25、O2 48）。离线探针显示：
  - 换掉示范图像，预测动作的变化不超过 0.0006；
  - 换掉示范的状态和动作序列，S1 上变化 0.114。

  也就是说，它完全靠示范里的状态和动作序列。详见 `$ZW/contextflow_pi05/outputs/report/CFA2.md` 和 `$ZW/embodied_icl/outputs/cf_check/REPORT.md`。
- **论文的消融也是这个方向。** 去掉示范里的状态和动作，未见任务的成功率掉 44.5 个点。
- **本任务的假设。** 图像没被读，是因为状态和动作序列提供了捷径。示范里只给视频，再在一半训练样本里去掉指令，模型就必须从视频里读出要做哪个任务。
- **为什么这 4 个任务可能只靠视频就够。** S1、S2 要分清拿哪只黑碗，O1、O2 要分清把哪个物体放进篮子。抓和放这类动作在训练任务里都有，缺的只是"做哪个"，而这一点在视频里看得见。
- **已有经验。** icl 项目的 v3 在训练时去掉一半指令后，学会了用示范认出要做哪个任务，但没学会照着示范做新动作。所以本任务的现实目标是"从视频认出要做哪个"。
- **LIBERO-Ego 自己的论文**（匿名审稿中，项目页 https://libero-ego.github.io）研究的是用人手示范代替遥操作数据来训练策略：40 个任务都训练，也在这 40 个任务上测试，不涉及 ICL。

## 2. 规则

**输入和数据**
- **示范里只能有人手视频的像素。**
  - LIBERO-Ego 的手部关节、头部位姿、标定文件都不能作为模型输入，也不能用来挑帧，只可以用来画分析图。
  - 示范里不能出现机器人的状态、动作或画面。唯一的例外是机器 C 的诊断模型，它只用来定位问题，不作为主结果。
- **留出任务的数据不能进训练。**
  - 包括 LIBERO-Ego 里 4 个留出任务的 200 条人手视频，以及 `libero4` 里留出任务的机器人数据。
  - 评测时只用留出任务的人手视频做示范；机器 C 的诊断模型例外，用的是机器人示范视频。
  - 离线探针可以用留出任务的机器人数据帧做查询，但不能用来训练。
- **当前观测和以前一样**：机器人的俯视图和腕部图、机器人自己的状态、指令（部分条件下去掉）。

**不要动的东西**
- `$ZW/contextflow_pi05/code` 的工作区。代码放在第 4 节的 git worktree 里，不要在原工作区切换分支。
- `$ZW/contextflow_pi05/outputs`、`$ZW/icl`、`$ZW/embodied_icl` 下已有的文件。
- 不要启动 `contextflow.pipeline` 的主驱动。它有跨机器锁，属于另一个会话。

**三台机器之间**
- 分工以第 3 节为准。不要训练、评测或改写别的机器负责的模型和文件。
- 每台机器的执行记录只写自己的文件：`$VID/PROGRESS_A.md`、`PROGRESS_B.md`、`PROGRESS_C.md`，按里程碑写，带 UTC 时间和主机名（`hostname`）。
- **代码冻结规则。**
  - 共享代码 `$VID/code` 只由机器 A 在 M2 修改。M2 完成后打 tag `video_icl_m2`，之后冻结。
  - 冻结后任何机器（包括 A）要改代码，都从这个 tag 另建自己的 worktree 和分支（例如 `$VID/code_B`、分支 `video_icl_B`），把改动写进自己的 PROGRESS。不要再改 `$VID/code`。
- **训练锁。**
  - 每个训练启动前写锁文件 `$VID/state/locks/<模型名>_s<种子>.lock`，内容是主机名、PID 和时间；训练期间每 5 分钟更新一次时间。
  - 如果看到别的主机在 30 分钟内更新过的锁，不要启动同一个训练。
- **等待其他机器时**，用 sleep 轮询，每 10 分钟查一次标记文件。

**运行**
- 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。只用 `nohup` 时，工具调用一旦被中止，任务会被一起杀掉，以前出过这个事故。
- **三台都是新机器，8 张卡都可以用来训练和评测。** M0 里只花一两分钟做一次渲染自检（见 A-M0）。如果真有某张卡渲染不正常，评测避开它，训练照常用。
- **训练和大规模评测不要共用同一张卡。** 以前共用时，训练从 2.7 s/步降到 5–8 s/步。

## 3. 三台机器的分工

| 机器 | 角色 | 训练（每个 4 张卡，两个并行） | 评测 | 其他 |
| --- | --- | --- | --- | --- |
| A | 负责人 | `vid_a`，种子 42 和 43 | `vid_a` 的两个种子 | M1 数据、M2 代码和单元测试；最后汇总报告 |
| B | 主实验 | `vid_b`，种子 42 和 43 | `vid_b` 的两个种子 | 无 |
| C | 诊断 | `vid_a_robot`、`vid_b_robot`，种子 42 | 两个诊断模型 | 无 |

**时间线**
1. 三台机器同时启动，各自做 M0。
2. A 做 M1 和 M2，完成后写 `$VID/state/M1_DONE` 和 `$VID/state/M2_DONE`，内容是时间、主机名和 commit。B 和 C 要等 `M2_DONE` 出现才往下做。
3. 之后三台各自做 M3 → M4 → M5 → M6。B 和 C 写好自己的 summary（第 10 节）后，分别写 `$VID/state/B_DONE`、`$VID/state/C_DONE`，里面列出结果目录。
4. A 做完自己的 M6 后，写 `state/A_DONE`；等 `B_DONE` 和 `C_DONE` 都出现后，做 M7 汇总报告。

**预计耗时**
- A 的 M2 约 4–8 小时。
- 每台机器的训练 12–25 小时，两个训练并行跑。
- 每台机器的评测约 2–3 小时。
- 全部完成约 1.5–2 天。

## 4. 环境和目录

- **机器**：三台 8×H20，每张卡 97 GB，挂同一个 vePFS。
- **conda 环境**：`$ZW/conda_envs/openpi`。jax 0.5.3、flax 0.10.2；训练用 JAX，torch 只用来读数据。
- **代码**：A 在 M0 时，从 `contextflow` 分支的 `ad998e2` 建 worktree：
  ```bash
  git -C $ZW/contextflow_pi05/code worktree add $VID/code -b video_icl ad998e2
  ```
- **环境脚本**：A 在 M0 时新建 `$VID/env.sh`。内容照 `$ZW/contextflow_pi05/env.sh`，改三处：
  - `PYTHONPATH` 的第一项换成 `$VID/code`；
  - 末尾加上 `$ZW/embodied_icl`，用于调用渲染修正 `eicl.cf_colorspace_eval`；
  - 加一行 `export VID_ROOT=$ZW/video_icl`。

  B 和 C 在 M0 时先用 `$ZW/contextflow_pi05/env.sh`，M2 之后改用 `$VID/env.sh`。
- **目录**：
  - `$VID/GOAL.md`：本文件。
  - `$VID/PROGRESS_{A,B,C}.md`：各机器的执行记录。
  - `$VID/state/`：标记文件和训练锁。
  - `$VID/data/ego_frames/`：预抽的人手视频帧。
  - `$VID/outputs/{checkpoints,eval,report}/` 和 `$VID/logs/`。模型和日志都按模型名、种子分目录，例如 `checkpoints/vid_a/s42`。
- **只读输入**：
  - 机器人数据：`$ZW/contextflow_pi05/data/libero4`，以及 `$ZW/contextflow_pi05/data/` 下的 `splits.json`、`norm_stats.json` 和 `libero4/suite_map.json`。每条机器人示范已经存成 224×224 的 `top_image.npy` 和 `wrist_image.npy`，以及 `state.npy`、`actions.npy`。
  - 人手视频：`$ZW/embodied_icl/data/LIBERO-Ego`，共 2,000 条，每条一个 mp4 和一个 hdf5。
  - 初始权重：`/high_perf_store3/users/fuhu/shared/models/pi05_base/params`。
  - 渲染修正：`$ZW/embodied_icl/eicl/cf_colorspace_eval.py`，用法见文件开头的说明。
  - 对比用的已有结果：`$ZW/contextflow_pi05/outputs/eval/{b0,b1,b1_paper,cf_a2_19999}`。

## 5. 数据（M1，机器 A 做）

### 5.1 任务对应

LIBERO-Ego 的 `(suite, task_id)` 和 `libero4/suite_map.json` 的 `(suite, suite_task_id)` 一一对应，40 个任务的指令完全一致，已核对过。其中 36 个是训练任务，4 个是留出任务：

| 名称 | 套件和任务号 | 指令 |
| --- | --- | --- |
| S1 | libero_spatial 3 | pick up the black bowl on the cookie box and place it on the plate |
| S2 | libero_spatial 8 | pick up the black bowl next to the plate and place it on the plate |
| O1 | libero_object 7 | pick up the milk and place it in the basket |
| O2 | libero_object 5 | pick up the tomato sauce and place it in the basket |

训练任务门槛用 4 个训练任务，见 `splits.json` 的 `train_eval_tasks`：TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4。

### 5.2 预抽人手视频帧

- 每条人手视频是 640×480、62.5 Hz。留出任务的时长中位数是 4.3–5.1 秒，解码一条约 0.6 秒。
- 每条视频存两组帧，下标都按 `round(linspace(0, n−1, N))` 均匀取，首尾两帧都包含：
  - N = 16：主实验用；
  - N = 32：留给消融。
- 缩放用 `openpi_client.image_tools.resize_with_pad`，缩到 224×224，保持宽高比、补黑边。
- 存成 uint8 的 npz，同时存帧下标和原始帧数，路径是 `$VID/data/ego_frames/<suite>/task<NN>/demo_<KK>.npz`。总共约 15 GB，多进程几分钟就能跑完。

### 5.3 机器人视频帧（机器 C 的诊断模型用）

不用预抽。直接从 `libero4` 每条示范的 `top_image.npy` 里，按同样的下标规则均匀取 16 帧。只用俯视相机，这样和人手视频一样只有一路画面。

### 5.4 数据验收

- 2,000 条人手视频全部抽出，帧数和下标都正确。
- 每个套件抽 2 条，把首、中、尾三帧拼成一张图，存到 `$VID/outputs/report/ego_frames_check.png`，确认画面里有人手、没有黑屏。
- 在 PROGRESS_A.md 里写明三件事：任务对应表；训练用的人手视频是 36 × 50 = 1,800 条；4 个留出任务的 200 条已排除。

### 5.5 训练样本

- 和现在的 CF 一样：`libero4` 里 36 个训练任务的机器人数据，每一帧是一个样本，包括当前观测和之后 50 步的动作。
- **示范**：
  - 人手视频版：从同一任务的 50 条人手视频里均匀随机抽一条，取它的 16 帧。
  - 机器人视频版（机器 C）：从同一任务的其他机器人示范里均匀随机抽一条，取俯视 16 帧。
- 随机选择要可复现，并且随种子变化。现在的 `CFDataset` 用的是不设种子的 `np.random.default_rng()`，要改掉。
- **指令 dropout**：每个样本以 0.5 的概率去掉任务指令。
  - 状态写在文字里的变体（`vid_b`、`vid_b_robot`），去掉后变成 `Task: , State: ...`。
  - 状态不写进文字的变体（`vid_a`、`vid_a_robot`），去掉后文字为空。

### 5.6 评测用的固定示范

- 人手视频：每个任务固定用 LIBERO-Ego 的 `demo_00`。"换一条示范"的条件用 `demo_01` 和 `demo_02`。
- 机器人视频（机器 C）：用 CF 一直在用的固定示范，即 LeRobot 编号最小的那条（`policy.py` 里的 `demo_episode`），取俯视 16 帧。

## 6. 模型

### 6.1 四个模型共同的改动

在 ContextFlow-π0.5（`contextflow/model.py`）的基础上：

- **示范只保留图像。** 不建状态压缩器和动作压缩器，示范 token 里只有图像。
- **示范图像这一路：**
  - 16 帧图像先经过 SigLIP。示范这一路默认也回传梯度，也就是去掉 `embed_demo` 里的 `stop_gradient`，做成可配置项 `demo_siglip_grad`。
  - 再经过图像压缩器：4 层，64 个 query，宽 1024，16 头，16 个可学习的时间位置编码，只有一路画面。
  - 输出 64 个示范 token，每个 2048 维。
  - 和现在比：CF 是两路相机各取 8 帧、各压成 32 个 token；这里只有一路，就取 16 帧、压成 64 个 token。SigLIP 要处理的示范图像数、示范图像 token 数都和原来一样。
- **其余和 CF 相同：**
  - 注意力：示范块内部双向、看不到当前块；当前块看得到示范块；动作 token 看得到全部。
  - 动作生成：flow matching，H = 50，10 步 Euler，loss 只算前 7 维。
  - 数据增强：当前图像和 CF 一样，示范帧不做增强。

### 6.2 四个模型

| 模型 | 机器 | 上下文专家 | 当前状态 | 示范 | 种子 |
| --- | --- | --- | --- | --- | --- |
| `vid_a` | A | 随机初始化，MLP 4096（同 CF-A'） | 连续 token，送进动作专家（同 CF-A'） | 人手视频 16 帧 | 42、43 |
| `vid_b` | B | 用 pi05_base 的权重，Gemma 2B 原尺寸（同 CF-B） | 离散成文字，写进前缀（同 CF-B、B0） | 人手视频 16 帧 | 42、43 |
| `vid_a_robot` | C | 同 `vid_a` | 同 `vid_a` | 机器人俯视视频 16 帧 | 42 |
| `vid_b_robot` | C | 同 `vid_b` | 同 `vid_b` | 机器人俯视视频 16 帧 | 42 |

四个模型的共同设置：
- SigLIP 参与训练；
- 动作专家用 pi05_base 的权重，冻结后加 LoRA（rank 32）；
- 指令 dropout 0.5。

`vid_b` 是一个新组合：上下文专家是预训练过的 VLM，读图像的能力可能更强。之前的 CF-B 在有指令时不读示范，但它训练时从来没有去掉过指令。

### 6.3 训练配方

- 20k 步，全局 batch 32，FSDP 切到 4 张卡（`--fsdp_devices 4`）。
- 学习率：cosine，前 1000 步 warmup，峰值 2.5e-5，到第 20k 步降到 2.5e-6。
- 优化器：AdamW，用 openpi 默认参数，梯度裁剪 1.0。不用 EMA。
- 种子：新加 `--seed` 参数，`exp_name` 用 `s42` 或 `s43`。
- 存档：每 2000 步存一次，最终保留第 10k 步和最后一步。
- 启动前设 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`。
- 命令示例：
  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3 python -m contextflow.train --config vid_a --exp_name s42 --seed 42 --fsdp_devices 4 --resume
  ```

### 6.4 代码改动（M2，机器 A 做，都在 `video_icl` 分支上，提交说明里写明测试结果）

- **`config.py`**
  - 新增 `vid_a`、`vid_b`、`vid_a_robot`、`vid_b_robot`，以及一个在 CPU 上跑的小模型配置 `debug_vid`。
  - `checkpoint_base_dir` 指向 `$VID_ROOT/outputs/checkpoints`；`data_dir` 仍然是 `contextflow_pi05/data/libero4`。
- **`model.py`**
  - `ContextFlowConfig` 增加四个配置项：`demo_modalities`（默认三种都有，视频版只有图像）、`demo_cameras`（视频版只有一路）、`demo_image_queries`、`demo_siglip_grad`。
  - `embed_demo` 按配置组装示范 token。
- **`data.py`**
  - 新增两种示范来源：人手视频，读第 5.2 节的预抽帧；机器人视频，读 `top_image.npy`。
  - `CFDataset` 增加 `demo_source`、`prompt_dropout`，以及可复现、随种子变化的随机数。
- **`train.py`**：增加 `--seed`。
- **`policy.py` 和 `libero_icl/eval_libero.py`**
  - `--demo` 新增四种取值：
    - `human`：本任务的 `demo_00`；
    - `human_mismatch`：配对留出任务的 `demo_00`，配对关系见 `splits.json` 的 `mismatch`（S1↔S2，O1↔O2）；
    - `robot_video`：本任务固定机器人示范的俯视 16 帧；
    - `robot_video_mismatch`：配对留出任务的同类视频。
  - 新增 `--demo_index 1|2`，配合 `human`，选 `demo_01` 或 `demo_02`。
  - `none` 和 `--no_prompt` 保持原样。
- **新增 CPU 单元测试**
  - 示范 token 数等于 64。
  - 注意力掩码：示范块看不到当前块，当前块看得到示范块，动作 token 看得到全部，padding 被屏蔽。
  - 示范被屏蔽时，换掉示范内容，输出完全不变。
  - `demo_siglip_grad` 打开时，SigLIP 的参数能从示范这一路拿到梯度；关闭时拿不到。
  - 训练 3 步、保存、重新加载都正常。
  - 两种示范来源都不会产生留出任务的训练样本，人手视频来源也不会抽到留出任务的视频。
  - 种子不同时，抽到的示范序列不同；种子相同时完全一样。
- **原有的 12 个测试**（`pytest contextflow/tests`，CPU 上约 10 分钟）仍要全部通过。

## 7. 速度和资源（各机器在 M3 时实测）

- **参考速度**：cf_a2 在 4 卡上 1.8 s/步（示范 16 张图、截断梯度）；cf_b 在 4 卡上 2.7 s/步（SigLIP 冻结）。示范这一路回传梯度后会变慢。
- **如果单步超过 5 秒，或者显存不够**，按顺序尝试：
  1. 给 SigLIP 开重计算（remat），前提是 openpi 的代码支持；
  2. 示范帧数减到 8；
  3. 示范这一路保留截断梯度，SigLIP 只通过当前图像训练。
- **四个模型必须用同一套设置。** 由机器 A 在自己的 M3 里先定下来，写进 `state/M3_SETTINGS`。B 和 C 照这个设置跑；如果它们在自己的机器上跑不动，按上面的顺序退一步，在自己的 PROGRESS 里写明，并通知 A：写 `state/M3_SETTINGS_B` 或 `state/M3_SETTINGS_C`。A 汇总时要说明各模型实际用的设置。

## 8. 评测

### 8.1 协议

- 4 个留出任务，每个条件跑 50 次：初始状态 0–49，seed 7，每 5 步重新推理一次，最长 220 步（Spatial）或 280 步（Object）。
- 4 个任务都用渲染修正：`python -m eicl.cf_colorspace_eval`，参数和 `libero_icl.eval_libero` 相同。8.4 的训练任务检查也一样。
- 评测用渲染正常的卡（新机器上应该是全部 8 张）。
- 参数示例：`--policy contextflow --config vid_a --checkpoint <ckpt> --suite libero_spatial --task_ids 3 --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --demo human --out_dir <dir>`。
- 每个模型、每个种子都用最后一步的 checkpoint。

### 8.2 人手视频模型的条件（A 的 `vid_a`、B 的 `vid_b`，每个种子都跑）

| 条件 | 示范 | 指令 | 回答的问题 |
| --- | --- | --- | --- |
| h1 | 本任务的人手视频（`demo_00`） | 给 | 有指令时，视频有没有额外作用 |
| h2 | 不给（屏蔽） | 给 | 去掉视频还剩多少 |
| h3 | 配对留出任务的人手视频 | 给 | 给错视频会不会变差 |
| **h4** | **本任务的人手视频** | **不给** | **只看视频能不能做对（主结果）** |
| h5 | 配对留出任务的人手视频 | 不给 | h4 的对照：换成别的任务的视频，成功率应该明显下降 |
| h6 | 不给 | 不给 | 什么都不给时的下限 |
| h7 | 本任务的 `demo_01`、`demo_02`，各 50 次 | 不给 | 换一条视频，结果波动多大 |

### 8.3 机器人视频诊断模型的条件（C 的两个模型）

| 条件 | 示范 | 指令 |
| --- | --- | --- |
| r1 | 本任务的机器人俯视视频 | 给 |
| r2 | 不给 | 给 |
| r3 | 配对留出任务的机器人俯视视频 | 给 |
| r4 | 本任务的机器人俯视视频 | 不给 |
| r5 | 配对留出任务的机器人俯视视频 | 不给 |
| r6 | 不给 | 不给 |

**怎么读结果**：同一种上下文专家初始化下，比较 r4 和 h4（不给指令时，机器人视频对人手视频），再结合 r4 对 r5、h4 对 h5，判断第 0 节问题 5：
- r4 明显高于 r5，但 h4 和 h5 差不多：问题出在人手视频和头戴视角的差距。
- r4 也和 r5 差不多：只靠视频本身在这个设置下就学不会。

### 8.4 训练任务检查（门槛，每个模型、每个种子）

- TS1、TS2、TO1、TO2 各跑 50 次，给本任务的视频加指令（h1 或 r1），4 个任务合计不低于 70%。低于 70% 先排查；排查不出原因就停下来问。
- 再测两组：给视频、不给指令（h4 或 r4）；什么都不给（h6 或 r6）。用来看视频在训练任务上是否已经起作用。

### 8.5 统计

- 每个结果报告"成功次数 / 50"和 Wilson 95% 区间；4 个任务合计的 200 次单独报告。
- 两个种子分别报告，再报告两个种子的平均。
- 配对检验用双侧精确 McNemar，按同一任务、同一初始状态配对。两个种子合并检验时，就是 400 对。需要的比较：
  - h4 对 h5、h4 对 h6（主结论看这两组）；
  - h1 对 h2、h1 对 h3；
  - `vid_a` 对 `vid_b`；
  - r4 对 h4，同一种初始化下比较；
  - h1、h4 分别对 B0、B1（论文学习率）、CF-A' 的已有结果。

### 8.6 离线探针（每台机器给自己的模型做，在训练结束后、闭环评测前做，很便宜）

- **查询帧**：留出任务的机器人示范帧，每个任务取 3 条示范、每条 8 帧。
- **对比的示范**：正确视频、配对任务的视频、屏蔽示范，有指令和无指令各做一组。
- **记录**：预测的前 5 步动作变了多少，以及和真实动作的平均绝对误差。
- **另外两项**：把视频帧打乱顺序；换成同任务的另一条视频。
- 写法可以参考 `$ZW/embodied_icl/outputs/cf_check/demo_probe_a2.py`。
- **怎么读**：如果换成配对任务的视频后，无指令时的误差明显变大，说明模型读了视频。

### 8.7 中途检查（每台机器给自己的模型做，不算正式结果）

第 10k 步的 checkpoint 存下后，每项跑 10 次的快速评测：TS1、TO1、S1、O1 上的 h4 和 h6（C 的模型测 r4 和 r6）。

- 用 1–2 张卡跑，跑完就停，尽量少影响训练速度。
- 只用来提前发现问题，不要据此修改正在跑的训练配置。

## 9. 已有结果（对比用，不要重跑）

留出任务，每个任务 50 次中成功的次数：

| 模型 | S1 | S2 | O1 | O2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| B0：只给指令 | 9 | 9 | 0 | 2 | 20/200 |
| B1：用机器人示范微调 100 步，学习率 2.5e-6 | 21 | 50 | 49 | 45 | 165/200 |
| CF-A'：给机器人示范的状态、动作和图像，带指令 | 35 | 30 | 25 | 48 | 138/200 |
| 论文的 ContextFlow（按百分比换算） | 43 | 21 | 38 | 45 | 147/200 |

渲染方式：
- CF-A' 的 Object 两个任务用了渲染修正；B0、B1 用的是原始渲染。
- B0、B1 在 O1、O2 上用修正渲染重测过，变化都在噪声内：B0 是 0 和 4，B1（学习率 2.5e-5）是 11 和 37。

## 10. 报告

- **B 和 C**：写 DONE 标记之前，先写好 `$VID/outputs/report/summary_B.md` 或 `summary_C.md`，内容包括：
  - 本机所有结果表（第 8 节）；
  - 训练曲线和每步时间；
  - 实际用的第 7 节设置；
  - 结果文件路径。
- **A**：写 `$VID/outputs/report/REPORT.md`，内容包括：
  - **结果总表**：4 个模型 × 各自的条件，每个任务一列，再加合计；人手视频模型的两个种子分开列，再列平均；旁边列出第 9 节的已有结果。
  - 8.5 的全部配对检验。
  - 训练任务门槛（8.4）和离线探针（8.6）的结果。
  - 每个模型的训练曲线、每步时间、显存，以及实际用的第 7 节设置。
  - 和论文、和 CF-A' 的所有不一致之处。
  - **结论**：逐条回答第 0 节的 5 个问题。
- 每个数字都能追溯到 `$VID/outputs/` 下的文件。

## 11. 里程碑和验收

**机器 A**
- **A-M0 环境**：
  - GPU 空闲。
  - 渲染自检：在每张卡上渲染 libero_spatial 任务 0 的同一个初始状态，比较俯视图和腕部图的像素标准差。各张卡的结果应该一致，正常值大约是俯视 49–50、腕部 63。结果写进 PROGRESS。
  - worktree 和 `env.sh` 建好，原有 12 个单元测试通过。
- **A-M1 数据**：第 5.2 节的预抽帧全部完成，5.4 的验收通过，写 `state/M1_DONE`。
- **A-M2 代码**：第 6.4 节的单元测试全部通过，包括原有的 12 个。提交代码，打 tag `video_icl_m2`，写 `state/M2_DONE`。
- **A-M3 冒烟测试**：
  - `vid_a` 用真实尺寸，在 2 个训练任务上训 300 步，loss 明显下降。
  - 记录每步时间和显存，按第 7 节定下设置，写 `state/M3_SETTINGS`。
  - 完整跑通 1 个闭环 episode，h1、h4 两种条件都要跑。
- **A-M4 训练**：`vid_a` 的种子 42、43 都训完 20k 步，按 8.7 做中途检查。
- **A-M5 门槛和探针**：训练任务门槛（8.4）通过；离线探针（8.6）完成。
- **A-M6 评测**：8.2 的全部条件，两个种子都跑完。结果文件齐全，并逐个核对协议参数：50 次、初始状态 0–49、seed 7、示范和条件对应。写 `state/A_DONE`。
- **A-M7 报告**：`B_DONE` 和 `C_DONE` 都出现后，按第 10 节完成 REPORT.md。

**机器 B**
- **B-M0 环境**：GPU 空闲；渲染自检同 A-M0。
- **B-M3 冒烟测试**：等 `state/M2_DONE` 出现后，读 `state/M3_SETTINGS`（如果还没有，先按默认设置测，测完和 A 的设置对齐）。`vid_b` 训 300 步，loss 明显下降；完整跑通 1 个闭环 episode，h1、h4 两种条件都要跑。
- **B-M4 训练**：`vid_b` 的种子 42、43 都训完 20k 步，做中途检查。
- **B-M5 门槛和探针**：同 A-M5。
- **B-M6 评测**：8.2 的全部条件，两个种子都跑完并核对参数；写好 `summary_B.md`，然后写 `state/B_DONE`。

**机器 C**
- **C-M0 环境**：同 B-M0。
- **C-M3 冒烟测试**：等 `state/M2_DONE` 出现后，读设置的方式同 B-M3。`vid_a_robot` 和 `vid_b_robot` 各训 300 步，loss 明显下降；完整跑通 1 个闭环 episode，r1、r4 两种条件都要跑。
- **C-M4 训练**：两个模型都训完 20k 步，做中途检查。
- **C-M5 门槛和探针**：同 A-M5。
- **C-M6 评测**：8.3 的全部条件，两个模型都跑完并核对参数；写好 `summary_C.md`，然后写 `state/C_DONE`。

## 12. 什么时候停下来问我

- M0 不通过：卡不够、所有卡渲染都坏、环境不能用。
- B 或 C 等了 12 小时还没看到 `state/M2_DONE`。
- A 等 `B_DONE` 或 `C_DONE`，超过 48 小时还没出现。
- 第 7 节的三个办法都试过，4 张卡上仍然训不动。
- 训练任务门槛低于 70%，而且排查后找不到原因。
- 发现别的机器在跑同一个训练（锁冲突）。
- 要继续就必须用到第 2 节禁止的输入，比如手部关节，或者机器人的状态、动作。

其他决定自己做，写进自己的 PROGRESS。

## 13. 不在本任务范围内

- 换成 π0 底座。
- 用 LIBERO-90 或其他数据扩充训练。
- 把人手动作换算成机器人动作。
- 真机实验。

## 附：三台机器的 goal 文本

三台机器可以同时启动，各自在本机贴对应的一段。

机器 A：

```
/goal 你是机器 A（负责人）。按 /high_perf_store3/users/fuhu/zero-wam/video_icl/GOAL.md 执行 A 的全部工作：A-M0；A-M1 数据和 A-M2 代码及单元测试（完成后写 state/M1_DONE、state/M2_DONE，打 tag video_icl_m2）；训练并评测 vid_a 的种子 42 和 43（A-M3 到 A-M6）；最后等 state/B_DONE 和 state/C_DONE 都出现后完成 A-M7 汇总报告。完成标准：第 11 节里 A 的里程碑全部通过验收，video_icl/outputs/report/REPORT.md 逐条回答第 0 节的 5 个问题，每个数字都能追溯到 video_icl/outputs/ 下的文件。执行记录只写 video_icl/PROGRESS_A.md。遇到第 12 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```

机器 B：

```
/goal 你是机器 B。按 /high_perf_store3/users/fuhu/zero-wam/video_icl/GOAL.md 执行 B 的工作：先做 B-M0；等 state/M2_DONE 出现（每 10 分钟查一次）后，训练并评测 vid_b 的种子 42 和 43（B-M3 到 B-M6）；写好 video_icl/outputs/report/summary_B.md 后写 state/B_DONE。完成标准：第 11 节里 B 的里程碑全部通过验收，所有结果文件齐全。执行记录只写 video_icl/PROGRESS_B.md，不要改 video_icl/code，也不要改别的机器的文件。遇到第 12 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```

机器 C：

```
/goal 你是机器 C。按 /high_perf_store3/users/fuhu/zero-wam/video_icl/GOAL.md 执行 C 的工作：先做 C-M0；等 state/M2_DONE 出现（每 10 分钟查一次）后，训练并评测诊断模型 vid_a_robot 和 vid_b_robot（C-M3 到 C-M6）；写好 video_icl/outputs/report/summary_C.md 后写 state/C_DONE。完成标准：第 11 节里 C 的里程碑全部通过验收，所有结果文件齐全。执行记录只写 video_icl/PROGRESS_C.md，不要改 video_icl/code，也不要改别的机器的文件。遇到第 12 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
