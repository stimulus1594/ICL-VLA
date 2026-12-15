# 任务书：在 LIBERO-Ego 上复现 CapPro（arXiv 2610.19746v3），在 r5hcz 上做

给 t-20261202200040-r5hcz 上的 goal 会话使用，写于 2026-12-02。训练和仿真评测都在本机做。同目录的 `GOAL_robotwin.md` 是 RoboTwin 版，暂缓，不要执行。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$CP=$ZW/cappro`（本任务的目录）
- `$CF=$ZW/contextflow_pi05`
- `$VID=$ZW/video_icl`
- `$EGO=$ZW/embodied_icl/data/LIBERO-Ego`
- `$SH=/high_perf_store3/users/fuhu/shared`

## 0. 目标

论文：Qi Chen 等，*One-shot Human Video-Guided Adaptation for Vision-Language-Action Models*，arXiv 2610.19746v3。PDF 和抽出的文字在 `$CP/paper/`。方法（论文第 3 节）是在预训练的 π0.5 上加两个模块：
- **人类视频表示**：
  - 视频均匀取 8 帧，用 π0.5 的 SigLIP 编码；GridS 每帧采 32 个 token，加上帧进度 p = j/(N−1) 的正弦编码。
  - 4 个可学习的槽和视频 token、池化后的当前机器人图像一起过 VLM，得到执行上下文 S_t。这一路看不到指令。
  - 训练时用"阶段描述"（phase caption）的自回归损失监督 S_t，权重 0.1。
- **动作头**：action prefix = [机器人图像; 视频 token; tanh(γ)·S_t; 指令和状态]，γ 初值 0.1。

论文在 RoboTwin 上做，人类视频、任务划分和 checkpoint 都没公开。本任务把方法原样搬到 LIBERO-Ego 上，划分、机器人数据和评测协议都沿用 B0 和 video_icl，结果直接和这些模型比较。因为基准换了，结果不能和论文的数字直接比。

要回答的问题：
1. 给指令时（这是 CapPro 的协议），CapPro 在 4 个留出任务上是否明显高于不看视频的 π0.5？对照是同样配方的 LoRA 基线，另列 B0。
2. CapPro 读不读视频？同一个 checkpoint 分别给正确视频（h1）、错配视频（h3）、屏蔽视频（h2），差多少？论文里错配视频让 Target Avg 从 29.5 掉到 8.0。
3. 训练任务（TS1、TS2、TO1、TO2）上，CapPro 是否不低于基线？论文的 Source 是 68.6 对 64.2。
4. 在同一协议下，和 B0、B1，以及 video_icl 的 V-R、V-P 的 h1–h6 相比如何？
5. 不给指令时（h4–h6），视频能不能单独说明任务？CapPro 训练时一直给指令，所以这一项只作诊断。
6. （T2）去掉 caption 损失后，h1 和 h3 的差是否消失？论文里 Target 从 29.5 掉到 16.5。离线算出的 N̂_swap 和 N̂_none 是多少？

**完成标准**：
- 第 10 节的 T1 里程碑全部通过验收。
- `$CP/outputs/report/REPORT.md` 逐条回答问题 1–5（T2 做完再补问题 6），并附第 9 节的差异表。
- 每个数字都能追溯到 `$CP/outputs/` 下的文件，或者第 3.4 节列出的已有结果文件。

## 1. 公开了什么、缺什么（2026-12-02 核对）

官方仓库已克隆到 `$CP/code_official`，当前 commit bcc8e62，推理代码在 0ba3dbe（11-29）。这个目录只读。

| 内容 | 状态 | 本任务的做法 |
|---|---|---|
| 模型代码 | 有。`cappro/src/openpi/models/pi0.py`、`pi0_config.py` 里有 GridS、进度编码、槽、caption 的注意力掩码和损失、门控、action prefix。`compute_loss_with_metrics` 已经返回 action loss + 0.1 × caption loss | 原样使用 |
| 推理配置 | 有，`cappro/src/openpi/training/config.py` 第 73–97 行，是 RoboTwin 双臂的配置 | CapPro 的字段照抄，输入格式换成 LIBERO 的（第 6 节） |
| 人类视频 | 只有一条 RoboTwin 样例 | 用 LIBERO-Ego |
| checkpoint | 没有 | 自己训练 |
| 训练代码 | 没有。`src/openpi/training/` 下只有 `config.py` 和 `sharding.py` | 用 `$CF/code` 的训练循环和数据管线，补写 CapPro 的部分 |
| 阶段描述、阶段边界 | 没有 | 阶段用 embodied_icl 已有的子任务标签，描述自己写（第 5 节） |

**论文给出的超参数**（表 2、第 4.2 节）：
- Ns = 8，S = 32，M = 4，λcap = 0.1，门控初值 0.1，H = 50；
- batch 128，峰值 LR 2.5e-5，AdamW，cosine 调度；
- LoRA 的 rank/alpha：VLM 16/16，动作专家 32/32；
- 训练 100k 步。

没写的有：warmup、最低 LR、EMA、SigLIP 是否冻结。

**论文的数字**（表 3、表 5，RoboTwin，%）。Target Avg 是 26 个 Target 任务的平均，Overall 是 39 个任务的平均：

| 方法 | Source | A1 | A2 | B | Target Avg | Overall |
|---|---|---|---|---|---|---|
| π0.5（Source-trained） | 64.2 | 34.6 | 2.4 | 4.0 | 10.5 | 28.4 |
| CapPro | 68.6 | 45.0 | 29.0 | 20.7 | 29.5 | 42.5 |
| CapPro，错配视频 | 51.1 | 24.9 | 3.1 | 2.7 | 8.0 | 22.4 |
| CapPro，去掉 caption 损失（重训） | 69.5 | 40.9 | 8.6 | 9.8 | 16.5 | 34.2 |
| π0.5，39 个任务全监督 | 63.7 | 52.9 | 49.6 | 45.4 | 48.7 | 53.7 |

本任务的 4 个留出任务（S1、S2、O1、O2）都是训练任务的近邻变体，最接近论文的 Target-A1。

## 2. 规则

- **只读**：
  - `$CF`、`$VID`、`$ZW/embodied_icl`（包括 `$EGO`）、`$ZW/icl`、`$ZW/conda_envs`、`$CP/code_official`、`$SH`；
  - `$ZW` 下的其他项目目录：demo_swap、layout_test、relayout、necessity、cf_official、libero_latent、critic、outputs、paper_icml2027、RoboTwin、Zero-WAM。
  - 需要代码时，`git clone` 到 `$CP` 下，不用 `git worktree`。
- **CapPro 发布的文件一个字节都不改**，包括 `cappro/src/openpi/` 下的全部文件和 `pi_model.py`。
  - M0 记下它们的 sha256，M6 再核对一次。
  - 需要的适配放在新文件里，或者放在 `$CP/code` 克隆出来的 contextflow 代码里（那份可以改）。
  - 如果不改发布的文件就跑不通，停下来问我。
- 不往 `$ZW/conda_envs` 里装包。缺包时在 `$CP/envs/` 下建 `--system-site-packages` 的 overlay venv，用国内镜像安装，版本写进 PROGRESS.md。
- **工程约定**：
  - 代码在 `$CP/code`，按里程碑提交；git 命令一律用绝对路径。
  - 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。
  - 运行时设 `PYTHONDONTWRITEBYTECODE=1`。缓存和临时文件放 `$CP/.cache/`，XDG_CACHE_HOME 和 TMPDIR 都指到这里。
- 执行记录只写 `$CP/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。
- 不编数字。不往任何文件里写 token 或密码。

## 3. 环境、代码和数据

### 3.1 机器和环境

- **机器**：t-20261202200040-r5hcz，8×H20。M0 记下 `hostname`，确认 8 张卡空闲：每张显存占用低于 4 GB，没有别的计算进程。
- **环境**：`$ZW/conda_envs/openpi`。里面有 jax 0.5.3、flax 0.10.2、orbax 0.11.13、optax、LIBERO 和 EGL 渲染。B0、CF、video_icl 都用它训练和评测。
- **环境脚本**：照 `$VID/env.sh` 抄到 `$CP/env.sh`，改三处：
  1. PYTHONPATH 第一项换成 `$CP/code`；
  2. openpi 源码换成第 3.2 节的合并树；
  3. 末尾保留 `$ZW/embodied_icl`，颜色修正 `eicl.cf_colorspace_eval` 要用。

### 3.2 代码

- **contextflow 代码**：
  ```bash
  git clone /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code /high_perf_store3/users/fuhu/zero-wam/cappro/code
  git -C /high_perf_store3/users/fuhu/zero-wam/cappro/code checkout -b cappro video_icl_m2
  ```
  tag `video_icl_m2`（05f398a）里已经有本任务要用的东西：
  - `contextflow/train.py`：B0 用的训练循环；
  - `contextflow/data.py`：libero4 数据管线，可以读 LIBERO-Ego 示范；
  - `contextflow/prep_ego.py`：LIBERO-Ego 抽帧；
  - `contextflow/policy.py` 和 `contextflow/vid_eval.py`：评测，支持 h1–h7 条件、`--demo human/human_mismatch/none`、`--demo_index`、`--no_prompt`；
  - `contextflow/render_check.py`：渲染自检；
  - `libero_icl/eval_libero.py`：LIBERO 评测脚本。
- **openpi 合并树**：
  - B0 用的 openpi 是 `$ZW/icl/openpi`（上游 Physical-Intelligence/openpi @ 215abfb）。CapPro 发布的是同名模块的修改版，从 RoboTwin 自带的 openpi 改出来，包名都叫 `openpi`，会冲突。
  - 建议做法：把 `$ZW/icl/openpi/src/openpi` 复制到 `$CP/code/third_party/openpi/src/openpi`，再用 `$CP/code_official/cappro/src/openpi/` 下的全部文件覆盖同名文件（包括新增的 `policies/support_video.py`）。PYTHONPATH 用这棵树代替 `$ZW/icl/openpi/src`。
  - 不改 CapPro 的任何文件。如果别的模块因为接口不兼容跑不通，在 contextflow 代码里加适配，不要改合并树里来自 CapPro 的文件。
  - 合并树里每个文件来自哪里（上游还是 CapPro）写成清单，放进 PROGRESS.md。
  - M1 用第 10 节的一致性检查验证合并树。

### 3.3 数据

- **机器人数据**：
  - 路径：`$CF/data/libero4`，划分 `$CF/data/splits.json`，归一化统计量 `$CF/data/norm_stats.json`，都和 B0 相同。
  - 每条示范是 224×224 的 `top_image.npy` 和 `wrist_image.npy`，加上 `state.npy`（8 维）、`actions.npy`（7 维）和 `meta.json`。`meta.json` 的 `src` 是 LeRobot 的 parquet 路径。
  - text 划分有 36 个训练任务，1,516 条，251,068 帧。
- **人类视频**：`$EGO`，40 个任务各 50 条，共 2,000 条。
  - 每条是 mp4 加 hdf5：640×480、62.5 Hz 的第一人称视频，录制方式是人戴 VR 头显在 LIBERO 原场景里做任务，画面渲染出 MANO 手；hdf5 里有双手关节和相机位姿。
  - hdf5 的 attrs 里有 `acting_hand`：LIBERO-Goal 的任务 0 和 9 是 `left`，其余是 `right`。
  - LIBERO-Ego 的 `(suite, task_id)` 就是 `libero4/suite_map.json` 的 `(suite, suite_task_id)`，video_icl 逐个核对过。
  - 模型输入只能用视频像素；hdf5 只用来取 `acting_hand` 和画分析图。
- **子任务标签**（阶段边界的来源）：`$ZW/embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json`。
  - 每条 LIBERO 原始示范 `demo_N` 有：`T`、`subtasks`（每项含 name、start、end、source，name 是谓词形式，例如 `grasp akita_black_bowl_1`、`on akita_black_bowl_1 plate_1`）、`events` 和 `success`。
  - 汇总在 `$ZW/embodied_icl/outputs/subtasks/libero_raw_summary.json`。这些标签由仿真状态逐步计算 BDDL 谓词得到，再加抓取检测。
- **LeRobot 和原始示范的对应**：`$SH/datasets/libero_official_episode_manifest.jsonl`，按 `episode_index` 给出 `hdf5_file` 和 `demo_key`。
  - 1,693 条里，1,488 条长度和原始示范相同。
  - 205 条差几帧，因为去掉了 no-op 动作，例如 214 对 216。
- **权重**：`$SH/models/pi05_base/params`。

### 3.4 已有结果（只读，报告里并排比较，数字从结果文件重新数）

| 模型 | 说明 | 结果文件 |
|---|---|---|
| B0 | π0.5，只给指令，36 个训练任务，全量微调 30k 步。留出任务 20/200，训练任务 191/200 | `$CF/outputs/eval/b0/`（原始渲染） |
| B1 | B0 再用 1 条机器人示范微调 100 步，每个留出任务一个模型。留出任务 117/200 | `$CF/outputs/eval/b1/` |
| V-R、V-P（s42、s43）、V-R+DS、V-P+DS | video_icl 的人手视频模型，h1–h7 条件和本任务相同 | `$VID/outputs/eval/<模型>/<种子>/held/h*/` |

## 4. 划分和固定的视频

**划分**：用 `$CF/data/splits.json` 的 text 划分。
- 36 个训练任务。
- 留出任务：S1（spatial 3）、S2（spatial 8）、O1（object 7）、O2（object 5）。
- 训练任务检查：TS1（spatial 6）、TS2（spatial 4）、TO1（object 9）、TO2（object 4）。
- 留出任务的机器人数据和它们的 200 条人类视频不能进训练。数据代码里加断言，单元测试也要覆盖，照 video_icl 的做法。

**训练用的人类视频**：36 个训练任务每个 50 条，共 1,800 条，和 video_icl 完全相同。论文每个 Source 任务只用 10 条，这一点记为差异。

**评测用的视频**（和 video_icl 相同）：
- h1–h6 用本任务（或配对任务）的 `demo_00`；
- h7_d1、h7_d2 用 `demo_01`、`demo_02`；
- 配对关系照 `splits.json` 的 `mismatch`：S1↔S2，O1↔O2。

## 5. 数据准备（M2）

### 5.1 支持视频库

- **取帧**：每条视频取 8 帧，下标 j_i = round(linspace(0, n−1, 8))，进度 p_i = j_i/(n−1)，对应论文式 3。
- **解码和缩放**：照 `contextflow/prep_ego.py` 的做法，用 PyAV 解码，再用 `openpi_client.image_tools.resize_with_pad` 缩到 224×224：640×480 缩成 224×168，上下各补 28 行黑边。和 video_icl 一致。
- **存储**：按公开代码的格式写到 `$CP/data/support_bank/human/<suite>_task<NN>/libero/demo_<KK>/ego/{frames.npy, meta.json}`。
  - `frames.npy` 是 (8, 224, 224, 3) 的 uint8；
  - `meta.json` 写 progress，以及原始帧数和帧下标。
  - 公开的 `SupportVideoBank.load` 要能直接读。
- **检查**：
  - 2,000 条全部写出；
  - 解码帧数等于 manifest 的 `n_frames`；
  - 没有黑屏帧；
  - 每个套件抽 2 条拼成 8 帧缩略图，人看一遍。

### 5.2 阶段描述（只做 36 个训练任务）

- **阶段**：K_T 取这个任务子任务标签里的子任务个数。只有 1 个子任务的任务，按第一次抓取或接触拆成"接近"和"完成"两段，规则自己定，写进代码。
- **描述**：把每个子任务写成一句英文，风格照论文图 3。
  - 例如 `grasp akita_black_bowl_1` → "Reach for and grasp the black bowl with the right hand"，`on akita_black_bowl_1 plate_1` → "Move the black bowl and place it on the plate"。
  - 物体名从任务指令和 BDDL 里取。
  - 手从 hdf5 的 `acting_hand` 取。同一任务的 50 条视频用的是同一只手，所以每条视频的描述相同，这一点记为差异。
- **存储**：`$CP/data/captions/<suite>_task<NN>.json`。
- **检查**：
  - 全部描述列进 PROGRESS.md；
  - 用公开的 `tokenize_caption_teacher_forcing` 处理后，每条都不超过 96 个 token。

### 5.3 阶段边界

- **对应**：每条 libero4 训练示范，先用 `meta.json` 的 `src` 找到 LeRobot 的 `episode_index`，再用 manifest 找到原始示范，取它的子任务标签。
- **归一化**：边界按原始长度归一化，b_k = start_k / T_orig。CapPro 用的就是归一化进度，所以长度差几帧的 205 条直接用。
- **核对**：把 `grasp` 子任务的结束点，和 libero4 动作第 7 维（夹爪）第一次闭合的位置比较，都换成归一化进度。
  - 报告差值的中位数和第 95 百分位。
  - 要求 95% 的示范差值 < 0.05，不够就查原因。
- **缺标签**：找不到标签的示范，按 K_T 等分，报告条数；超过 5% 就停下来问我。
- **训练时用法**：第 t 帧的进度是 t/(T−1)，看它落在哪一段，就用这条视频那一段的描述。

## 6. 训练（M3、M4）

**模型配置**：
- CapPro 的字段全部照公开的 `_CONFIG`：
  - `pi05=True`；`paligemma_variant="gemma_2b_lora"`，`action_expert_variant="gemma_300m_lora"`；
  - 支持视频：`use_support_context=True`，`num_support_frames=8`，`use_support_progress=True`，`use_support_role_embedding=True`，`support_progress_embed_dim=128`；
  - GridS：`use_support_grid_sampling=True`，`support_grid_hidden_dim=256`，`support_grid_tokens_per_frame=32`，`use_support_token_compression=False`；
  - caption：`use_caption_supervision=True`，`caption_max_len=96`，`caption_decode_chunk_size=4`，`caption_loss_weight=0.1`；
  - 槽和门控：`num_caption_queries=4`，`caption_action_gate_init=0.1`，`caption_robot_tokens_per_image=64`。
- 输入格式和 B0 相同：
  - 两路图像：`base_0_rgb` 是俯视，`left_wrist_0_rgb` 是腕部，没有第三路；
  - 8 维状态按 π0.5 的方式离散后写进指令；
  - `action_dim=32`，`action_horizon=50`，`max_token_len=128`。
- 归一化统计量用 `$CF/data/norm_stats.json`。

**权重和冻结**：
- 从 pi05_base 加载。新增参数随机初始化：`support_*`、`caption_query_tokens`、`caption_action_gate` 和 LoRA。M3 打印一份清单，列出哪些参数从 pi05_base 加载、哪些是新建的。
- 冻结用模型配置自己的 `get_freeze_filter()`，它冻结 `.*llm.*` 里除 LoRA 以外的参数，SigLIP 保持可训练。B0 也训练 SigLIP。

**配方**（所有模型相同，和 B0 一致，见 `$CF/code/contextflow/config.py` 的 `b0`）：
- batch 32，30k 步；
- AdamW 用 openpi 默认值：b1 0.9，b2 0.95，weight decay 1e-10，梯度裁剪 1.0；
- cosine 学习率：warmup 1,000 步，从 2.5e-5 降到 2.5e-6，在第 30k 步降到底；
- 不用 EMA，随机种子 42。
- 论文是 batch 128、100k 步，换算下来在 LIBERO 上约 50 个 epoch，太多。这里和 B0 用同样的样本量，记为差异。

**样本**：
- 机器人帧的抽法和 B0 相同。
- 人类视频：从这个任务的 50 条里按固定种子均匀抽一条。
- caption：按第 5.3 节选出这一段的描述，用公开的 `tokenize_caption_teacher_forcing` 处理。`caption_hand_side_mask` 标出 left / right 的 token，只用于日志。
- 数据增强用模型自己的 `preprocess_observation(train=True)`，只增强机器人图像。
- CapPro 和基线的机器人样本顺序要完全相同。单元测试的写法参考 tag `video_icl_D_m2` 里 `contextflow/tests/test_video_ds.py` 的 `test_same_training_data_as_control`：前 200 个样本的任务、episode、帧逐个相同。

**模型**：
- **T1**：
  - `cappro_l36`：CapPro。
  - `pi05lora_l36`：不看视频的 LoRA 基线。和 CapPro 用同一个模型类、同样的 LoRA 变体，`use_support_context=False`，`use_caption_supervision=False`，其余全部相同。
- **T2**：`cappro_l36_nocap`，只把 `caption_loss_weight` 设为 0，其余和 `cappro_l36` 相同。
- checkpoint 存到 `$CP/checkpoints/<配置>/run/<步数>`，每 2,000 步存一次，保留 10000、20000、29999。

**试跑（M3）**：
- `cappro_l36` 在 2 个训练任务上训 300 步，batch 32。要看到：
  - action loss 下降；
  - caption token 准确率明显高于"每次都猜最常见 token"的水平，而且在上升；
  - 门控 tanh(γ) 离开初值 0.0997；
  - 没有 NaN。
- 存档、重新加载、采样都正常。
- 用这个 checkpoint 按 h1 跑 1 次 S1，只要求全流程跑通。
- 测出 4 卡和 8 卡时每步的秒数和峰值显存。我的粗估是 4 卡 4–5 秒/步，30k 步要 35–40 小时，以实测为准。

**正式训练（M4）**：
- 按实测速度安排，目标是两个 T1 模型尽早都训完。例如 `cappro_l36` 用 GPU 0–3；`pi05lora_l36` 用 GPU 4–7，它训完后同一组卡马上开始 `cappro_l36_nocap`，不用等报告写完。
- loss 曲线存成 PNG，包括 action loss、caption loss、caption 准确率和门控值。

## 7. 评测（M5）

**协议**：和 video_icl 完全相同。
- 每个（条件，任务）跑成一个 `python -m eicl.cf_colorspace_eval` 进程，所有任务都开颜色修正。
- 每个任务 50 次，初始状态 0–49，env seed 7，每 5 步重规划；最大步数 Spatial 220、Object 280；flow 采样 10 步。
- 在 `$CP/code` 里加一个 CapPro 策略类，接到 `contextflow.policy` 和 `contextflow.vid_eval` 上，支持 `--demo human/human_mismatch/none`、`--demo_index`、`--no_prompt`。
- 屏蔽视频用公开代码的 `make_null_video_support`，帧全黑，mask 全为 False。CapPro 训练时没见过屏蔽的视频，所以 h2、h6 偏离训练分布；判断模型读不读视频，以 h3 为主。
- 每个结果 json 里记下用的视频路径。

**条件**（条件名和 video_icl 相同）：

| 条件 | 视频 | 指令 |
|---|---|---|
| h1 | 本任务 demo_00 | 给 |
| h2 | 屏蔽 | 给 |
| h3 | 配对任务 demo_00 | 给 |
| h4 | 本任务 demo_00 | 不给 |
| h5 | 配对任务 demo_00 | 不给 |
| h6 | 屏蔽 | 不给 |
| h7_d1、h7_d2 | 本任务 demo_01、demo_02 | 不给 |
| p1（不看视频的模型） | 无 | 给 |

**T1**：
- `cappro_l36` 29999：留出任务跑 h1–h6，训练任务检查跑 h1。
- `pi05lora_l36` 29999：留出任务和训练任务检查都跑 p1。
- B0 29999：用同一套评测（开颜色修正）重测留出任务和训练任务检查的 p1。原来的 B0 结果是原始渲染。

**T2**：
- `cappro_l36` 29999：h7_d1、h7_d2。
- `cappro_l36_nocap` 29999：留出任务跑 h1、h2、h3，训练任务检查跑 h1。
- `cappro_l36` 10000 和 20000：留出任务跑 h1、h3。

**输出**：`$CP/outputs/eval/<配置>/<步数>/<held|train>/<条件>/<suite>/task_XX.json`，格式和 video_icl 相同。用 `vid_eval check` 的方式核对：文件齐全、每个 50 次、初始状态 0–49、每个条件用的视频都对。

## 8. 统计和报告（M6）

**主表**：每个模型 × 条件列出 S1、S2、O1、O2 和合计（/200），附 Wilson 95% 区间；训练任务检查单独列一张表。

**并排比较**：
- B0（原始渲染和本任务重测各一行）、B1；
- V-R、V-P 各种子的 h1–h6，从第 3.4 节的文件重新数。

**配对检验**：按（任务，初始状态）配对，用双侧精确 McNemar 检验，比较这几组：
- CapPro h1 对 p1，分别对 `pi05lora_l36` 和重测的 B0；
- CapPro h1 对 h3、h1 对 h2、h4 对 h5；
- CapPro h1 对 V-P 两个种子的 h1。

**检出能力**：200 个配对大约只能检出 10–13 个点的差别，依据是 `$ZW/paper_icml2027/scripts/mcnemar_power.py`。差别更小的，报告里写"测不出"，不要写"没有差别"。

**和论文比**：只比方向，不比数字，例如"视频带来提升""错配视频变差""训练任务不掉"在这里是否成立。

**T2 补充**：
- 去掉 caption 损失的结果。
- 离线 N̂：方法照 `$ZW/necessity/GOAL.md` 第 4 节，查询帧用 `$ZW/necessity/outputs/loss/queries.json` 里留出任务的那部分。
  - 对 `cappro_l36` 和 `cappro_l36_nocap` 的 10000、20000、29999，算正确视频、配对任务视频、屏蔽视频三种情况的 action loss（caption loss 另列）；
  - 每帧固定 8 组噪声；
  - 得出 N̂_swap 和 N̂_none，和 necessity 的 V-R、V-P 结果并排。

最后列出第 9 节的差异表，逐条回答第 0 节的问题。

## 9. 和论文的差异（报告里必须列出）

| 项目 | 论文 | 本任务 |
|---|---|---|
| 基准 | RoboTwin 2.0，双臂；13 个 Source 任务，26 个 Target 任务 | LIBERO，单臂；36 个训练任务，4 个留出任务（近邻变体） |
| 人类视频 | 真人用真实物体录制；每个 Source 任务训练用 10 条 | LIBERO-Ego：VR 里在 LIBERO 原场景录制，渲染 MANO 手；每个训练任务 50 条 |
| 机器人数据 | 每个任务 50 条 clean + 500 条 randomized | LIBERO 原始示范，1,516 条 |
| 阶段边界 | 关节轨迹的运动学规则 | 仿真状态算出的子任务标签，按长度归一化 |
| 阶段描述 | 每条视频各自的描述，例如用哪只手 | 同一任务的视频描述相同（一个任务只用一只手） |
| 训练 | batch 128，100k 步 | batch 32，30k 步，和 B0 同样的 cosine 调度，不用 EMA |
| 输入格式 | 3 路相机，14 维状态和动作 | 2 路相机，8 维状态，7 维动作，max_token_len 128 |
| 视频缩放 | 没写 | resize_with_pad，和 video_icl 相同 |
| 评测 | 每个任务 clean 和 randomized 各 10 个 batch × 100 次 | 每个任务 50 个官方初始状态，固定一条视频 |

## 10. 里程碑和验收

- **M0 环境**（约 1 小时）：
  - 记下 hostname，确认 8 卡空闲；
  - 代码已克隆，合并树建好，CapPro 发布文件的 sha256 记进 PROGRESS.md；
  - `$CP/env.sh` 能 import 需要的模块；
  - `python -m contextflow.render_check` 在 8 张卡上通过，像素和要和 `$VID/outputs/report/render_check.json` 相同：俯视 17989059，腕部 18617173。
- **M1 代码通路**（约半天）：
  - **合并树一致性**：CapPro 的 `Pi0` 关掉视频和 caption 后，和 `$ZW/icl/openpi` 的 π0.5 用同一组参数（pi05_base）、同一个 batch、同一个 rng 算 `compute_loss`，比较结果。
    - 在 float32 下比：模型 dtype 设为 float32，`JAX_DEFAULT_MATMUL_PRECISION=highest`，要求相对差 < 1e-5。
    - 在 bf16 下写出实际的相对差。结构不同的 bf16 计算可能差到 1% 左右，necessity 在同样的检查里见过 0.13%–1.13%。
    - 再换一个 rng 作对照：换 rng 后的差应该远大于上面两个数。
  - 未训练的 CapPro（pi05_base 加随机初始化的 CapPro 模块）能算 loss，能采样动作。
  - 按 h1 在 S1 上跑通 1 次评测，测出每次推理的耗时。
- **M2 数据**（约半天）：第 5 节全部完成，各项检查通过，数字写进 PROGRESS.md。
- **M3 训练代码和试跑**（约半天）：
  - 单元测试通过，覆盖这几项：留出任务不进训练；样本顺序和基线相同；屏蔽视频时换掉视频内容，loss 逐位不变；caption 标签按进度选对。
  - 第 6 节的试跑条件全部满足，测完速度。
- **M4 正式训练**（约 2 天）：`cappro_l36` 和 `pi05lora_l36` 训完，loss 曲线存好。
- **M5 评测**（约半天）：第 7 节的 T1 条件全部完成，核对通过。
- **M6 报告**：REPORT.md 按第 8 节写完，CapPro 发布文件的 sha256 和 M0 记录的一致。
- T2 在 GPU 空出来以后就做，做完补进报告。

## 11. 什么时候停下来问我

- GPU 被别的任务占着。
- 不改 CapPro 发布的文件就跑不通。
- 合并树一致性检查不通过，而且查不出原因。
- 超过 5% 的训练示范找不到子任务标签。
- 试跑 300 步后，caption 准确率还停在"猜最常见 token"的水平，或者 loss 出现 NaN。
- 按实测速度，8 卡跑 30k 步要超过 72 小时。
- 要完成任务就必须往只读目录写文件。

其他决定自己做，写进 PROGRESS.md。

## 12. 不在本任务范围内

- RoboTwin 版（`GOAL_robotwin.md`）。
- 论文里的其他基线：Direct Video Prefix、Vid2Robot-style、OSVI-WM-style、HOST、SeeTraceAct。
- LIBERO-Ego 的 30/10 划分、物体移位或互换的布局测试、训练时去掉一半指令的 CapPro 变体、只用 10 条视频的消融。
- 修改论文。

## 附：goal 文本

在 r5hcz 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cappro/GOAL.md 在本机把 CapPro（arXiv 2610.19746v3）搬到 LIBERO-Ego 上复现（不要执行 GOAL_robotwin.md）：M0 环境检查（8 卡空闲，从 contextflow_pi05/code 克隆到 cappro/code 并在 tag video_icl_m2 上开 cappro 分支，用 icl/openpi 加 CapPro 发布文件建 openpi 合并树，记下发布文件的 sha256，render_check 和 video_icl 一致）；M1 合并树一致性检查（关掉视频和 caption 的 CapPro Pi0 和上游 π0.5 在 float32 下 loss 相同，bf16 下写出实际差值），未训练的 CapPro 能算 loss、能采样，按 h1 在 S1 上跑通一次评测；M2 把 LIBERO-Ego 2000 条视频抽成 8 帧的支持视频库，写 36 个训练任务的阶段描述，用 embodied_icl 的子任务标签和 LeRobot 对应表算阶段边界并和夹爪事件核对；M3 写训练代码和单元测试，cappro_l36 试跑 300 步并测速；M4 用和 B0 相同的配方（batch 32、30k 步、cosine、不用 EMA）训练 cappro_l36 和不看视频的 pi05lora_l36；M5 按 video_icl 的协议评测 CapPro 的 h1–h6、训练任务的 h1、基线和重测 B0 的 p1；M6 写 cappro/outputs/report/REPORT.md，和 B0、B1、V-R、V-P 并排比较，McNemar 检验，列出第 9 节的差异。T2（去掉 caption 损失的模型、h7、离线 N̂）在 GPU 空出来后做。完成标准：第 10 节的 T1 里程碑全部通过验收，REPORT.md 逐条回答第 0 节的问题 1–5，每个数字都能追溯到结果文件。执行记录只写 cappro/PROGRESS.md。不改 CapPro 发布的文件，不往 conda_envs 装包，不往 contextflow_pi05、video_icl、embodied_icl、icl、shared、cappro/code_official 和其他项目目录写任何文件。遇到第 11 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
