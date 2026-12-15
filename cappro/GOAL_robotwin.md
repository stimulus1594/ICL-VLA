# 任务书：复现 CapPro（arXiv 2610.19746v3）：一条人类视频引导 π0.5 做没见过的任务，RoboTwin 2.0，在 r5hcz 上做

**暂缓（2026-12-02）：先做 LIBERO-Ego 版，见同目录的 `GOAL.md`。本文件只留作以后在 RoboTwin 上做时参考，现在不要按它执行。**

给 t-20261202200040-r5hcz 上的 goal 会话使用，写于 2026-12-02。训练和仿真评测都在本机做。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$CP=$ZW/cappro`（本任务的目录），`$SH=/high_perf_store3/users/fuhu/shared`。

## 0. 目标

论文：Qi Chen 等，*One-shot Human Video-Guided Adaptation for Vision-Language-Action Models*，arXiv 2610.19746v3（2026-11-29）。PDF 和抽出的文字在 `$CP/paper/`。

方法（论文第 3 节）是在预训练的 π0.5 上加两个模块：
- **人类视频表示**：
  - 均匀取 8 帧，用 π0.5 的 SigLIP 编码，GridS 每帧采 32 个 token，再加上帧进度 p = j/(N−1) 的正弦编码；
  - 4 个可学习的槽，和视频 token、池化后的当前机器人图像一起过 VLM，得到执行上下文 S_t；
  - 训练时用"阶段描述"（phase caption）的自回归损失监督 S_t，权重 0.1。
- **动作头**：action prefix = [机器人图像; 视频 token; tanh(γ)·S_t; 指令和状态]，γ 初值 0.1。

训练数据是 13 个 Source 任务：每个任务 50 条 clean 加 500 条 randomized 机器人轨迹，共 7,150 条；另有每个任务 10 条人类视频。用 LoRA 训练 100k 步。测试时覆盖 13 个 Source 任务和 26 个 Target 任务（A1 6 个、A2 10 个、B 10 个）。每次 rollout 给一条人类视频，不更新参数。

要回答的问题：
1. 用公开的模型代码、我们补写的训练代码和替代的人类视频，CapPro 在 Target 任务上是否明显高于不看视频的 Source-trained π0.5？各划分差多少？和论文比如何？论文的数字是 Target Avg 10.5 → 29.5，A1 34.6 → 45.0，A2 2.4 → 29.0，B 4.0 → 20.7。
2. 模型是否真的读了视频？同一个 CapPro checkpoint，在正确视频、错配视频、屏蔽视频三种条件下差多少？论文的错配视频是 Target Avg 8.0。
3. Source 任务上，CapPro 是否不低于基线？论文是 68.6 对 64.2。
4. （T2）时间信息的消融：只给首尾帧、打乱帧，论文都是 16.4；去掉 caption 损失重训，论文是 16.5。
5. 我们的数字和论文不同的地方，第 9 节的哪些差异可能解释？

**完成标准**：
- 第 10 节的 T1 里程碑全部通过验收。
- `$CP/outputs/report/REPORT.md` 逐条回答上面的问题，并附第 9 节的差异表。
- 每个数字都能追溯到 `$CP/outputs/` 下的文件。

## 1. 公开了什么、缺什么（2026-12-02 核对）

官方仓库 `https://github.com/chenqi20020226/cappro-project` 已克隆到 `$CP/code_official`。当前 commit 是 bcc8e62；推理代码在 0ba3dbe，2026-11-29 发布。这个目录只读，不要改。

| 内容 | 状态 | 本任务的做法 |
|---|---|---|
| 模型代码（GridS、进度编码、槽、caption 注意力掩码和损失、门控、action prefix） | 有，在 `cappro/src/openpi/models/pi0.py` 和 `pi0_config.py`。`compute_loss_with_metrics` 已经返回 action loss + 0.1 × caption loss | 原样使用 |
| 推理配置 `pi05_aloha_robotwin_cappro_lora` | 有，在 `cappro/src/openpi/training/config.py` 第 73–97 行 | 训练配置照它写 |
| RoboTwin 推理接口、`eval.sh`、`smoke_infer.py`、`scripts/check_eval_setup.py` | 有 | 评测时用 |
| 人类视频 | 只有一条：`cappro/support_bank/human/click_alarmclock/demo_clean/human_demo_000/ego/`，8×224×224×3 uint8，带 progress | 用 HumanGen 的生成视频替代（第 3 节） |
| checkpoint | 没有，README 只写了放在哪 | 自己训练 |
| 训练代码（数据管线、TrainConfig、优化器、train.py） | 没有，`src/openpi/training/` 下只有 `config.py` 和 `sharding.py` | 从 `$ZW/RoboTwin/policy/pi05` 的 openpi 拷贝，补写 CapPro 的数据管线 |
| 39 个任务的划分 | 没有。能确定的只有三条：place_fan 是 Source（图 3），place_phone_stand 是 Target-A2，hanging_mug 是 Target-B（图 4） | 用第 4 节的暂定划分 |
| 阶段描述、阶段边界的运动学规则 | 没有 | 自己写（第 5.3 节） |
| 10 个 batch 的评测驱动 | 没有。`eval.sh` 里的 `EVAL_SEED_LIST` 本地 RoboTwin 不支持 | 自己写 |

**论文给出的超参数**（表 2、第 4.2 节）：
- Ns = 8，S = 32，M = 4，λcap = 0.1，门控初值 0.1，H = 50；
- batch 128，峰值 LR 2.5e-5，AdamW，cosine 调度；
- LoRA 的 rank/alpha：VLM 16/16，动作专家 32/32；
- 训练 100k 步。

没写的有：warmup、最低 LR、EMA、SigLIP 是否冻结。

**论文的评测协议**（第 4.2 节）：
- 每个任务、每种场景（clean / randomized）跑 10 个 batch，每个 batch 100 次 rollout，各 batch 用同一组种子。
- 每个 batch 固定一对留出视频，clean 和 randomized 各一条。
- 汇总时先在 batch 内把每个任务的 clean 和 randomized 取平均，再算各划分的平均，最后报 10 个 batch 的均值 ± SD。
- 两个不看视频的 π0.5 评测时不给视频。

**论文的数字**（表 3、表 5）。Target Avg 是 26 个 Target 任务的平均，Overall 是 39 个任务的平均：

| 方法 | Source | A1 | A2 | B | Target Avg | Overall |
|---|---|---|---|---|---|---|
| π0.5（Source-trained） | 64.2 | 34.6 | 2.4 | 4.0 | 10.5 | 28.4 |
| CapPro | 68.6 | 45.0 | 29.0 | 20.7 | 29.5 | 42.5 |
| CapPro，错配视频 | 51.1 | 24.9 | 3.1 | 2.7 | 8.0 | 22.4 |
| CapPro，只给首尾帧 | 61.4 | 37.7 | 10.1 | 10.0 | 16.4 | 31.4 |
| CapPro，打乱帧 | 58.9 | 36.9 | 11.9 | 8.7 | 16.4 | 30.6 |
| CapPro，去掉 caption 损失（重训） | 69.5 | 40.9 | 8.6 | 9.8 | 16.5 | 34.2 |
| π0.5，39 个任务全监督 | 63.7 | 52.9 | 49.6 | 45.4 | 48.7 | 53.7 |

## 2. 规则

- **只读**：
  - `$ZW/RoboTwin`、`$ZW/Zero-WAM`、`$ZW/conda_envs`、`$CP/code_official`、`$SH`；
  - `$ZW` 下的其他项目目录：contextflow_pi05、video_icl、demo_swap、layout_test、relayout、icl、embodied_icl、cf_official、libero_latent、critic、necessity、outputs、paper_icml2027。
- 不往 `$ZW/conda_envs` 里装包。缺包时在 `$CP/envs/` 下建 `--system-site-packages` 的 overlay venv，用国内镜像安装，版本写进 PROGRESS.md。
- **公开的模型代码不改**，包括 `cappro/src/openpi/models/`、`policies/`、`shared/`、`transforms.py` 和 `pi_model.py`。
  - M0 记下这些文件的 sha256，M6 再核对一次。
  - 训练需要的改动放在新文件里，比如 TrainConfig、数据管线、权重加载时允许缺失的参数正则。
  - 如果不改模型代码就训不了，停下来问我。
- **工程约定**：
  - 代码写在 `$CP/code`，`git init`，按里程碑提交；git 命令一律用绝对路径。
  - 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。
  - 运行时设 `PYTHONDONTWRITEBYTECODE=1`。缓存和临时文件放 `$CP/.cache/`，HF_HOME、XDG_CACHE_HOME、TMPDIR 都指到这里。
- 执行记录只写 `$CP/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。
- 不编数字，报告里的每个数都从 `$CP/outputs/` 的文件算出来。不往任何文件里写 token 或密码。

## 3. 环境、数据和目录

**机器**：t-20261202200040-r5hcz，8×H20。M0 记下 `hostname`，确认 8 张卡空闲：每张显存占用低于 4 GB，没有别的计算进程。

**环境**（都已存在，只读）：
- **模型和训练**：`$ZW/conda_envs/openpi`。里面有 jax 0.5.3、flax 0.10.2、orbax-checkpoint 0.11.13、optax 0.2.8、lerobot 0.1.0、sentencepiece、augmax、websockets 14.2。CapPro 的 `requirements.txt` 写的是 jax 0.5.0，先用 0.5.3 跑 smoke，跑不通再建 overlay。
- **仿真客户端**：`$ZW/conda_envs/robotwin`。里面有 sapien 3.0.0b1、mplib 0.2.1、cuRobo 0.7.8、torch 2.4.1、websockets 15、msgpack。激活方式看 `$ZW/env.sh robotwin`，抄进 `$CP/env.sh`。
- **视频解码**：`$ZW/conda_envs/zero-wam`，里面有 diffusers 0.36.0。VAE 在 `$ZW/Zero-WAM/checkpoints/zero-wam-pretrain/vae`，是 AutoencoderKLWan，即 48 通道的 Wan2.2 VAE。

**RoboTwin**：
- `git clone $ZW/RoboTwin $CP/RoboTwin`（HEAD 2eeec32），再把 `assets`（16 GB）和 `envs/curobo` 软链接回 `$ZW/RoboTwin`。
- `$ZW/RoboTwin` 的工作区里，`envs/move_stapler_pad.py` 和 `envs/stamp_seal.py` 是 Zero-WAM 改过的成功判定。克隆出来的是上游版本，本任务用上游版本。M0 用 `git -C $CP/RoboTwin status` 确认。
- CapPro 代码按它的 README 放到 `$CP/RoboTwin/policy/cappro`，从 `$CP/code_official/cappro` 拷贝。
- **评测进程**：CapPro 的 `deploy_policy.py` 要和仿真跑在同一个 Python 进程里，但 robotwin 环境没有 jax。所以用服务端/客户端两个进程：模型服务跑在 openpi 环境，仿真跑在 robotwin 环境。可以选两种做法之一：
  - 用 RoboTwin 自带的 `script/policy_model_server.py` 和 `script/eval_policy_client.py`，通过 socket 传 JSON。注意服务端会 import `envs`，在 openpi 环境里可能因为缺 sapien 起不来。
  - 自己写 websocket 服务端，客户端用 `$ZW/RoboTwin/policy/pi05/packages/openpi-client` 里的 `websocket_client_policy.py` 和 `msgpack_numpy.py`。
  - 不管选哪种，都要通过 M1 的一致性检查。

**权重**：π0.5 base，在 `$SH/models/pi05_base`，包括 `params/` 和 `assets/`，共 12 GB。

**机器人数据**（RoboTwin 2.0 官方数据集）：
- 来源是 hf-mirror 上的 `TianxingChen/RoboTwin2.0`（dataset，sha 3dc3b798）。每个任务有两个包：`dataset/<task>/aloha-agilex_clean_50.zip` 和 `aloha-agilex_randomized_500.zip`，正好对应论文的 50 + 500。
- 大小：50 个任务合计 clean 23.8 GB、randomized 391.2 GB。第 4 节暂定的 13 个 Source 任务合计 4.8 + 85.7 GB。每个任务的大小在 `$CP/data/hf_robotwin2_sizes.json`。
- 下载照 `$ZW/scripts/download_assets.sh` 的做法：
  - 设 `HF_ENDPOINT=https://hf-mirror.com`、`HF_HUB_DISABLE_XET=1`；
  - CLI 用 `$ZW/conda_envs/zero-wam/bin/hf`，HF_HOME 指到 `$CP/.cache/huggingface`；
  - 在我的机器上测过，单连接约 0.94 MB/s，所以要并行下载。
- 本地已有 6 个任务的 LeRobot 版，在 `$SH/datasets/robotwin2_lerobot`：dump_bin_bigbin、move_can_pot、place_bread_basket、place_container_plate、press_stapler、rotate_qrcode。但它是 LeRobot v3.0、30 fps，openpi 环境里的 lerobot 0.1.0 读不了。要用它就得先转格式，否则统一重新下载 zip。
- 格式转换用 `$ZW/RoboTwin/policy/pi05` 里的 `scripts/process_data.py` 和 `examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py`，用法见 `process_data_pi0.sh` 和 `generate.sh`。

**人类视频（替代品）**：用 Zero-WAM 的 HumanGen RoboTwin 子集，由 Kling v3 生成，共 994 条，50 个任务每个 19–20 条。
- 存的是 Wan2.2 VAE 的 latent，路径是 `$ZW/Zero-WAM/data/HumanGen/human_latents/robotwin/run_robotwin_20260728_013720_robotwin_n1000/samples/<id>/generated_video_kling-v3.pth`。
  - `latent`：8960×48，bf16，即 16×20×28 个 latent；
  - `video_num_frames` 61，`video_height` 320，`video_width` 448，`fps` 12；
  - 另有 `frame_ids` 和 `text`。
- 配对和描述在 `$ZW/Zero-WAM/data/HumanGen/icl_configs/ICL_config_robotwin.json` 的 `samples` 里。每条有：
  - `human_video_path`；
  - `status_info.video_rel_path`，即生成这条视频所用的机器人 episode；
  - `human_dense_caption`，里面写了用哪只手。
- 每条视频都是拿一条 demo_clean 机器人 episode 的头部相机首帧，编辑后生成的。这些 episode 在 `$ZW/Zero-WAM/data/HumanGen/robotwin_data/<task>-demo_clean_collect_200-1000/`，每个任务 50 条。
- 和论文的人类视频不同：论文是真人在真实桌面上、用相似的物体录的第一人称视频（看 `$CP/code_official/cappro/support_bank` 里那一条）；这里是仿真场景加上生成的手。

**官方资料**：如果拿到了作者的划分、人类视频或 checkpoint，会放在 `$CP/data/official/`。

**目录**：
- 文件：`$CP/GOAL.md`（本文件）、`$CP/PROGRESS.md`；
- 目录：`paper/`、`code_official/`（只读）、`code/`（git）、`RoboTwin/`（克隆）、`envs/`、`data/{robotwin_raw,lerobot,support_bank,captions,splits}`、`checkpoints/`、`outputs/{eval,report,figures}`、`logs/`、`scripts/`、`tests/`、`.cache/`。

## 4. 任务划分

- 开始 M2 时，如果 `$CP/data/official/split.json` 存在，就用官方划分。
- 否则用下面的暂定划分，写进 `$CP/data/splits/provisional.json`，报告里所有结果都标注"暂定划分"。
- 如果 M2 开始之后才拿到官方划分，停下来问我。

暂定划分满足已知的三条：place_fan 在 Source，place_phone_stand 在 A2，hanging_mug 在 B。

| 划分 | 任务 |
|---|---|
| Source（13） | place_fan、place_container_plate、place_mouse_pad、place_a2b_left、move_can_pot、stack_blocks_two、stack_bowls_two、click_bell、shake_bottle、open_laptop、lift_pot、handover_block、pick_dual_bottles |
| Target-A1（6，Source 任务的近邻变体） | place_a2b_right（← place_a2b_left）、click_alarmclock（← click_bell）、shake_bottle_horizontally（← shake_bottle）、pick_diverse_bottles（← pick_dual_bottles）、handover_mic（← handover_block）、grab_roller（← lift_pot） |
| Target-A2（10，换物体、交互方式或功能） | place_phone_stand、place_object_stand、place_shoe、place_empty_cup、place_object_scale、move_stapler_pad、move_pillbottle_pad、press_stapler、open_microwave、turn_switch |
| Target-B（10，组合任务） | hanging_mug、stack_blocks_three、stack_bowls_three、blocks_ranking_rgb、blocks_ranking_size、place_dual_shoes、place_burger_fries、place_cans_plasticbox、place_can_basket、put_object_cabinet |
| 不用（11） | adjust_bottle、beat_block_hammer、dump_bin_bigbin、move_playingcard_away、place_bread_basket、place_bread_skillet、place_object_basket、put_bottles_dustbin、rotate_qrcode、scan_object、stamp_seal |

## 5. 数据（M2）

### 5.1 机器人数据

- 下载 13 个 Source 任务的 clean_50 和 randomized_500，转成 openpi 环境能读的 LeRobot 格式。
  - 帧率、三个相机（cam_high、cam_left_wrist、cam_right_wrist）、14 维关节状态和动作都保持原样。
  - 每个 episode 的指令照 RoboTwin pi05 的做法放进 task 字符串（`prompt_from_task=True`）。
- 核对：每个任务 550 条，共 7,150 条；记下总帧数和每条的平均长度。
- 归一化统计量：
  - 用 RoboTwin pi05 的 `scripts/compute_norm_stats.py`，在 13 个 Source 任务上计算，用分位数；
  - 计算前经过和训练相同的变换：`AlohaInputs(adapt_to_pi=False)`，以及掩码为 (6, −1, 6, −1) 的 `DeltaActions`；
  - asset_id 记为 `cappro_source13`。

### 5.2 人类视频库

- **解码**：把 994 个 latent 解成 61 帧、320×448 的 RGB。VAE 的加载和 latent 反归一化，先在 `$ZW/Zero-WAM` 仓库里找它自己的代码来用，不要自己猜 latents_mean / latents_std 怎么用。
- **解码检查**：
  - 每个任务抽 2 条做 8 帧缩略图，手要清楚，动作要连贯；
  - 把第 0 帧和对应机器人 episode 的 cam_high 第 0 帧比较，除去手的区域应该基本一致。给出每条的 PSNR，列出明显对不上的。
- **取帧**：j_i = round(linspace(0, N−1, 8))，progress = j_i/(N−1)，对应论文式 3。
- **缩放**到 224×224：公开代码里没有这一步，就用 openpi 的 `resize_with_pad`，和机器人图像的处理一致，记为差异。
- **存储**：按公开代码的目录格式写到 `$CP/data/support_bank/human/<task>/<demo_clean|demo_randomized>/<support_id>/ego/{frames.npy, meta.json}`。frames 是 (8, 224, 224, 3) 的 uint8，公开的 `SupportVideoBank.load` 要能直接读。
- **分配**（固定随机种子，写进 `$CP/data/support_bank/allocation.json`）：
  - Source 任务：10 条用于训练，其余 9–10 条用于评测；
  - Target 任务：19–20 条全部用于评测；
  - 评测视频两两配对，第 b 个 batch 用 (clean: eval[2b], randomized: eval[2b+1])；
  - HumanGen 没有 randomized 场景的人类视频，所以 randomized 用的也是同一个池子里的另一条，记为差异。

### 5.3 阶段描述和阶段边界（只做 Source 任务）

- 每个 Source 任务人工写 K_T 个阶段（2–4 个），写法照图 3。例如 place_fan 的三个阶段是 "Approach and grasp the fan"、"Move and rotate the fan"、"Place the fan"。
- 每条训练视频的描述要和这条视频本身一致，比如用的是哪只手。手从 `human_dense_caption` 里取（left / right / both），写进 `$CP/data/captions/<task>.json`。
- **阶段边界**：每条机器人 episode 用运动学规则，从 14 维关节轨迹算出来。例如夹爪（第 6、13 维）闭合算"抓住"，张开算"放下"。没有夹爪事件的任务（click_bell 这类）另定规则。规则写在 `$CP/code` 里。
- **检查**：
  - 每个任务抽 5 条，把边界处的帧拼成一张图，人看一遍；
  - 报告规则在每个任务上能找全所有边界的比例，要求 ≥ 95%，不够就改规则；
  - caption 经过 `tokenize_caption_teacher_forcing` 以后不超过 96 个 token。

## 6. 训练（M3、M4）

**代码**：
- 在 `$CP/code` 里写 TrainConfig 和数据管线。训练循环、优化器、checkpoint 照 `$ZW/RoboTwin/policy/pi05` 的 openpi。模型用公开的 `Pi0`，调用它自己的 `compute_loss`。
- **权重加载**：用 `CheckpointWeightLoader` 从 `$SH/models/pi05_base/params` 加载。它默认只允许缺 `.*lora.*` 这类参数，要把 CapPro 新增的参数也加进允许列表，即 `support_*`、`caption_query_tokens` 和 `caption_action_gate`。M3 打印一份清单，列出哪些参数从 base 加载、哪些是新初始化的。
- **冻结**：用模型配置自己的 `get_freeze_filter()`，它冻结 `.*llm.*` 里除 LoRA 以外的参数。SigLIP 不在这个过滤器里，照此保持可训练，记为假设。

**超参数**：
- 论文给的：batch 128，H = 50，Ns = 8，S = 32，M = 4，λcap = 0.1，门控初值 0.1，LoRA 16/32，AdamW，cosine，峰值 LR 2.5e-5。
- 论文没给的，用 RoboTwin openpi 的默认值，都记为假设：
  - warmup 1,000 步；
  - 最低 LR 2.5e-6，在最后一步降到；
  - AdamW b1 0.9、b2 0.95，weight decay 1e-10，梯度裁剪 1.0；
  - EMA 0.99（RoboTwin 的 LoRA 配置 `pi0_base_aloha_robotwin_lora` 没有关 EMA）；
  - 随机种子 42。

**样本**：
- 每个样本是一条 Source episode 的第 t 帧，加上之后 50 步的动作，在 7,150 条 episode 的所有帧上均匀抽取。
- 人类视频：从这个任务的 10 条训练视频里均匀抽一条。
- caption：看机器人进度 t/(T−1) 落在哪个阶段，就用这条视频该阶段的描述，用公开的 `tokenize_caption_teacher_forcing` 处理。`caption_hand_side_mask` 标出 left / right 的 token，只用于日志。
- 数据增强照 `preprocess_observation(train=True)`，只增强机器人图像。

**试跑（M3）**：
- 在 3 个 Source 任务（含 place_fan）上训 2,000 步，batch 32。要看到：
  - action loss 下降；
  - caption token 准确率明显高于"每次都猜最常见 token"的水平，而且在上升；
  - 门控 tanh(γ) 离开初值 0.0997；
  - 没有 NaN。
- 用这个 checkpoint 在 place_fan demo_clean 上跑 20 次 rollout，只要求全流程跑通。
- **测速**：测 8 卡、batch 128 时每步多少秒，估算 100k 步的耗时。我的粗估是每步 5 秒左右、100k 步约 6 天，以实测为准。

**正式训练（M4）**：
- **步数**：100k 步能在 72 小时内跑完就跑 100k；否则取 72 小时内能跑完的步数，但不少于 30k。cosine 在最后一步降到最低 LR，记为差异。每 5k 步存一个 checkpoint，全部保留。
- **CapPro**：配置名 `cappro_source13`。
- **基线 Source-trained π0.5**：配置名 `pi05_source13`。数据、变换、步数、batch、LR 都和 CapPro 相同，不给视频。模型是普通的 π0.5 LoRA：`use_support_context=False`、`use_caption_supervision=False`，LoRA 变体相同。
- 两个模型可以先后训，也可以各用 4 张卡同时训，按显存和速度自己决定。
- **T2**：去掉 caption 损失（λcap = 0，其余相同）重训一个。
- **T3**：39 个任务全监督的 π0.5 还要再下约 235 GB 数据，开始前先问我。

## 7. 评测（M5）

**协议**：
- 每个任务 × 每种场景（demo_clean、demo_randomized）用 RoboTwin `eval_policy.py` 的默认种子：seed 0 对应 st_seed 100000，test_num 100，专家解不出的种子跳过。
- 所有条件、所有 batch 用同一组种子。
- `instruction_type: unseen`，`ACTION_CHUNK_SIZE=50`，flow 采样 10 步（公开代码的默认值）。
- 每个 batch 用哪条视频，按第 5.2 节的分配。
- E2 不看视频，它的不同 batch 只差策略的采样噪声，所以每个 batch 换一个噪声种子。

**T1 条件**，按优先级排列：
1. E1：CapPro，正确视频；E2：Source-trained π0.5，不给视频。都跑 batch 0，覆盖 39 个任务。
2. E3：CapPro，错配视频，用同一划分里下一个任务的视频（在划分内循环移一位，固定不变）；E4：CapPro，屏蔽视频（`mask_support_video=true`）。都跑 batch 0。
3. E1、E2 的 batch 1。时间够就加到 batch 4，因为 Source 任务的评测视频最多够 5 个 batch。

**T2 条件**：
- E5，只给首尾帧：只保留第 0 帧和第 7 帧，其余帧 mask 掉，progress 不变；
- E6，打乱帧：用一个固定的排列打乱 8 帧，progress 保持原顺序；
- E7：去掉 caption 损失的模型，正确视频；
- E1、E2 在一半步数的 checkpoint 上各跑一遍。

**记录**：
- 每次 rollout 写一行 JSON，字段包括任务、场景、种子、batch、视频 id、条件、checkpoint、是否成功、步数、耗时。
- 写到 `$CP/outputs/eval/<条件>/<任务>/<场景>/batch<b>.jsonl`。

**吞吐**：M1 先测出单次 rollout 的耗时，再按实测安排每张卡跑几个仿真进程，写进 PROGRESS.md。

## 8. 统计和报告（M6）

- **汇总**和论文一致：在每个 batch 内，先把每个任务的 clean 和 randomized 取平均，再算 Source、A1、A2、B、Target Avg（26 个任务）和 Overall（39 个任务）的平均。多于一个 batch 时报均值 ± SD。
- **配对检验**：在相同的（任务、场景、种子）上比较 E1 对 E2、E1 对 E3、E1 对 E4，用双侧精确 McNemar 检验。成功率给 Wilson 95% 区间。
- 结果和第 1 节的论文表并排；附每个任务的结果表；每个划分挑 2 个失败的 rollout 存视频。
- 列出第 9 节的差异表，每条写上可能的影响方向。
- 逐条回答第 0 节的问题。

## 9. 和论文的差异（报告里必须列出）

| 项目 | 论文 | 本任务 |
|---|---|---|
| 人类视频 | 真人、真实物体、第一人称录制。每个 Source 任务训练用 5 clean + 5 randomized，每个任务评测用 10 + 10 | HumanGen 生成视频（仿真首帧加生成的手，61 帧、12 fps、320×448），全部来自 clean 场景。Source 任务训练 10 条、评测 9–10 条；Target 任务评测 19–20 条 |
| 任务划分 | 未公开 | 第 4 节的暂定划分（除非拿到官方的） |
| 阶段描述和边界 | 人工描述，按任务定的运动学规则，未公开 | 自己写 |
| 训练细节 | 没写 warmup、最低 LR、EMA、SigLIP 是否冻结 | 用 RoboTwin openpi 的默认值，SigLIP 可训练 |
| 训练步数 | 100k | 可能少于 100k（见第 6 节） |
| 视频缩放 | 没写 | resize_with_pad 到 224×224 |
| 评测 batch 数 | 10 | 1–5 |
| RoboTwin 版本 | 没写 | 2eeec32，上游成功判定 |

## 10. 里程碑和验收

- **M0 环境**（约 1 小时）：
  - 记下 hostname，确认 8 卡空闲；
  - 能连上 hf-mirror，记下并行下载的总速度；
  - 三个环境都能 import 需要的包；
  - RoboTwin 已克隆、软链接已建好、确认用的是上游成功判定，`script/test_render.py` 通过；
  - 公开模型代码的 sha256 记进 PROGRESS.md。
- **M1 推理和评测通路**（约半天）：
  - 用公开配置建一个未训练的 CapPro checkpoint：π0.5 base 加上随机初始化的 CapPro 模块，存成 Orbax 格式。norm_stats 先用 place_fan clean_50 算一份临时的。
  - `smoke_infer.py` 打印 `SMOKE_OK`。
  - 服务端/客户端一致性：用同一组观测和同一个噪声，进程内推理和走服务端得到的动作一致，最大绝对差 < 1e-5，记下实际值。
  - 在 place_fan demo_clean 上完整跑通 1 次 rollout（不要求成功），测出单次耗时。
- **M2 数据**（约 1 天，取决于下载速度）：第 5 节全部完成，各项检查通过，数字写进 PROGRESS.md。
- **M3 训练代码和试跑**（约半天）：第 6 节的试跑条件全部满足，测完速度，定下正式训练的步数。
- **M4 正式训练**（2–3 天）：E1、E2 用的两个模型训完，loss 曲线存成 PNG。
- **M5 评测**（1–2 天）：第 7 节 T1 条件里的第 1、2 项全部完成，结果文件齐全，用脚本核对各条件之间的种子一致。
- **M6 报告**：REPORT.md 按第 8 节写完，模型代码的 sha256 和 M0 记录的一致。
- T2 和 T3 在 M6 之后做，做完补进报告。

## 11. 什么时候停下来问我

- 连不上 hf-mirror，或者并行下载的总速度低于 2 MB/s。这种情况我可以在别的机器上下载。
- GPU 被别的任务占着。
- 不改公开的模型代码就训不了。
- 试跑 2,000 步后，caption 准确率还停在"猜最常见 token"的水平，或者 loss 出现 NaN。
- 按实测速度，72 小时跑不到 30k 步。
- 开始 T3 之前。
- M2 开始之后才拿到官方的划分、人类视频或 checkpoint（会放在 `$CP/data/official/`）。

其他决定自己做，写进 PROGRESS.md。

## 12. 不在本任务范围内

- 其他方法的基线：Direct Video Prefix、Vid2Robot-style、OSVI-WM-style、HOST、SeeTraceAct。
- 真机实验、用 VLM 生成文本的消融，以及除"去掉 caption 损失"以外需要重训的消融。
- 修改论文。

## 附：goal 文本

在 r5hcz 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cappro/GOAL.md 在本机复现 CapPro（arXiv 2610.19746v3）：M0 环境检查（8 卡空闲，hf-mirror 并行下载速度，openpi / robotwin / zero-wam 三个环境，把 RoboTwin 克隆到 cappro/RoboTwin 并软链接 assets 和 envs/curobo，用上游成功判定，记下公开模型代码的 sha256）；M1 用公开代码建一个未训练的 CapPro checkpoint，smoke_infer 通过，服务端/客户端动作一致，在 RoboTwin 上跑通一次 rollout 并测出耗时；M2 按第 4 节的划分（有 data/official/split.json 就用官方的）下载并转换 13 个 Source 任务的 50 clean + 500 randomized 数据，算归一化统计量，把 HumanGen 的 994 个视频 latent 解码成 8 帧的支持视频库，写阶段描述和阶段边界规则并检查；M3 写训练代码，试跑 2000 步，测速并定下步数；M4 训练 CapPro 和不看视频的 Source-trained π0.5；M5 按第 7 节评测 E1–E4；M6 写 cappro/outputs/report/REPORT.md，和论文表 3、表 5 并排，列出第 9 节的差异。完成标准：第 10 节的 T1 里程碑全部通过验收，REPORT.md 逐条回答第 0 节的问题，每个数字都能追溯到 cappro/outputs/ 下的文件。执行记录只写 cappro/PROGRESS.md。不改公开的模型代码，不往 conda_envs 装包，不往 RoboTwin、Zero-WAM、shared、cappro/code_official 和其他项目目录写任何文件。遇到第 11 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
