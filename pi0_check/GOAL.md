# 任务书：只给指令时，论文的 π0 为什么在留出的 Object 任务上远高于我们的 B0（π0.5）——两台机器各训两个 π0

2026-12-04 写，给两个 goal 会话使用：
- **A**：t-20261202200040-r5hcz（下称 r5hcz），用官方代码训 A32、A40（第 3 节）。
- **B**：t-20261203020019-p5wsv（下称 p5wsv），用我们的代码训 B36、B32（第 4 节），最后写合并报告。
- 两个会话互不等待。只有 B 的最后一步（M5 合并报告）要等 A 写出 `DONE_A.json`。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$PC=$ZW/pi0_check`（本任务）。`$PA=$PC/A` 只归 A 写；`$PB=$PC/B` 和 `$PC/report/` 只归 B 写。
- `$CF=$ZW/contextflow_pi05`（B0 的代码、数据、检查点），`$CO=$ZW/cf_official`（官方代码、服务端环境、客户端外挂），`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`。

## 0. 目标

只给指令时，论文的 π0 在 4 个留出任务上比 B0 高很多，差距几乎全在 Object 上（成功次数，每个任务 50 次）：

| 模型 | S1 | S2 | O1 | O2 | Spatial | Object | 合计 |
|---|---|---|---|---|---|---|---|
| 论文 π0（只在训练任务上微调） | 26 | 0 | 23 | 40 | 26/100 | 63/100 | 89/200 |
| B0（π0.5，36 个训练任务），relayout 协议 | 9 | 14 | 0 | 4 | 23/100 | 4/100 | 27/200 |
| B0，contextflow_pi05 协议 | 9 | 9 | 0 | 2 | 18/100 | 2/100 | 20/200 |
| B0-strict（35 个训练任务） | 6 | 11 | 11 | 0 | 17/100 | 11/100 | 28/200 |

来源：论文的百分比（52 / 0 / 46 / 80%，`$CF/GOAL.md` 第 49 行）乘 50；B0 relayout 协议 `$RL/outputs/eval/b0h/none/<suite>/task_XX.json`；另外两行 `$CF/outputs/report/REPORT.md` 第 4、6 节。

B0 不是没训好：4 个训练任务的门槛检查是 191/200。它在 O1 上 50/50 次去抓奶油奶酪，在 O2 上 46/50 次第一次合夹爪时离牛奶最近（`$ZW/reports/b0_heldout_20261204/REPORT.md`）。它去的是训练里当过目标的物体或点位，没有按指令里的物体名去找。

论文的 π0 和 B0 之间至少差四样东西：
1. **底座**：π0 对 π0.5，结构和预训练权重都不同（第 1.4 节）。
2. **代码和数据管线**：官方的 openpi fork 对我们的 contextflow_pi05。
3. **训练任务**：官方去掉 8 个任务，剩 32 个；B0 只去掉 4 个留出任务，用 36 个。
4. **配方**：论文 S1.2 写的是 30k 步、不用 EMA。官方代码里去掉留出任务的 `pi0_libero_heldout` 是 20k 步、EMA 0.99；唯一 30k 步的 π0 配置 `pi0_libero_without_delta` 不去掉任何任务。论文的数是用哪个配置训出来的，代码里看不出来。

本任务训 4 个 π0，都用论文 S1.2 的配方（第 1.1 节）：

| 模型 | 机器和卡 | 代码 | 训练任务 |
|---|---|---|---|
| A32 | r5hcz，GPU 0–3 | 官方 | 32 个：去掉官方的 8 个留出任务（1350 条示范，223,060 帧） |
| A40 | r5hcz，GPU 4–7 | 官方 | 全部 40 个，包括 4 个留出任务（1693 条，273,465 帧） |
| B36 | p5wsv，GPU 0–3 | 我们 | 36 个：B0 的 text 划分（1516 条，251,068 帧） |
| B32 | p5wsv，GPU 4–7 | 我们 | 和 A32 相同的 32 个任务 |

要回答的问题（都以 Object 两个任务 O1 + O2 的 100 次为主；判定规则在第 6 节，评测之前定好）：
1. A32 能复现论文 π0 的数吗？
2. 底座：B36 比 B0 高吗？两者的代码、数据、训练任务、配方都相同，只差底座。
3. 代码：A32 和 B32 一样吗？两者用的是同一批示范。
4. 训练任务：B32 和 B36 一样吗？
5. 参照：训练里见过留出任务的 A40，在这套评测里有多少？
6. 去向：4 个 π0 在 O1、O2 上第一次合夹爪时离哪个物体最近？把指令换成"拿黄油"或者不给指令，去向变不变？B0 呢？
7. 结论：B0 和论文 π0 的差距主要来自哪一样？

**完成标准**：
- 第 8 节各自的里程碑全部通过验收；
- A 写 `$PA/outputs/report/REPORT_A.md`；B 写 `$PB/outputs/report/REPORT_B.md`，再写合并报告 `$PC/report/REPORT.md` 和图片内嵌的 `REPORT_inline.md`，逐条回答上面 7 个问题；
- 报告都由脚本生成，每个数字都能追溯到 `$PA/outputs/`、`$PB/outputs/` 下的文件，或者第 1 节列出的已有结果文件。

## 1. 背景（已核实）

### 1.1 论文的 π0 基线和本任务的配方

- 论文 arXiv:2609.06852 附录 S1.2：π0 基线从 pi0_base 出发，30K 次迭代，batch 32，不用 LoRA，不用 EMA，不加额外的 delta 变换（`$CF/GOAL.md` 第 56 行照此写过）。
- 官方代码 `$CO/code_official`（提交 c6dee89）的 `src/openpi/training/config_libero.py`：
  - `LIBERO_UNSEEN_TASKS`（第 6 行）：8 个任务，每个套件 2 个。它们的 LeRobot `task_index` 是 1、5（libero_10），10、17（libero_goal），25、28（O1、O2），35、36（S1、S2）。
  - `pi0_libero_heldout`（第 399 行起）：`Pi0Config()`；`LeRobotLiberoDataConfig(local_files_only=True, prompt_from_task=True, use_delta_joint_actions=False, remove_task_list=LIBERO_UNSEEN_TASKS, episode_json_path=DEFAULT_LIBERO_EPISODE_JSON)`；pi0_base；20k 步；`num_workers=16`；EMA 用默认的 0.99。
  - `pi0_libero_without_delta`（第 365 行起）：同样的模型和数据变换，但不去掉任务，`local_files_only=False`，30k 步，EMA 0.99。
  - `TrainConfig` 的默认值（`config.py` 第 369–424 行）：`CosineDecaySchedule`（warmup 1000，峰值 2.5e-5，30k 步降到 2.5e-6；`optimizer.py` 第 15–21 行），AdamW（b1 0.9，b2 0.95，梯度裁剪 1.0），seed 42，batch 32，`save_interval` 5000，`keep_period` 5000，`fsdp_devices` 1。
- **本任务 4 个模型的共同配方**：从 pi0_base 出发，30k 步，全局 batch 32，全量微调（包括 SigLIP），不用 EMA，上面的学习率和 AdamW，seed 42。这也就是 B0 的配方（第 1.2 节），只是底座换成 π0。

### 1.2 B0

- 配置 `b0`（`$CF/code/contextflow/config.py` 第 89、102–105 行）：`ContextFlowConfig(use_demo=False, action_expert_variant="gemma_300m", freeze_siglip=False)`；从 `shared/models/pi05_base/params` 出发；30k 步，batch 32；cosine 1000 / 2.5e-5 / 30k / 2.5e-6；AdamW（openpi 默认）；无 EMA；seed 42；text 划分 36 个任务。
- 数据：`$CF/data/libero4`，是 LeRobot 的 1693 条示范预先转换成的 224×224 版本。分位数归一化，统计量 `$CF/data/norm_stats.json` 按 36 个训练任务的绝对动作算。loss 只算前 7 维（`loss_dims=7`）。图像增强用 openpi 的默认做法。
- 训练用的是 `$CF/code` 的提交 06bbdbc（11-26 05:12 提交，`logs/train_b0.log` 05:28 开始）。之后的提交加了别的配置和选项，B 要核对 b0 的路径没有变（第 4.1 节）。
- 速度：8 卡 1.0 s/步，共 8.9 小时；B0-strict 用 4 卡，2.0 s/步，16.5 小时（`$CF/outputs/report/train_logs.json`）。
- 检查点：`$CF/outputs/checkpoints/b0/run/{10000,20000,29999}`，每个约 31 GB。
- 已有评测：
  - 留出任务，relayout 协议：`$RL/outputs/eval/b0h/none/<suite>/task_XX.json` 和 `.layout.json`；
  - 训练任务门槛：`$CF/outputs/report/REPORT.md` 第 6 节，TS1 50、TS2 47、TO1 48、TO2 46（/50），合计 191/200。TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9（橙汁），TO2 = libero_object 4（番茄酱瓶）。

### 1.3 评测协议（relayout 的 b0h，`$RL/scripts/eval_cell.sh`）

- 命令：`python -m layout_eval --perturb none --policy contextflow --config b0 --checkpoint <ckpt> --suite <suite> --task_ids <id> --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --out_dir <dir>`。
- `layout_eval` 来自 layout_test 的 tag `layout_m1`，自带纹理颜色修正（`eicl.cf_colorspace_eval`）。每次试验在 `task_XX.layout.json` 里记一条：物体落稳后的位置 `pos_settled`，第一次合夹爪 `first_close`（含 `dist_objects_now`），`lifted`、`max_lift`，每个物体有没有进篮子 `goal_predicates`。
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID` 和 `CUDA_VISIBLE_DEVICES` 相同。
- 留出任务：S1 = libero_spatial 3，S2 = libero_spatial 8，O1 = libero_object 7（牛奶），O2 = libero_object 5（番茄酱罐）。
- 官方服务端加我们的客户端，以前在 ContextFlow run1 上和官方客户端对过：官方客户端 149/200，我们的客户端 153/200，都开颜色修正（`$CO/outputs/report/REPORT.md` 第 2 节）。

### 1.4 两套代码的已知差别

| 项目 | 官方（A32、A40） | 我们（B0；B36、B32 只把底座换成 π0） |
|---|---|---|
| 数据 | LeRobot `physical-intelligence/libero` 的 256×256 图像，数据变换里 `ResizeImages(224, 224)` | 预先转换的 224×224（`$CF/data/libero4`） |
| 归一化 | π0 默认的 z-score。`scripts/compute_norm_stats.py` 默认 `use_delta_joint_actions=True`：统计量按 delta 动作算，训练时却不用 delta。官方 ContextFlow_run1 的统计量就是这样，`actions` 第 4 维均值 −2.972，正好是 `state` 第 4 维均值的相反数 | 分位数（q01、q99），按绝对动作算 |
| 状态 | 连续，进动作专家 | B0：离散成文字放进前缀；B36、B32：连续，进动作专家 |
| 提示词 | 最长 48 个 token | B0：π0.5 格式（含状态），最长 128；B36、B32：π0 格式，最长 48 |
| loss | 32 维，补零的维也算 | 前 7 维 |

B36、B32 保留我们这一侧的数据、归一化和 loss。所以 B36 对 B0 只差底座；A32 对 B32 的差别是这张表里"数据""归一化""loss"三行，以及代码本身。

## 2. 规则（两个会话都要遵守）

- **只写自己的目录**：A 只写 `$PA`；B 只写 `$PB` 和 `$PC/report/`。不写对方的目录，不改本文件。
- **只读**：`$CF`（代码、数据、检查点）、`$CO`（包括 `code_official`、`tools/fallback_env`、`checkpoints`、`.cache`）、`$RL`、`$LT`、`$ZW/cappro`、`$ZW/latent_e51`、`$ZW/libero_latent`、`$ZW/demo_swap`、`$ZW/embodied_icl`、`$ZW/icl`、`$ZW/reports`、`$ZW/paper_icml2027`、`/high_perf_store3/users/fuhu/shared`、`/high_perf_store3/users/fuhu/.cache`（pi0_base 和 LeRobot 数据集都在这里）。
  - 不往这些地方写任何文件，包括 `__pycache__`、锁文件、数据集缓存和 git 元数据。只读的仓库用 `git --no-optional-locks` 查。
  - 要用别人的代码，就 `git clone` 到自己的目录。
- **不改官方代码**。新配置、训练入口、统计量脚本、服务端都写成自己目录下的外挂模块，用 `dataclasses.replace` 从官方配置派生。
- **不装包**到 `$ZW/conda_envs` 和 `$CO/tools/fallback_env`。缺包时在自己目录的 `envs/` 下建 `--system-site-packages` 的 overlay venv，版本写进 PROGRESS.md。
- **缓存和临时文件**放在自己目录的 `.cache/` 下：`TMPDIR`、`XDG_CACHE_HOME`、`HF_DATASETS_CACHE`、JAX 编译缓存（按主机分目录）。根目录的 `/tmp` 很小。
- **不按测试结果调参**：配方、检查点（第 10000、20000、29999 步）、评测条件、判定规则都在本文件里定好。留出任务只用来评测。看到结果以后只修 bug，修过的写进报告。
- 工程约定：git 命令用绝对路径；后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；运行时设 `PYTHONDONTWRITEBYTECODE=1`；凭据不写进文件和日志。
- 执行记录：A 写 `$PA/PROGRESS.md`，B 写 `$PB/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. A：官方代码（r5hcz）

### 3.1 目录和代码

- `$PA` 用 `git init` 建成仓库，跟踪 `lib/`、`scripts/`、`tests/` 和环境脚本。`.gitignore` 排除 `cfo/`、`code_cf/`、`layout_lib/`、`assets/`、`checkpoints/`、`envs/`、`outputs/`、`logs/`、`.cache/`、`PROGRESS.md`。
- 只读克隆（detached HEAD）：
  - `git clone $CO $PA/cfo`，切到 tag `official_m1`（176de5b）。用来参考和复制客户端外挂 `lib/official_client.py`、`lib/official_eval.py`、`lib/m2a_client.py`，以及 `env_*.sh`、`scripts/eval_cell.sh`、`scripts/run_cells.sh`。
  - `git clone $CF/code $PA/code_cf`，切到 `demo_swap_m1`：提供 `libero_icl.eval_libero`。
  - `git clone $LT $PA/layout_lib`，切到 `layout_m1`：提供 `layout_eval`。
- 官方代码直接用 `$CO/code_official`，只读，`PYTHONPATH` 指过去。

### 3.2 训练环境

照 `$CO/env_server.sh` 写 `$PA/env_train.sh`，只改两处：
- 缓存全部指向 `$PA/.cache/`：`TMPDIR`、`XDG_CACHE_HOME`、`HF_DATASETS_CACHE`、`JAX_COMPILATION_CACHE_DIR=$PA/.cache/jax/<hostname>`；
- 不设 `JAX_DEFAULT_MATMUL_PRECISION`（训练用官方默认）；设 `WANDB_MODE=disabled`。

其余照旧：
- Python 用 `$CO/tools/fallback_env/bin/python`（overlay venv，带 lerobot @ 6674e368），只用不改；
- `PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src:$PA/lib`；
- `OPENPI_DATA_HOME=$ZW/icl/.cache/openpi`（里面有分词器）；
- **`LEROBOT_HOME` 不设**：这个版本的 lerobot 看到它会报错；不设时只读 `~/.cache/huggingface/lerobot`（指向 shared 的数据集）。`HF_HUB_OFFLINE=1`，`HF_DATASETS_OFFLINE=1`。
- M1 和 M2 都要检查：`~/.cache/huggingface/lerobot/physical-intelligence/libero` 下的 `meta/`、`data/` 没有新文件，也没有被改过（`find -newermt`）。

### 3.3 配置（`$PA/lib/pc_configs.py`）

从官方的 `pi0_libero_without_delta` 用 `dataclasses.replace` 派生两个配置：

| 字段 | A40（`pc_a40`） | A32（`pc_a32`） |
|---|---|---|
| `data` | `local_files_only=True` | 同左，再加 `remove_task_list=LIBERO_UNSEEN_TASKS`，`episode_json_path` 设成 LeRobot `meta/episodes.jsonl` 的绝对路径 |
| `ema_decay` | `None` | `None` |
| `weight_loader` | `CheckpointWeightLoader("/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params")` | 同左 |
| 其他 | `num_workers=16`，`keep_period=10000`，`wandb_enabled=False`，`assets_base_dir=$PA/assets`，`checkpoint_base_dir=$PA/checkpoints`，`exp_name="run"` | 同左 |

- 两个配置只差训练任务。步数（30k）、batch、学习率、优化器、seed 都用官方默认，不改。
- pi0_base 用本地路径：`maybe_download` 遇到本地路径直接返回，不碰缓存目录。不要用 `s3://` 地址，它会走 `OPENPI_DATA_HOME` 下的缓存和过期检查。
- 和 `pi0_libero_heldout` 的差别（20k 步、EMA 0.99）写进报告。
- 单元测试（CPU）：
  - `pc_a32` 的 `train_episode` 是 1350 条，正好是 `meta/tasks.jsonl` 里 `task_index` 不在 {1, 5, 10, 17, 25, 28, 35, 36} 的那些任务的示范；`pc_a40` 的是 None（1693 条全用）；
  - 除上表的字段以外，两个派生配置和 `pi0_libero_without_delta` 逐字段相同。

### 3.4 归一化统计量

- 结果要等于用默认参数（`use_delta_joint_actions=True`）跑 `scripts/compute_norm_stats.py --config-name <配置>` 的输出，写到 `$PA/assets/<配置>/physical-intelligence/libero/norm_stats.json`。
  - 官方脚本只认注册过的配置名。派生配置要在外挂脚本里调用它的 `create_dataset` 和后面的统计代码。
  - 老路径要解码全部图像，很慢。官方的 `openpi.training.libero_norm_stats` 是只读数值列的快速路径，说明里写了结果和老路径相同。可以用它，但先在一个小的示范子集上核对两条路径的输出逐位相同。
- 检查：A32 的统计量和 `$CO/checkpoints/ContextFlow/ContextFlow_run1/19999/assets/physical-intelligence/libero/norm_stats.json` 逐项比（两者的训练任务相同），记下最大差。差得多不算错，记下来，报告里说明。
- 不改用绝对动作的统计量。论文作者的流程看起来就是这样（第 1.4 节），A 要照着它复现。

### 3.5 训练

- A32 用 GPU 0–3，A40 用 GPU 4–7，同时跑，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`。入口 `$PA/scripts/train.sh <配置>`，里面调用官方 `scripts/train.py` 的 `main(config)`。
- HF datasets 的 arrow 缓存第一次生成时，只让一个进程生成。生成完再同时启动两个训练。
- 先各跑 200 步测速（`exp_name=speed`；官方训练循环在最后一步会保存，第 3.6 节的冒烟测试用这个检查点，测完再删掉这个目录），记下 s/步和显存。按 B0-strict 的 2.0 s/步估计，30k 步约 17 小时；官方的数据读取可能更慢，估计 17–25 小时。
  - 如果同时跑的预计总时长超过 30 小时，而先后各用 8 卡跑更快，就改成先后跑，记下原因。全局 batch 不变。
- 每 1000 步看一次 loss，写进 PROGRESS.md。loss 变成 NaN 或者明显发散，就停下来问我。
- 保存第 10000、20000 步和最后的 29999 步。

### 3.6 评测：服务端和客户端

- **服务端** `$PA/lib/pc_serve.py`：用派生配置对象和检查点目录调用官方的 `policy_config.create_trained_policy(config, ckpt_dir)`，再用官方的 `WebsocketPolicyServer` 起服务。官方 `serve_policy.py` 对非上下文模型就是这样做的：参数按 bf16 加载，没有 float32 选项。
  - 启动时把官方代码的提交号、配置名、检查点路径和相关环境变量写进日志。
  - 环境照 `$CO/env_server.sh`，缓存改到 `$PA/.cache/`。
- **客户端** `$PA/lib/pc_client.py` 和入口 `$PA/lib/pc_eval.py`：从 `$PA/cfo/lib/official_client.py`、`official_eval.py` 复制再改，写明来源版本。
  - 请求只发 `observation/image`、`observation/wrist_image`、`observation/state`、`prompt`，和官方 `examples/libero/main.py` 相同。不发 `task_index`、`split`、`demo_parts`。
  - 加 `--instruction <true|butter|empty>`（第 5 节）。
  - 评测循环用 `libero_icl.eval_libero.run_task`，扰动用 `layout_eval --perturb none`。结果文件和 b0h 同格式（`task_XX.json` 加 `task_XX.layout.json`），里面写明模型、步数、指令条件、端口和版本。
- 单元测试：同一个真实的仿真观测，`pc_client` 发出的图像和状态和官方 `main.py` 会发出的逐位相同；`--instruction butter` 或 `empty` 时只有 `prompt` 不同。
- 冒烟测试（M1）：用测速那次训练最后保存的第 199 步检查点，O2 跑 2 次，确认结果文件和录像都写出来了。实测每对服务端加客户端的显存和每次试验的耗时，定下每张卡放几对（最多 3 对）。
- **官方客户端**（只测 A32 的第 29999 步）：在我们的环境里用 `runpy` 跑 `code_official/examples/libero/main.py`，先打颜色修正补丁，做法照 `$PA/cfo/lib/m2a_client.py`。
  - libero_spatial、libero_object 各一遍，每个套件 10 个任务 × 50 次。官方客户端不能只挑部分任务，顺便得到 16 个训练任务的数。
  - 结果和录像的路径都指到 `$PA/outputs/` 下。

## 4. B：我们的代码（p5wsv）

### 4.1 目录和代码

- `$PB` 用 `git init` 建成仓库，跟踪 `scripts/`、`tests/`、`lib/`、`data/splits.json` 和环境脚本。`.gitignore` 排除 `code/`、`layout_lib/`、`outputs/`、`logs/`、`.cache/`、`envs/`、`PROGRESS.md`。
- 模型代码：
  - `git clone $CF/code $PB/code`；`git -C $PB/code remote set-url --push origin DISABLED_no_push`；`git -C $PB/code checkout -b pi0_check ce84a63`（`contextflow` 分支的 HEAD）。所有改动只在这个分支上。
  - 先读 `git diff 06bbdbc ce84a63 -- contextflow/{config,data,model,train,policy}.py`，确认 b0 的训练和推理路径没有变（新加的选项默认关闭），写进 PROGRESS.md。
- `git clone $LT $PB/layout_lib`，切到 `layout_m1`，只读使用。
- 环境 `$PB/env.sh` 照 `$RL/env.sh` 抄：
  - `PYTHONPATH` 换成 `$PB/code`、我们的 openpi（`$ZW/icl/openpi` 的 `src` 和 `packages/openpi-client/src`）、shared 的 LIBERO、`$PB/layout_lib/lib`、`$ZW/embodied_icl`；
  - `CF_ROOT` 仍指 `$CF`，只用来读数据、统计量和 B0 检查点；输出根目录指 `$PB`；缓存放 `$PB/.cache/`；
  - 改完用 `grep` 确认，代码里所有写文件的默认路径（检查点、日志、评测结果）都在 `$PB` 下，没有一处会写进 `$CF`。

### 4.2 π0 路径（M1）

在 `ContextFlowConfig` 里允许 `pi05=False`（只在 `use_demo=False` 时），行为和 openpi 的 π0 相同：
- 状态：连续，补零到 `action_dim`，经 `state_proj` 变成动作专家的一个 token（openpi π0 的 `embed_suffix`），不放进提示词。
- 时间：`action_time_mlp_in/out`，和动作 token 拼起来再过 MLP（π0 的做法），不用 adaRMS。
- 提示词：openpi π0 的格式（`PaligemmaTokenizer.tokenize(prompt)`，不带状态），`max_token_len=48`。
- 初始化：`/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params`（本地路径）。
- 其他全部照 B0：数据、分位数归一化（`$CF/data/norm_stats.json`）、`loss_dims=7`、`action_horizon=50`、`gemma_300m` 动作专家、SigLIP 也训练、图像增强、训练循环。

做法自己定（例如在 `ContextFlow` 里加 π0 分支，或者包一层 openpi 的 `pi0.Pi0`），但要通过下面的测试（CPU，`dummy` 变体）：
- **等价**：同样的参数、输入、噪声和时间，B 的 π0 路径和 openpi 的 `pi0.Pi0(Pi0Config(pi05=False, …))` 的 `compute_loss`（前 7 维）和 `sample_actions` 一致，float32 下最大差 < 1e-5。
- **分词**：40 个 LIBERO 任务的指令，分出的 token 和 openpi π0 的 `TokenizePrompt` 相同。
- **加载 pi0_base**（CPU 上加载真实权重）：pi0_base 的每个参数都用上了，模型里没有随机初始化的参数。列出两边参数名和形状的差别，应为空。
- **B0 不变**：`b0` 配置的模型、输入和 loss，和改动前的提交逐位相同。
- **推理**：`--policy contextflow --config pc_b36` 能加载检查点，推理时构造的输入和训练时相同（照现有 b0 测试的做法）。
- 能做的话再加一条：同样的参数放进官方 fork 的 `pi0.Pi0`（`$CO/code_official/src`，另起一个进程），`sample_actions` 也一致。做不了就记下原因，不算失败。

### 4.3 配置

- `pc_b36`：B0 的配方加第 4.2 节的 π0 路径，text 划分（36 个任务）。
- `pc_b32`：同上，训练任务是 32 个，即 text 划分再去掉 `task_index` 1、5、10、17。
  - 划分写在 `$PB/data/splits.json`：复制 `$CF/data/splits.json`，加一项 `official32_train_task_indices`。代码从这里读，不往 `$CF/data` 写。
  - 核对：这 32 个任务的指令和官方 `LIBERO_UNSEEN_TASKS` 去掉后剩下的逐字相同，共 1350 条示范、223,060 帧。
- 两个配置都用 `$CF/data/norm_stats.json`（36 个任务的统计量），不重算，报告里写明。
- 检查点写 `$PB/outputs/checkpoints/<配置>/run/`，保留第 10000、20000、29999 步（B0 的 `save_interval=2000`、`keep_period=10000` 就是这样）。

### 4.4 训练

- B36 用 GPU 0–3，B32 用 GPU 4–7，同时跑，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`。先各跑 200 步测速。按 B0-strict 4 卡 2.0 s/步估计，30k 步约 17 小时。
- 第 0 步核对：同一批数据上，B36 的 loss 和 openpi π0 用同样参数算出的 loss 相同（在真实权重上复核一次第 4.2 节的等价测试）。
- 每 1000 步看一次 loss，写进 PROGRESS.md。NaN 或者发散就停下来问我。

### 4.5 评测

- 照 `$RL/scripts/eval_cell.sh` 里 b0h 那一行写 `$PB/scripts/eval_cell.sh`：`python -m layout_eval --perturb none --policy contextflow --config <配置> --checkpoint <ckpt> …`，其余参数和 b0h 相同。
- 在 `$PB/code` 里加 `--instruction <true|butter|empty>`：`empty` 等于现有的 `--no_prompt 1`；`butter` 把指令换成第 5 节那句。结果文件里记下实际用的指令。
- **协议复核**（M1，B0 第 29999 步）：重跑 b0h 的 S2 和 O2 两个格子，和 `$RL/outputs/eval/b0h/none/` 的同一格逐次比较成败、步数和 `first_close`。成功次数差超过 8 次就查原因。

### 4.6 B0 的小检查（M1 期间 GPU 空闲时做）

- B0 第 10000、20000 步：4 个留出任务，`true` 指令。
- B0 第 29999 步：O1、O2 的 `butter` 和 `empty`。
- 这些用现有的 `--config b0`，只依赖 `--instruction` 这一处改动，可以在写 π0 路径之前先做。

## 5. 评测格子

协议照第 1.3 节：每格 50 次，初始状态 0–49，seed 7，每 5 步重新规划，颜色修正，逐次记录。指令条件：
- `true`：任务自己的指令。
- `butter`：`pick up the butter and place it in the basket`。这是 libero_object 6 的指令（LeRobot `task_index` 27），在所有划分里都是训练任务。O1、O2 的场景里都有黄油，而且都不在目标常待的 A、B 两个点位上：O1 里在 (0.096, −0.196)，O2 里在 (−0.146, 0.063)（b0h 的 `pos_before`）。
- `empty`：空指令。

| 模型 | 检查点 | `true`：S1 S2 O1 O2 | `true`：TS1 TS2 TO1 TO2 | `butter`、`empty`：O1 O2 | 次数 |
|---|---|---|---|---|---|
| A32、A40、B36、B32，各自 | 29999 | 200 | 200 | 200 | 600 |
| 同上 | 10000、20000 | 各 200 | — | — | 400 |
| B0（B 做） | 10000、20000 | 各 200 | — | — | 400 |
| B0（B 做） | 29999 | 已有（b0h） | 已有（`$CF` 报告第 6 节） | 200 | 200 |
| A32 官方客户端（A 做） | 29999 | libero_spatial、libero_object 的全部任务 | | | 1000 |

- A 合计 3000 次；B 合计 2600 次，另加协议复核 100 次。
- 结果放在 `$PA/outputs/eval/<模型>/<步数>/<指令>/<suite>/task_XX.json`（加 `.layout.json`），B 的放在 `$PB/outputs/eval/` 下同样的位置。官方客户端的放在 `$PA/outputs/eval/official_client/a32/<suite>.json`。
- 驱动脚本：一个队列，按卡分配；已有结果的格子跳过；失败的格子最多重跑 2 次。
- 核对：每个结果文件都是 50 次、初始状态 0–49、seed 7、replan 5；模型、步数、指令、颜色修正和代码版本都对；`butter`、`empty` 格子里实际发给模型的指令和设定相同。

## 6. 判定规则（评测前定好）

主指标：第 29999 步 Object（O1 + O2，100 次）的成功次数。Spatial（S1 + S2）、4 个任务合计和中间检查点只作补充，不进结论。Spatial 上 B0 和论文本来就差不多（23 对 26/100）。

- **两个模型比**：按（任务，初始状态）配对，100 对，双侧精确 McNemar。
  - "高于"或"低于"：差 ≥ 20 次，并且 p < 0.01；
  - "没有明显差别"：差 < 10 次，并且 p ≥ 0.05；
  - 其他：不确定。
- **和论文比**：论文没有逐次结果，不能配对。论文的 Object 63/100 落在 A32 的 Wilson 95% 区间里，就算"和论文一致"；否则按区间在论文值的哪一侧，写"低于论文"或"高于论文"。逐个任务也这样写出来。
- **训练门槛**：每个模型 TS1 + TS2 + TO1 + TO2 ≥ 140/200（70%）。达不到的模型不进结论，停下来问我。

问题 2–5 用的比较：

| 问题 | 比较 |
|---|---|
| 2 底座 | B36 对 B0（B0 用 b0h 的结果） |
| 3 代码 | A32 对 B32 |
| 4 训练任务 | B32 对 B36 |
| 5 参照 | A40 对 A32，A40 对论文 |

问题 7 按下表读。前四行按顺序取第一条符合的；第五行单独判断，可以和前面的同时成立；都不符合就照实写"不确定"，不硬套。

| 条件 | 结论 |
|---|---|
| B36 高于 B0，A32 和 B32 没有明显差别 | 差距主要来自底座（π0 对 π0.5） |
| B36 高于 B0，A32 高于 B32 | 底座和代码管线都有影响 |
| B36 和 B0 没有明显差别，A32 高于 B32 | 差距主要来自代码和数据管线（第 1.4 节表里的差别），不在底座 |
| B36 和 B0、A32 和 B32 都没有明显差别，A32 低于论文 | 只用训练任务时，论文 π0 的数复现不了，底座和代码也都不是原因。这时 A40 如果和论文一致，只能说"训练里见过留出任务的 π0 能到论文那样的数"，不能证明论文是这样训的 |
| B32 高于或低于 B36 | 训练任务的选择有影响 |

问题 6（去向）：每个模型、每个 O 任务、每种指令，统计第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类）、抓起了什么（`lifted`）、什么进了篮子（`goal_predicates`）。
- "按物体名找目标"：`true` 时离目标最近的 ≥ 50%，并且 `butter` 时离黄油最近的 ≥ 50%；
- "不看物体名"：三种指令下最常去的是同一个物体，而且它的比例两两相差都不到 20 个百分点；
- 其他：照实写。

## 7. 报告

- **A**：`$PA/outputs/report/REPORT_A.md`，脚本生成。内容：
  - 设置：版本，派生配置和官方配置的差别，统计量和 ContextFlow_run1 的对照，训练曲线和速度；
  - 两个模型 × 三个检查点的成功率表，带 Wilson 95% 区间；
  - 官方客户端对我们的客户端（A32，S1、S2、O1、O2 和两个套件里的训练任务）；
  - 去向表。
  - 做完写 `$PA/outputs/DONE_A.json`：每个格子的路径，模型，检查点路径和步数，代码版本，完成时间。
- **B**：`$PB/outputs/report/REPORT_B.md`，内容同上，再加 π0 路径的测试结果、协议复核和 B0 的小检查。
- **合并报告**（B 在 A 写出 `DONE_A.json` 以后做）：脚本 `$PB/scripts/make_report.py` 生成 `$PC/report/REPORT.md`，数字写进 `$PC/report/numbers.json`，图放 `$PC/report/figures/`（png，`REPORT.md` 里用相对路径引用）。另生成一份图片内嵌成 base64 的 `REPORT_inline.md`：我只能看 md 文件。内容：
  - 一张总表：论文 π0、B0、A32、A40、B36、B32 的 S1、S2、O1、O2、Spatial、Object、合计和训练门槛；
  - 第 6 节的每个比较：差、不一致的对数、p 值、结论；
  - 图：各模型 Object 和 Spatial 的成功率（带区间）；成功率随检查点的变化；O1、O2 在三种指令下第一次合夹爪离谁最近的堆叠条形图；
  - 逐条回答第 0 节的 7 个问题；
  - 局限：每个模型只训了一次（同配置的两次 CF-B 训练在留出任务上差过 17 对 31/200，`$ZW/embodied_icl/outputs/cf_check/REPORT.md` 结论第 6 条）；评测用 MuJoCo 3.8.1 加颜色修正，不是官方客户端的 3.2.3；第 1.4 节列出的差别。
- A 比 B 晚做完时，B 先写 REPORT_B.md，然后每 30 分钟查一次 `DONE_A.json`，等到了再写合并报告。

## 8. 里程碑和验收

### A（r5hcz）

- **M0 环境检查**（约 1 小时）：
  - 记下 `hostname`；8 张卡空闲（每张显存占用低于 4 GB，没有计算进程）；
  - 渲染自检：复制 `$ZW/cappro/code/contextflow/render_check.py`（来自 video_icl，用 `libero_icl.common`，子进程按模块名 `contextflow.render_check` 启动）到自己的代码里运行。A 放进 `$PA/lib/`，把子进程的模块名改成对应的；B 放进 `$PB/code/contextflow/`。8 张卡都应是 `top_sum` 17989059、`wrist_sum` 18617173（r5hcz 以前的值，`$ZW/cappro/PROGRESS.md` M0）；
  - `$CO/code_official` 在 c6dee89；`fallback_env` 能 import 官方代码，lerobot 是 6674e368；
  - pi0_base 存在，记下 `params` 的文件数和总大小；三个克隆都在要求的版本。
- **M1 代码**（4–6 小时）：第 3.3、3.4、3.6 节的代码和测试通过；两份统计量算好，并和 ContextFlow_run1 对照过；测速做完；`$PA` 打 tag `pc_a_m1`。
- **M2 训练**（17–25 小时）：A32、A40 跑完 30k 步，第 10000、20000、29999 步都在；loss 曲线记进 PROGRESS.md；LeRobot 目录没有被写过。
- **M3 评测**（3–4 小时）：第 5 节 A 的格子全部齐全，通过核对；官方客户端跑完。
- **M4 报告**：REPORT_A.md 和 DONE_A.json。

### B（p5wsv）

- **M0 环境检查**（约 1 小时）：同 A。渲染自检的预期值见 `$ZW/cappro/offload/p5wsv/logs/render_check.log`（8 张卡都是 17989059 / 18617173）。`$PB/code` 在 `pi0_check` 分支上，push 地址已禁用。
- **M1 代码**（6–9 小时）：
  - 先做 `--instruction` 和评测脚本，跑协议复核，然后启动第 4.6 节 B0 的小检查；
  - 再写 π0 路径、配置和测试，第 4.2 节的测试全部通过；
  - 测速做完；`$PB/code` 打 tag `pc_b_m1`。
- **M2 训练**（约 17 小时）：B36、B32 跑完 30k 步，第 0 步核对通过。
- **M3 评测**（2–3 小时）：第 5 节 B 的格子全部齐全，通过核对。
- **M4 报告**：REPORT_B.md。
- **M5 合并报告**：A 的 DONE_A.json 出来以后，写 `$PC/report/`。

## 9. 什么时候停下来问我

- GPU 被别的任务占着，或者所有卡的渲染都和预期值不同。
- 要完成任务就必须改官方代码，或者往第 2 节列出的只读目录里写文件。
- A：派生配置用官方的训练入口跑不起来，而且查不出原因；LeRobot 目录被写了。
- B：第 4.2 节的等价测试过不了；pi0_base 有参数没加载上，或者模型里有随机初始化的参数；协议复核差超过 8 次，查不出原因。
- 训练 loss 变成 NaN 或者发散；测速后预计训练要超过 36 小时。
- 某个模型的训练门槛低于 140/200。
- `$PC` 下的文件总量超过 900 GB（每个检查点约 31–40 GB，4 个训练同时最多各留 4 个）。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- 用官方代码训 π0.5（官方 fork 里没有 π0.5）；第二个 seed；EMA 0.99、20k 步的 `pi0_libero_heldout` 原配置。
- 挪动、交换物体，替换示范；libero_goal 和 libero_10 的留出任务。
- 改 B0 和它已有的评测结果；改任何论文稿。

## 附：goal 文本

### A：在 r5hcz 上新开一个 kiro-cli 会话，贴下面这段

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/pi0_check/GOAL.md 的 A 部分（第 3 节）在本机（r5hcz）用官方 ContextFlow 代码训两个只给指令的 π0 并评测：A32（去掉官方 8 个留出任务，32 个训练任务）和 A40（全部 40 个任务），都按论文 S1.2 的配方（pi0_base，30k 步，batch 32，全量微调，不用 EMA，官方默认的学习率和 seed）。M0 环境检查（8 卡空闲、渲染自检，官方代码和服务端环境 cf_official/tools/fallback_env 只核对）；M1 在 pi0_check/A 下写外挂模块：从官方 pi0_libero_without_delta 用 dataclasses.replace 派生两个配置，训练入口，按官方默认流程算归一化统计量并和 ContextFlow_run1 的对照，服务端（create_trained_policy）和客户端（我们的评测循环加 layout_eval，--instruction true/butter/empty），测试和测速，打 tag pc_a_m1；M2 A32 用 GPU 0–3、A40 用 GPU 4–7 同时训练，保存第 10000、20000、29999 步；M3 跑第 5 节 A 的格子（4 个留出任务 3 个检查点、4 个训练任务、O1/O2 换指令，再加 A32 的官方客户端两个套件）；M4 写 pi0_check/A/outputs/report/REPORT_A.md 和 DONE_A.json。完成标准：第 8 节 A 的里程碑全部通过验收，每个数字都能追溯到 pi0_check/A/outputs/ 下的文件。执行记录写 pi0_check/A/PROGRESS.md。只写 pi0_check/A；不改官方代码；cf_official（含 code_official、tools、checkpoints、.cache）、contextflow_pi05、relayout、layout_test、cappro、embodied_icl、icl、shared，以及 ~/.cache 下的 pi0_base 和 LeRobot 数据集都只读；不往 conda_envs 和 fallback_env 装包；不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```

### B：在 p5wsv 上新开一个 kiro-cli 会话，贴下面这段

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/pi0_check/GOAL.md 的 B 部分（第 4 节）在本机（p5wsv）用我们的 contextflow_pi05 代码训两个只给指令的 π0 并评测：B36（B0 的 36 个训练任务）和 B32（和官方相同的 32 个），数据、归一化、配方都和 B0 相同，只把底座换成 π0（pi05=False，从 pi0_base 初始化）。M0 环境检查（8 卡空闲、渲染自检）；M1 把 contextflow_pi05/code 克隆到 pi0_check/B/code，从 ce84a63 开 pi0_check 分支：先加 --instruction true/butter/empty 和评测脚本，重跑 b0h 的 S2、O2 做协议复核，趁 GPU 空闲跑 B0 第 10000、20000 步的留出任务和第 29999 步 O1/O2 的换指令；再写 π0 路径（和 openpi 的 pi0.Pi0 等价，CPU 测试）、pc_b36 和 pc_b32 配置、测试和测速，打 tag pc_b_m1；M2 B36 用 GPU 0–3、B32 用 GPU 4–7 同时训练，保存第 10000、20000、29999 步；M3 跑第 5 节 B 的格子；M4 写 pi0_check/B/outputs/report/REPORT_B.md；M5 等 A 写出 pi0_check/A/outputs/DONE_A.json 以后，用脚本写合并报告 pi0_check/report/REPORT.md 和 REPORT_inline.md，按第 6 节事先定好的规则逐条回答第 0 节的 7 个问题。完成标准：第 8 节 B 的里程碑全部通过验收，每个数字都能追溯到 pi0_check/A/outputs/、pi0_check/B/outputs/ 或第 1 节列出的已有结果文件。执行记录写 pi0_check/B/PROGRESS.md。只写 pi0_check/B 和 pi0_check/report；contextflow_pi05（代码、数据、检查点）、relayout、layout_test、cf_official、cappro、embodied_icl、icl、shared，以及 ~/.cache 下的 pi0_base 都只读；不往 conda_envs 装包；不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
