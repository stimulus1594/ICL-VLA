# 任务书：复现 ICI-VLA（arXiv:2609.07581），再放到没见过的任务上测

2026-12-08 写，给 t-20261202200040-r5hcz（下称 r5hcz）上的 goal 会话使用。单机完成，不依赖别的机器。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$IV=$ZW/ici_vla`（本任务，只有本会话写）
- `$PC=$ZW/pi0_check`，`$PA=$PC/A`，`$PB=$PC/B`，`$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`，`$VA=$ZW/vlm_critic/A`，`$VB=$ZW/vlm_critic/B`
- `$LR=/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot`（LeRobot 格式的 LIBERO 数据）。**12-08 07:15 改**：原来写的 `/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero` 是指向旧目录 `/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot` 的软链接，不能用；`~/.cache/huggingface/lerobot` 下的其他软链接也一样。两边内容逐个文件相同（`$ZW/reports/shared_migration_check_20261208/`）。
- `$SH=/high_perf_store3/evad-autolabeling/fuhu/shared`（LIBERO 代码和素材、模型、数据集）。**旧目录 `/high_perf_store3/users/fuhu/shared` 从 2026-12-08 起不能再用**，任何进程都不读它（第 2 节）。两边内容相同：2026-12-08 逐个文件比过路径和大小，LIBERO 代码、pi05_base、pi05_libero、libero_original_hdf5、libero_lerobot 逐个比过 md5（`$ZW/reports/shared_migration_check_20261208/`）。

## 0. 目标

ICI-VLA 让一个固定参数的文字动作 VLA（Qwen3-VL-4B，动作写成数字文本）在推理时看几段检索来的短示范，报告 LIBERO 平均 97.7%。但它的 LIBERO 结果是在训练过的任务上测的（第 1.1 节），回答不了我们关心的问题：给一个**没见过的任务**的示范，它能不能照着做。

本任务分两步：
1. **复现**：按论文的三步（示范库、RD-Encoder 检索器、带 Target Action Masking 的策略）在 LIBERO 上实现，在训练任务上测，和论文的数对照。
2. **没见过的任务**：同一套模型，在留出的 S1、S2、O1、O2 上测，库里放或不放这个任务的示范，和同底座、不看示范的基线以及我们已有的模型比。

要回答的问题（判定规则在第 6 节，评测之前定好）：
1. 复现：训练任务上 ICI-VLA 能到多少？论文是 97.7%（Spatial 98.5、Object 98.7、Goal 98.0、Long 96.8）。
2. Target Action Masking：去掉以后掉多少？论文是 97.7% → 71.5%。
3. 上下文本身：和同底座、同数据、不看示范的基线比，高多少？
4. 没见过的任务：库里只有这个任务的一条示范、有它的全部示范、完全没有它的示范时，各是多少？比不看示范的基线高吗？和 B0（27/200）、B32（83/200）、CF*（138/200）比呢？
5. 检索和规划：没见过的任务上，检索到的示范有多少来自这个任务？用仿真器真值决定当前子任务，比用 VLM 规划器高多少？

**完成标准**：
- 第 8 节的里程碑全部通过验收；
- `$IV/outputs/report/REPORT.md` 和图片内嵌的 `REPORT_inline.md` 由脚本生成，按第 6 节逐条回答上面 5 个问题；
- 每个数字都能追溯到 `$IV/outputs/` 下的文件，或者第 1 节列出的已有结果文件；
- 和论文不一样、或者论文没写而由我们定的做法，全部列成一张表放进报告。

## 1. 背景（已核实）

### 1.1 ICI-VLA（arXiv:2609.07581 v1，2026-09-07，武汉大学）

读的是 arXiv HTML v1 的正文。

**三步**：
1. **示范库**：约 11,200 条长轨迹（LIBERO、RoboTwin 2.0、真机）。用 Qwen3-VL 启发式地把每条切成子任务，每段配一句细粒度指令。再切成固定长度的"微示范" E = ⟨全局指令 T，子任务指令 T_sub，开始时的俯视和腕部画面 O，开始时的本体状态 Z，k 步动作 A⟩，动作和状态都写成文本（照 VLA-0）。共约 139,659 条。
2. **RD-Encoder**：全量微调 Qwen3-VL-Embedding-2B，用迭代的对比挖掘训练：
   - 当前编码器先按余弦相似度从库里取 64 个语义上相容的候选；
   - 在候选里，用 k 步末端位置轨迹的 DTW 代价排序：代价最小的当正例，同一语义子任务里相位错开的取 15 个当难负例；
   - InfoNCE，温度 0.07，全局 batch 128；
   - 交替做"检索、挖掘、训练"，最多 5 轮，正例变化的锚点少于 5% 就停；
   - 末端位置按训练集的工作空间范围归一化，δ 是各臂的平均欧氏距离；
   - DTW 和目标动作只在训练检索器时用，推理时只用能观测到的输入检索。
3. **策略**：全量微调 Qwen3-VL-4B，不加任何动作头。提示里依次是系统指令、3 段检索到的示范、当前查询，输出 k 步动作的文本。
   - **Target Action Masking**：训练时把目标动作序列里随机采样的一些位置换成 [MASK]，只对没被换掉的位置算 loss，让模型不能只靠接着前面的数字往下写。推理时不 mask。
   - AdamW，weight decay 0.01，峰值学习率 2e-5，线性 warmup 后 cosine 衰减。

**推理**：参数全部固定。"视觉规划器"把全局指令拆成有序的子任务，按画面判断当前子任务完成了就前进到下一个。查询是 ⟨T, T_sub, O_t, Z_t⟩，取 RD-Encoder 分数最高的 3 段示范。策略的置信度低于 0.65 时重新检索。k = 25。

**评测协议**（第 3.2、4.1 节原文的意思）：
- 策略训练、检索器训练、建库、验证、评测用的**轨迹**互不重叠；
- 但任务定义沿用官方基准，任务语义、物体、布局、指令模板可以在这些划分之间重复。所以 LIBERO 的数是在训练过的任务上测的；
- 每个任务测 10 次；8 张 A100（80 GB）。3 段示范、5 轮挖掘、阈值 0.65 都是在验证集上选的。

**结果**（成功率 %）：

| 模型 | Spatial | Object | Goal | Long | 平均 |
|---|---|---|---|---|---|
| ICI-VLA | 98.5 | 98.7 | 98.0 | 96.8 | 97.7 |
| VLA-0 w/ Naive ICL（同样的检索上下文，不用 Target Action Masking） | 72.8 | 76.5 | 73.1 | 63.5 | 71.5 |
| 去掉 DTW | | | | | 92.5 |
| 去掉语义过滤 | | | | | 88.4 |
| VLA-0（表 1 里引用的数） | 98.2 | 96.3 | 97.5 | 86.1 | 94.5 |

- 另有 RoboTwin 2.0 60.4%，真机 4 个任务 83.2%。检索器在 RoboTwin 上 Recall@1 / @5：原始编码器 27.8 / 52.4，5 轮之后 70.8 / 90.1。
- 表 1 里 VLA-0 的数和 VLA-0 论文自己报的不一样（VLA-0 论文：97.0 / 97.8 / 96.2 / 87.6，平均 94.7）。

**论文没写的**（本任务要自己定，定下来写进报告的差别表）：
- Target Action Masking 的比例；
- 策略训练的步数或遍数、batch 大小；
- 图像分辨率、动作离散化的范围（VLA-0 是 0–1000 的整数）；
- 推理时每次执行几步动作再重新查询；"置信度"怎么算；
- 视觉规划器用什么模型、怎么判断子任务完成；
- LIBERO 的轨迹在 5 个划分之间怎么分；
- 子任务切分的具体做法。

**代码**：论文 v1 没有代码链接，GitHub 上也没搜到（2026-12-08）。

### 1.2 VLA-0（arXiv:2510.13054，ICI-VLA 的底座做法）

- Qwen2.5-VL-3B，全量微调，不改结构。系统提示要求输出 H × D 个 0–B 的整数，用空格分开。每一维动作先归一化到 [0, B]（默认 B = 1000）。
- 训练时随机遮掉目标动作字符串里的字符（Masked Action Augmentation）；测试时把重叠的预测取平均（ensemble）。
- 64 遍，batch 192，学习率 5e-6，8 张 A100 约 32 小时。LIBERO 97.0 / 97.8 / 96.2 / 87.6，平均 94.7（每任务 50 次）。去掉 ensemble 掉 2 个点，去掉 masking 掉 1.2 个点。
- 代码 `github.com/NVlabs/vla0`（CC BY-NC 4.0），LIBERO 检查点在 hf-mirror 上：`ankgoyal/vla0-libero`（在全部 40 个 LIBERO 任务上训的）。
- 非官方的精简实现 `github.com/MilkClouds/vla0-trl`（TRL 的 SFTTrainer，约 1,200 行，只支持 Qwen2.5-VL）：LIBERO 92.2%；80k 步，horizon 8，8 张 H100 约 18 小时。

### 1.3 我们的数据和评测协议

- **LeRobot 数据** `$LR`（v2.0，40 个任务，1,693 条，273,465 帧）：`image`、`wrist_image` 是 256×256（已转 180°），`state` 8 维，`actions` 7 维。每条长 75–505 帧，中位数 140。
- **留出任务**的 LeRobot `task_index`：O1 = 25（牛奶，45 条），O2 = 28（番茄酱罐，42 条），S1 = 35（饼干盒上的碗，43 条），S2 = 36（盘子旁边的碗，47 条）。
- **训练任务**用 B0 的 36 个（`$CF/data/splits.json` 的 `text_train_task_indices`）：1,516 条，251,068 帧，每个任务 29–50 条。
- **评测协议**和 pi0_check 相同（`$PC/GOAL.md` 第 1.3 节）：
  - 我们的评测循环 `libero_icl/eval_libero.py`（`$PB/code` 的 tag `pc_b_m1`）加 `layout_eval`（`$LT` 的 tag `layout_m1`，带纹理颜色修正）；
  - 每格 50 次，初始状态 0–49，seed 7；
  - 给模型的图是 224×224（转 180° 后 `resize_with_pad`），状态 8 维。
- **远程策略的先例**：pi0_check A 用"服务端 + 我们的评测循环当客户端"测官方代码的模型：`$PA/lib/pc_eval.py`、`$PA/lib/pc_client.py`（websocket，带 layout_eval 和颜色修正）。VLM 跑在自己的 PyTorch 环境里，评测循环跑在 `$ZW/conda_envs/openpi` 里，两边用这个办法接。
- **留出任务上已有的数**（第 29999 步，同一协议，成功次数 / 50）：

| 模型 | 训练任务 | S1 | S2 | O1 | O2 | 合计 /200 | 出处 |
|---|---|---|---|---|---|---|---|
| B0（π0.5，只给指令） | 36 | 9 | 14 | 0 | 4 | 27 | `$PC/C/outputs/report/REPORT_C.md` 第 2 节 |
| B36（π0，只给指令） | 36 | 7 | 1 | 2 | 3 | 13 | 同上 |
| B32（π0，只给指令） | 32 | 28 | 8 | 11 | 36 | 83 | 同上 |
| CF*（我们的方法，给一条示范） | 36 | | | | | 138 | `$RL/outputs/report/LAYOUT.md` 第 9 行 |
| A40（π0，训练里见过这 4 个任务） | 40 | 47 | 47 | 50 | 49 | 193 | `$PA/outputs/eval/a40/29999/true/` |

- **类似方法的复现**：`$ZW/icl/README.md` 复现过 RICL（检索示范放进上下文）。在 LIBERO-90 的 49 个训练没见过的任务上，RICL 15.5%，不做 RICL 训练的 pi0_fast_libero 24.9%；直接照抄最近示范帧之后的动作反而有 62.0%。

### 1.4 机器、环境和算力

- r5hcz：8 张 H20（97,871 MiB），驱动 535.261.03，CPU 180 核，内存 1.8 TB。12-07 渲染自检 8 张卡都是 17989059 / 18617173。pi0_check C 在 12-07 18:30 做完，之后 8 张卡空闲。本机另有一个 kiro-cli 会话（tmux `icl`），它没有 GPU 进程，不要动它。出处：`$PC/C/PROGRESS.md` 的 M0 和收尾核对。
- 7qgg5（同样的 8 张 H20、驱动 535）上实测 bf16 矩阵乘 136–138 TFLOPS（`$VB/PROGRESS.md` M0）。
- 驱动 535 只能用 CUDA 12 的 torch。7qgg5 上能用的一组：Python 3.11 + torch 2.10.0（CUDA 12.8）+ vllm 0.19.1 + transformers 5.5.4 + trl 1.13.0 + peft 0.22.0（`$VB/PROGRESS.md` M0 和附录的 pip freeze）。
  - 已知的坑：装了 scikit-learn 以后 pyarrow 26.0.1 会让 vLLM 段错误；
  - 火山引擎的 PyPI 镜像 `mirrors.ivolces.com/pypi/simple/` 直连很快；
  - hf-mirror 走代理单连接只有约 0.1 MB/s，要多线程分段下载（`$VB/code/scripts/dl_hf.py` 的做法）。
- hf-mirror 上的模型（2026-12-08 查）：
  - `Qwen/Qwen3-VL-4B-Instruct` 8.9 GB，版本 ebb281e；
  - `Qwen/Qwen3-VL-Embedding-2B` 4.3 GB，版本 9f2f7e7；
  - `Qwen/Qwen3-VL-8B-Instruct` 17.5 GB（规划器和切分用；`$VB/models/Qwen3-VL-8B-Instruct` 已经有一份，只读，sha256 在同目录的 `SHA256SUMS`）；
  - `ankgoyal/vla0-libero`（VLA-0 官方 LIBERO 检查点）。
- **算力（估计，不是实测）**：
  - 一个训练样本大约 3,500 个 token：8 张图约 400–500 个（Qwen3-VL 每 32×32 像素一个 token；本地 Qwen3-VL-8B 的 `preprocessor_config.json` 里 `shortest_edge` 是 65,536，224 的图默认会被放大到 256，变成 64 个 token），4 段 25 步 × 7 维的整数文本约 2,800 个，其余约 200 个。
  - 照 7qgg5 的速度和 30–40% 的利用率，8 张 H20 上全量微调 4B，每个样本约 0.2–0.3 秒。策略训练集（904 条、146,036 帧）过一遍约 8–12 小时；不看示范的基线样本短 3 倍左右。
  - VLA-0 训了 64 遍，ICI-VLA 没写训了几遍。这台机器上训不了那么多，所以用固定的预算（第 4.4 节），在报告里写明。

## 2. 规则

- **只写 `$IV`**。要用别人的代码，就 `git clone` 到 `$IV` 下，切到指定版本；外部仓库（GitHub）也克隆到 `$IV/third_party/`，记下提交号。
- **只读**：`$PC`、`$CF`、`$RL`、`$LT`、`$ZW/cf_official`（`$PA/lib/pc_client.py` 从这里按路径加载 openpi-client）、`$ZW/vlm_critic`、`$ZW/critic`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/cappro`、`$ZW/reports`、`$ZW/paper_icml2027`、`$LR`、`/high_perf_store3/users/fuhu/.cache` 和 `$SH`。
  - 不往这些地方写任何文件，包括 `__pycache__`、锁文件、数据集缓存和 git 元数据；只读的仓库用 `git --no-optional-locks` 查，不用 `describe --dirty`（它会建 `index.lock`）。
  - 不调用、不 source 别的会话目录里的脚本（例如 `$PB/scripts/eval_cell.sh` 默认把结果和缓存写进 `$PB`）。复制到 `$IV` 以后，所有根目录和缓存变量都换成 `$IV` 下的。
- **不用旧的 shared 目录**：凡是用到 `/high_perf_store3/users/fuhu/shared` 的地方都换成 `$SH`：
  - PYTHONPATH 里的 LIBERO 换成 `$SH/libero/LIBERO`；环境脚本从 `$PB/env.sh`、`$PA/env_client.sh` 抄过来时，`SHARED_ROOT` 改成 `$SH`；
  - LIBERO 的配置：`$ZW/icl/libero_config/config.yaml` 里的 5 个路径都指向旧目录，不能用。在 `$IV/libero_config/config.yaml` 自己写一份，`benchmark_root`、`bddl_files`、`init_states`、`datasets`、`assets` 指向 `$SH/libero/LIBERO/libero/libero/` 下对应的目录，`LIBERO_CONFIG_PATH` 指向 `$IV/libero_config`；
  - 克隆里写死旧路径的代码（例如 `pb_code` 的 `contextflow/config.py` 的默认值、`contextflow/policy.py`）本任务不导入；用到的要在克隆里改，记进 PROGRESS.md；
  - 核对：`$IV` 下的代码、配置、环境脚本里搜不到旧路径；M1 冒烟时检查服务端和客户端进程打开的文件（`/proc/<pid>/maps`、`/proc/<pid>/fd`），没有旧目录下的。
- **不装包**到 `$ZW/conda_envs`。新环境建在 `$IV/envs/`，`pip freeze` 存进 PROGRESS.md。
- **缓存和临时文件**放在 `$IV/.cache/`：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_HOME`、`VLLM_CACHE_ROOT`、JAX 编译缓存（按主机分目录）。根目录的 `/tmp` 很小。
- **下载**：`HF_ENDPOINT=https://hf-mirror.com`，只在下载那一步设 `HF_HUB_OFFLINE=0`；模型放 `$IV/models/`，记下每个文件的 sha256，和镜像给的 LFS sha256 核对。不用、不写任何 token。
- **留出任务**：S1、S2、O1、O2 的任何数据都不能进任何训练，包括策略、检索器、动作统计量和子任务切分的调参。它们的示范只在测试时作为"给定的示范"放进库里（第 3.1 节）；对这些示范做切分和起名用的是和训练任务完全相同的固定流程。
- **不按测试结果调参**：配方、预算、库的条件、规划器、判定规则都在本文件里定好。论文没写的选择只用 val 定（第 3.1 节的 val 划分和闭环 val）。每个格子的测试只跑一次；看到结果后只修 bug，修过的写进报告。
- 工程约定：git 命令用绝对路径；后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；运行时设 `PYTHONDONTWRITEBYTECODE=1`；凭据不写进文件和日志。
- 执行记录只写 `$IV/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 数据

### 3.1 划分

每个任务的 LeRobot 回合按 `episode_index` 从小到大排，按位置分：

| 划分 | 训练任务（36 个） | 留出任务（4 个） |
|---|---|---|
| 建库 | 第 0–9 条 | 测试时放进库：L1 = 第 0 条；L_all = 全部（42–47 条） |
| 检索器训练（锚点） | 第 10–14 条 | 不用 |
| 离线 val | 第 15–16 条 | 不用 |
| 策略训练 | 其余（每个任务至少 12 条，共约 900 条、15 万帧） | 不用 |

- 不看示范的基线 R1（第 4.2 节）没有库，所以用"建库 + 策略训练"两部分训练：同样的示范，一个拿来当上下文，一个拿来当训练数据。
- **闭环 val**：8 个训练任务（每个套件 2 个，按 `task_index` 取最小的两个）× 初始状态 40–44，共 40 次。只用来做第 4 节里列出的选择和第 9 节的门槛。
- **闭环测试**：训练任务用初始状态 0–9（和论文每任务 10 次一致），留出任务用初始状态 0–49（和 pi0_check 一致）。

### 3.2 子任务和微示范

- **切分**：论文用 Qwen3-VL 启发式切分，没给细节。默认做法：
  - 按夹爪指令的开合切段（张开到合上是一次抓取开始，合上到张开是一次放下）；
  - 每段的指令由 Qwen3-VL-8B-Instruct 零样本生成：给它全局指令和这一段首尾两帧，要一句短指令，例如 "pick up the milk"、"place the milk in the basket"。
  - 提示词写死在代码里，只在训练任务上调。每个套件从训练任务里抽 5 条回合，把每段的首尾帧和指令拼成图放进报告，目检。
- **微示范**：每条回合从第 0 帧起，每 25 帧切一段，互不重叠；最后不足 25 步的一段用最后一个动作补齐。每段记 ⟨T，开始帧所在子任务的 T_sub，开始帧的俯视和腕部画面，开始帧的 8 维状态，25 步动作⟩。
- **动作和状态的文本**：照 VLA-0 的做法，每一维线性映射到 0–1000 的整数，统计量只用训练任务的"策略训练 + 建库"两部分算。具体的归一化方式（最小最大值还是分位数、要不要截断）按 VLA-0 代码，写进报告。
- **图像**：训练和推理用同一种处理。评测循环给服务端的是 224×224，所以训练时 LeRobot 的 256 图也用同样的 `resize_with_pad` 缩到 224。处理器的 `min_pixels` 设成 224 × 224，不让 224 的图再被放大到 256（每张 49 个视觉 token）；策略、检索器、规划器都这样设。

### 3.3 单元测试

- 任何训练文件（策略、检索器、统计量）里都没有 `task_index` 25、28、35、36；
- 五个划分在回合层面互不重叠；
- 训练任务测试时的库只有训练任务的建库回合，留出任务的 L1 / L_all 只多出指定的回合；
- 动作 → 文本 → 动作的往返误差不超过 1 个刻度；
- 训练查询检索到的示范都来自建库划分。

## 4. 方法

### 4.1 RD-Encoder（检索器）

照论文第 3.3 节（参数见第 1.1 节），LIBERO 上的具体做法：
- 底座 Qwen3-VL-Embedding-2B，全量微调；输入是 ⟨T，T_sub，俯视和腕部画面，状态文本⟩，不含动作；池化方式用模型卡的默认做法。
- 锚点是"检索器训练"划分的微示范（约 1,300 段），候选是库里的微示范（约 2,600 段）。**子任务键** =（`task_index`，这一段在回合里属于第几个子任务）。
- 每轮：
  - **语义候选池**：同一任务的库里按当前编码器的余弦取前 64 段。论文是在整个库里按余弦过滤；LIBERO 同一任务的段最像，所以限定在同一任务里。这一条记进差别表；
  - **正例**：池里子任务键相同的段中 DTW 代价最小的一段（没有就取池里 DTW 最小的）。DTW 用 25 步末端位置（`state` 前 3 维，按训练划分的工作空间范围归一化）；
  - **负例**：池里子任务键相同、DTW 代价最大的最多 15 段，不够就用同任务的其他段补足，记下每个锚点实际有几个；
  - InfoNCE，温度 0.07，全局 batch 128，学习率 1e-5，每轮把锚点过 2 遍。
- 最多 5 轮；正例发生变化的锚点少于 5% 就停。
- **Recall@1、@5**：在离线 val 划分的微示范上算。真值事先定好、不随编码器变：库里子任务键相同的段中 DTW 最小的那一段。检索范围是训练任务的整个库。报告原始编码器和每一轮之后的值，对照论文在 RoboTwin 上的 27.8 / 52.4 → 70.8 / 90.1。

### 4.2 策略

都用 Qwen3-VL-4B-Instruct 全量微调，k = 25，输出 25 × 7 个整数：

| 名字 | 上下文 | 目标动作的遮挡 | 作用 |
|---|---|---|---|
| R1 `vla0` | 没有，只有当前查询（T，俯视和腕部画面，状态） | 有（VLA-0 的 masked action augmentation，比例和 R3 相同） | 同底座、不看示范的基线 |
| R2 `naive_icl` | 3 段检索到的示范 + 当前查询（T，T_sub，画面，状态） | 无 | 论文的 Naive ICL |
| R3 `ici_vla` | 同 R2 | Target Action Masking | 论文的完整方法 |

- 训练查询取策略训练划分的每一帧，目标是这一帧之后 25 步的动作。检索用冻结的 RD-Encoder 从训练任务的库里取前 3 段。训练时的 T_sub 是这一帧所在子任务的指令。
- **遮挡比例**：论文没写，定为每个样本从 [0, 0.5] 里均匀抽一个比例，遮掉目标动作里这个比例的 token 位置（换成固定的 `[MASK]` 字符串，loss 只算没遮的位置）。R1、R3 都用它，不再调。
- 系统提示照 VLA-0 的写法，改成 25 步、7 维、0–1000。示范的格式在报告里给一个完整例子。
- 优化：AdamW，weight decay 0.01，峰值学习率 2e-5，warmup 3%，cosine 衰减，bf16，全局 batch 64（论文没写 batch）。

### 4.3 推理

**服务端和客户端**
- 服务端在 VLM 环境里，放策略、RD-Encoder 和规划器。策略和规划器都用 vLLM，每个引擎显式设 `gpu_memory_utilization`，保证一张卡上放得下要跑的几份服务端。
- 推理放到事件循环之外（线程池），或者把 websocket 的 `ping_interval` 设成 None：一次查询要生成约 700 个 token，可能超过默认 20 秒的保活超时。
- 客户端是我们的评测循环（第 5 节），接法照 `$PA/lib/pc_eval.py` 和 `pc_client.py`（克隆 `$PA` 到 `$IV` 下改），评测循环、layout_eval 和颜色修正都不改。注意：`$PA` 的 `code_cf/`、`layout_lib/` 不在 git 里，克隆不过来，版本号改成从自己的克隆（`$IV/clones/`）里取。
- 客户端在 `$ZW/conda_envs/openpi` 里跑，照 `$PB/env.sh` 的做法把 `$PB/lib/pb_site/sitecustomize.py` 复制过来放进 PYTHONPATH：它防止 numpydantic 往 conda 环境里写文件。

**每次试验要重置**
- `eval_libero.run_task` 每个任务只调一次 `set_task`，试验之间只调 `infer`。所以客户端要像 `layout_eval.install` 那样包住 `common.make_env`，在 `env.set_init_state` 之后调 `policy.new_episode(初始状态, env)`。
- 每次请求带上回合编号和步数；服务端看到新回合就把子任务指针、缓存的示范、上一次的置信度全部清掉。
- 单元测试：连续两次试验，每次都从第 1 个子任务、重新检索开始。

**每次查询**
- 执行完整的 25 步动作再查下一次（论文没写，记作我们的选择），贪心解码。
- **读出**：`max_new_tokens` 取预期长度的 1.3 倍；取前 175 个整数，截到 [0, 1000]；不够 175 个时，缺的步用最后一个完整的步补齐。每格记下修补的次数。解析函数要有单元测试。
- **每次查询的记录**通过 `infer` 返回的 info 写进 `trials[i].retrieval`：T_sub、检索到的 3 段（来自哪个任务、哪条回合、第几段）、置信度、是否修补、生成用时。

**规划器**（R2、R3）
- vlm_critic A 测过 Qwen3-VL-8B 零样本判断子任务完成：没见过任务的示范上，边界 F1@10 只有 0.246（`$VA/outputs/metrics/zs_qwen3vl8b.json`）。所以另设真值规划器作对照。
- **子任务列表**：库里有这个任务的示范时（训练任务；留出任务的 L1、L_all），用它第 0 条示范的子任务指令，按顺序。库里没有时（留出任务的 L0），由 Qwen3-VL-8B-Instruct 零样本把全局指令拆成有序的子任务指令，提示词只在训练任务上调。
- **前进**：每次查询前，Qwen3-VL-8B-Instruct 看当前的俯视和腕部画面，判断当前子任务完成了没有，完成了就前进一个，不后退。
- **真值规划器**（只用于问题 5）：客户端用仿真器判断，`StepLabeler`（`$ZW/embodied_icl/eicl/libero_subtasks.py`，只读导入）在回合开始时 `reset()`。子任务列表用第 0 条示范的。按夹爪切出的三段式（接近、搬运、放下之后）这样前进：
  - 任务要搬的物体开始被抓住时，从"接近"进到"搬运"；
  - 物体被放开或者目标谓词变真时，进到"放下之后"；
  - 多个物体按第 0 条示范的顺序重复；不后退。
  - M1 用 2 个训练任务各跑 2 次冒烟，核对切换时刻。

**检索**
- 三种情况重新检索：每个回合的第一次查询；T_sub 变了；上一次的置信度低于阈值。其余时候沿用上一次的 3 段。
- 置信度 = 生成的动作文本里**数字 token** 概率的平均。
- 阈值先用论文的 0.65。M3 的闭环 val 上，如果低于 0.65 的查询占 10%–90%，就用 0.65；否则改用 val 上置信度的中位数。M4 之前定下来，不再改。

### 4.4 预算、冻结和管线核对

**预算**
- M3 开始时用 R3 的配置训 50 步测速，定总步数 S，使 R3 在 8 张卡上不超过 20 小时。R1、R2 用同样的 S 和 batch（R1 的样本短，会快很多）。
- 第 S/2 步和第 S 步各存一个检查点，测试只用第 S 步，不按测试结果挑。
- S 换算成"策略训练数据过几遍"写进报告。S 不到一遍就停下来问我。
- 训练顺序：R3 → R1 → R2。
- 整个任务的目标是 4 天以内写完报告。M4 前如果预计超时，按这个顺序砍格子：R2 + L_all → 真值规划器 + L_all → R3 + L_all。其余格子不砍。砍了哪些写进报告。

**冻结**
- 打 tag `iv_m3` 时冻结代码、提示词、阈值和子任务切分的输出（sha256 写进 PROGRESS.md）。
- 之后如果改了任何东西，受影响的格子对**所有模型**都重跑，报告里两个版本都列出来。
- M4 的队列里，各模型的留出任务格子交错排，不要一个模型跑完再跑下一个。

**评测管线核对**（M1，和 M2、M3 的测速并行，最多花 8 小时）
- **不用模型的核对**：LeRobot 的动作 → 文本 → 服务端解码 → 客户端拿到的动作，误差不超过 1 个刻度。再用一个回放示范动作的假服务端，把客户端到服务端的链路完整跑通。
- **VLA-0 官方检查点**（`ankgoyal/vla0-libero`）：
  - 用它自己的推理代码和图像处理，依赖冲突时在 `$IV/envs/vla0` 另建环境；
  - 这一行的客户端打个补丁，发转正后、缩放之前的 256 图；`--replan_steps` 用它自己的动作块长度（看它的配置），不做 ensemble；
  - 跑 4 个门槛任务（TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4）× 初始状态 0–9，共 40 次。它训练过这些任务，应在 85% 以上（VLA-0 论文平均 94.7%，vla0-trl 不做 ensemble 是 92.2%）。

## 5. 评测格子

协议照第 1.3 节：`layout_eval --perturb none`（颜色修正），seed 7，`--instruction true`，每次试验逐次记录。我们的三个模型 `--replan_steps 25`。

| 模型 | 库 | 规划器 | 任务 × 初始状态 | 次数 |
|---|---|---|---|---|
| VLA-0 官方检查点（只核对管线） | — | — | 4 个门槛任务 × 0–9 | 40 |
| R1 | — | — | 36 个训练任务 × 0–9 | 360 |
| R1 | — | — | S1 S2 O1 O2 × 0–49 | 200 |
| R2 | 训练任务的库 | VLM | 36 个训练任务 × 0–9 | 360 |
| R2 | 训练任务的库 + L1；+ L_all | VLM | S1 S2 O1 O2 × 0–49 | 400 |
| R3 | 训练任务的库 | VLM | 36 个训练任务 × 0–9 | 360 |
| R3 | 只有训练任务的库（L0）；+ L1；+ L_all | VLM | S1 S2 O1 O2 × 0–49 | 600 |
| R3 | + L1；+ L_all | 真值 | S1 S2 O1 O2 × 0–49 | 400 |

- 合计 2,720 次。结果放在 `$IV/outputs/eval/<模型>/<库>/<规划器>/<suite>/task_XX.json`（加 `.layout.json`）。
- **吞吐**：M1 测每次查询的用时和每对"服务端 + 客户端"的显存，定每张卡跑几对（最多 3 对），估算 M4 的总时间写进 PROGRESS.md。
- 驱动脚本：一个队列，按卡分配；已有结果的格子跳过；失败的格子最多重跑 2 次。
- 核对：每个结果文件的次数、初始状态、seed、replan、颜色修正、模型检查点、库的条件、规划器和代码版本都对。
- 留出任务上另外统计：检索到的示范里来自这个任务的比例；第一次合夹爪时离哪个物体最近（`.layout.json` 的 `first_close`），对照 pi0_check 的去向表。

## 6. 判定规则（评测前定好）

**两个格子比**：同一批（任务，初始状态）配对，双侧精确 McNemar。
- "高于"或"低于"：差 ≥ 10 个百分点，并且 p < 0.01；
- "没有明显差别"：差的绝对值 < 5 个百分点，并且 p ≥ 0.05；
- 其他：不确定。

| 问题 | 比较或判断 |
|---|---|
| 1 复现 | R3 在 36 个训练任务上的成功率。主估计和论文一样取四个套件成功率的平均，另报 360 次合并的值和 Wilson 95% 区间。主估计 ≥ 95% 记"和论文一致"，90%–95% 记"接近论文"，< 90% 记"没有复现"。四个套件分别和论文对照 |
| 2 Target Action Masking | R3 对 R2：训练任务（360 对），留出任务的 L1、L_all（各 200 对）。论文在训练任务上是 +26.2 个点 |
| 3 上下文 | R3 对 R1：训练任务（360 对），留出任务的 L1、L_all（各 200 对） |
| 4 没见过的任务 | R3-L1 对 R3-L0（给的示范起没起作用）；R3-L1 对 R1；R3-L_all 对 R3-L1 |
| 5 检索和规划 | 留出任务上检索到本任务示范的比例；R3 的真值规划器对 VLM 规划器（L1、L_all 各 200 对） |

问题 4 的结论按下表读，取第一条符合的；都不符合就照实写"不确定"：

| 条件 | 结论 |
|---|---|
| R3-L1 高于 R3-L0，并且高于 R1 | ICI-VLA 在没见过的任务上用上了给它的示范 |
| R3-L1 低于 R1 | 加上下文在没见过的任务上反而有害 |
| R3-L1 和 R3-L0 没有明显差别 | 没见过的任务上，给的示范没起作用；成功来自训练任务里学到的动作 |

**和已有模型对照**：同一环境协议、同一批初始状态，所以也做配对 McNemar，但它们的模型、训练数据和 replan（都是 5）都不同，只作参照。逐次结果在：
- B0：`$RL/outputs/eval/b0h/none/`
- B36、B32：`$PB/outputs/eval/{b36,b32}/29999/true/`
- CF*：`$LT/outputs/eval/cf_a2/none/`（S1 33、S2 32、O1 25、O2 48，合计 138）
- A40：`$PA/outputs/eval/a40/29999/true/`

## 7. 报告

`$IV/scripts/make_report.py` 生成 `$IV/outputs/report/REPORT.md`、`numbers.json` 和 `figures/`（PNG，`REPORT.md` 里用相对路径引用），再生成一份图片内嵌成 base64 的 `REPORT_inline.md`：我只能看 md 文件。内容：
- **实现**：和论文不同、或者论文没写而由我们定的做法，列成一张表（第 1.1 节的"论文没写的"逐条有着落）；版本、环境、预算 S 和它相当于几遍数据；冻结时的 sha256；
- **数据**：划分的回合数和帧数；子任务切分的目检图；微示范的数量；一个完整的提示例子；
- **检索器**：每一轮的 Recall@1 / @5、正例变化比例、负例不足 15 个的锚点数；
- **训练**：三个模型的 loss 曲线、速度、闭环 val、置信度阈值的选择；
- **评测管线核对**：不用模型的核对，VLA-0 官方检查点 40 次的结果；
- **结果**：
  - 训练任务上 R1、R2、R3 的成功率（四个套件和平均），和论文的表 1、表 2 并排；
  - 留出任务上各格子的成功率（S1、S2、O1、O2、合计），和 B0、B36、B32、CF*、A40 并排；
  - 第 6 节的每个比较：差、不一致的对数、p 值、结论；
  - 每格的修补次数、重新检索次数；砍掉的格子；
  - 图：两张成功率条形图（训练任务、留出任务）；留出任务上检索来源的比例；几条回合的检索时间线（每次查询的 T_sub 和检索到的示范来自哪个任务）。
- 逐条回答第 0 节的 5 个问题；
- **局限**：预算远小于论文；只做 LIBERO；每个模型只训一次；执行步数、置信度、规划器、切分、语义候选池是我们定的。

## 8. 里程碑和验收

- **M0 环境检查**（2–4 小时）：
  - 记下 `hostname`、GPU 型号、张数、显存、驱动、CPU、内存；8 张卡空闲（每张显存占用低于 4 GB，没有计算进程；容器自带的保活进程 `keep_gpu_alive` 不算）；
  - 渲染自检：把 `$PB/code` 的 tag `pc_b_m1` 克隆到 `$IV/clones/pb_code`，用里面的 `contextflow/render_check.py` 跑 8 张卡。H20 上应是 `top_sum` 17989059、`wrist_sum` 18617173（`$ZW/cappro/offload/p5wsv/logs/render_check.log`）；
  - 克隆：`$LT` 的 `layout_m1`、`$PA` 的当前提交、`github.com/NVlabs/vla0`，记下提交号；
  - VLM 环境建好（第 1.4 节那一组版本为默认）；评测客户端用 `$ZW/conda_envs/openpi`（只用不改）；
  - 下载 Qwen3-VL-4B-Instruct、Qwen3-VL-Embedding-2B、Qwen3-VL-8B-Instruct（或核对后只读使用 `$VB/models` 里那份）、`ankgoyal/vla0-libero`，核对 sha256；
  - `$LR` 能读，回合数和第 1.3 节一致；`$SH` 能读，`$IV/libero_config/config.yaml` 写好，用它能建出一个 LIBERO 环境；
  - 渲染自检和后面所有 LIBERO 进程都用 `$SH` 的 LIBERO 和 `$IV/libero_config`。
- **M1 数据和管线**（6–10 小时）：
  - 第 3.1–3.2 节的划分、切分、微示范和文本格式做好，第 3.3 节的单元测试通过；
  - 服务端和客户端接通：用假服务端冒烟（1 个格子 2 次），每次试验重置的测试、解析函数的测试、真值规划器的冒烟都通过；测好吞吐；
  - 不用模型的核对通过；VLA-0 官方检查点的核对在 8 小时内做完（可以和 M2 并行）；
  - `$IV` 打 tag `iv_m1`。
- **M2 检索器**（4–6 小时）：RD-Encoder 训完（最多 5 轮），每轮的 Recall@1 / @5 写进 PROGRESS.md；用它给全部策略训练查询算好检索结果；打 tag `iv_m2`。
- **M3 策略**（不超过 48 小时）：
  - 测速，定 S；R3、R1、R2 按顺序训完，第 S/2、S 步的检查点都在；loss 没有 NaN；
  - 三个模型各跑闭环 val（40 次）；定好置信度阈值；
  - 冻结，打 tag `iv_m3`。
- **M4 评测**（不超过 20 小时）：第 5 节的格子全部齐全（或者按第 4.4 节砍过）并通过核对。
- **M5 报告**：第 7 节的 REPORT.md、REPORT_inline.md、numbers.json。

## 9. 什么时候停下来问我

- GPU 被别的任务占着；少于 8 张卡，或者每张显存少于 75 GB；渲染和 H20 的预期值不同（不是 H20 时记下数值再问）。
- hf-mirror 或 PyPI 访问不了；Qwen3-VL 在这台机器的驱动上跑不起来，换过 CUDA 12 的 torch 也不行。
- 要完成任务就必须往第 2 节列出的只读目录里写文件。
- 不用模型的核对过不了；VLA-0 官方检查点的核对花了 8 小时仍低于 85%（M2、M3 可以先继续）。
- 测速后 S 不到策略训练数据的一遍。
- R3 的闭环 val 低于 60%（模型没训好，留出任务上的结论没有意义），先报告再问要不要继续 M4。
- 砍过格子以后，M4 预计仍超过 20 小时。
- 任何单元测试发现留出任务的数据进了训练。
- 训练 loss 变成 NaN 或者发散。
- `$IV` 下的文件总量超过 1.5 TB。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- RoboTwin 2.0 和真机实验；LIBERO-90；
- 换底座、加大模型；第二个 seed；
- 检索器的消融（去掉 DTW、去掉语义过滤）；
- 改动别的项目的代码和结果，改论文稿。

## 附：goal 文本

在 r5hcz 上新开一个 kiro-cli 会话，贴下面这段：

（`$PC/C` 是 pi0_check C 的目录，只读，不要动。）

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/ici_vla/GOAL.md 在本机（r5hcz）复现 ICI-VLA（arXiv:2609.07581）并在没见过的任务上测：M0 环境检查（记下 GPU 型号、8 卡空闲（本机另一个 kiro-cli 会话 tmux icl 不要动）、渲染自检，克隆 pi0_check/B/code 的 pc_b_m1、layout_test 的 layout_m1、pi0_check/A 和 NVlabs/vla0，建 VLM 环境，从 hf-mirror 下载 Qwen3-VL-4B-Instruct、Qwen3-VL-Embedding-2B、Qwen3-VL-8B-Instruct 和 ankgoyal/vla0-libero 并核对 sha256）；M1 用 LeRobot 的 LIBERO 数据按 B0 的 36 个训练任务做划分、子任务切分、25 步的微示范库和动作文本，单元测试，接好服务端和我们的评测循环（layout_eval 加颜色修正，每次试验重置规划器和检索），用假服务端冒烟、测吞吐，做不用模型的管线核对，8 小时内用 VLA-0 官方检查点在 4 个门槛任务上核对评测管线（40 次 ≥ 85%），打 tag iv_m1；M2 训 RD-Encoder（Qwen3-VL-Embedding-2B，DTW 挖正例，最多 5 轮），记 Recall@K，打 tag iv_m2；M3 测速定预算（R3 不超过 20 小时），按同样的步数训 R3（ICI-VLA，3 段示范加 Target Action Masking）、R1（不看示范的 VLA-0 式基线）、R2（不遮挡的 naive ICL），闭环 val，定置信度阈值，冻结并打 tag iv_m3；M4 跑第 5 节的 2,720 次评测（36 个训练任务各 10 次，S1 S2 O1 O2 各 50 次，库里不放、放一条、放全部留出任务的示范，VLM 规划器和真值规划器），超时按第 4.4 节的顺序砍格子；M5 用脚本写 ici_vla/outputs/report/REPORT.md 和 REPORT_inline.md，按第 6 节事先定好的规则逐条回答第 0 节的 5 个问题。完成标准：第 8 节的里程碑全部通过验收，每个数字都能追溯到 ici_vla/outputs/ 下的文件或第 1 节列出的已有结果文件，和论文不同或论文没写的做法全部列表说明。执行记录写 ici_vla/PROGRESS.md。只写 ici_vla；pi0_check、contextflow_pi05、relayout、layout_test、cf_official、vlm_critic、critic、icl、embodied_icl、cappro、reports、paper_icml2027、LeRobot 数据集、~/.cache 和 /high_perf_store3/evad-autolabeling/fuhu/shared 都只读，旧目录 /high_perf_store3/users/fuhu/shared 不能用（LIBERO 代码、LIBERO 配置和 SHARED_ROOT 都换成新目录，第 2 节）；不调用别的会话目录里的脚本；不往 conda_envs 装包；S1 S2 O1 O2 的任何数据都不能进训练；冻结以后不改，改了就全部重跑；不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
