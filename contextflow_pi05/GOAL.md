# 任务书：在 π0.5 上复现 ContextFlow（ECCV 2026）

给 t-20261124024819-5fnmt 上的 Kiro goal 模式使用，写于 2026-11-25。下文所有路径都在共享 vePFS 上，三台机器看到的内容相同。

## 0. 目标

在 openpi 的 π0.5 上实现 ContextFlow 的方法，按论文的 LIBERO 协议复现主表，并补上论文没有做的对照，回答三个问题：

1. 给 1 条示范，是否比只给语言指令的 π0.5 更好？论文里对应的是 π0 44.5% → ContextFlow 73.5%。
2. 是否接近"用这条示范微调 100 步"的 π0.5？论文里对应的是 π0 FT 72.5%。
3. 模型是否真的在用示范的内容？用空示范、错配示范、"只给示范不给指令"三组对照来判断。

完成标准：第 8 节的里程碑全部通过验收；`outputs/report/REPORT.md` 里有第 6 节要求的全部结果；报告里的每个数字都能追溯到 `outputs/` 下的文件。

## 1. 论文要点

来源：[arXiv:2609.06852v1](https://arxiv.org/html/2609.06852v1) 和[项目页](https://dingjiansw101.github.io/contextflow-page/)。官方没有公开代码，需要按论文自己实现。

### 1.1 方法

- **结构**：沿用 π0 的"两个专家共享注意力"结构。
  - **上下文专家**：宽度 2048，随机初始化，全量训练。
  - **动作专家**：宽度 1024，从 π0 初始化，用 LoRA 微调（rank 32，α 32）。
  - **SigLIP**：从 π0 初始化。
- **输入**：当前观测图像、任务指令、1 条示范。示范先经过三个 Perceiver 式压缩器：
  - 训练时，示范按时间下采样：图像 8 帧（N1=8），本体状态 128 步（N2=128），动作 128 步（N3=128）。
  - **图像压缩器**：每路相机把 8 帧的视觉 token 拼在一起，压成 32 个 token；各路相机共享权重；4 层，每层是交叉注意力加自注意力。
  - **状态压缩器、动作压缩器**：各输出 32 个 token，各 2 层。
- **上下文专家**把压缩后的示范 token、指令和当前图像放在一起编码。块之间是因果注意力，所以推理时示范部分可以缓存。
- **动作专家**用 flow matching 生成长度 H=50 的动作块，推理时用 K=10 步 Euler 积分。
- **训练**：从同一任务里随机取另一条 episode 作为上下文示范。20k 步，batch 32；cosine 学习率，warmup 1000 步，峰值 2.5e-5，最低 2.5e-6。
- **推理**：每个任务给 1 条示范。论文原文说给的是"不下采样的完整示范轨迹"，这和训练时只取 8 帧不一致，处理办法见 1.4 的 A4。

### 1.2 数据划分

- LIBERO-Spatial 和 LIBERO-Object 各有 10 个任务，各留出 2 个，剩下的 8 个用于训练。训练时还加入了 LIBERO-Goal 和 LIBERO-10 的示范。
- 留出的 4 个任务（顺序和论文表头一致）：
  - S1：`pick up the black bowl on the cookie box and place it on the plate`
  - S2：`pick up the black bowl next to the plate and place it on the plate`
  - O1：`pick up the milk and place it in the basket`
  - O2：`pick up the tomato sauce and place it in the basket`
- 每个留出任务评测 50 次。

### 1.3 论文主表（项目页）

| 模型 | S1 | S2 | Spatial | O1 | O2 | Object | 平均 |
|---|---|---|---|---|---|---|---|
| OpenVLA-OFT | 94.0 | 32.0 | 63.0 | 0.0 | 34.0 | 17.0 | 40.0 |
| π0（只在训练任务上微调，只给指令） | 52.0 | 0.0 | 26.0 | 46.0 | 80.0 | 63.0 | 44.5 |
| π0 FT（再用 1 条示范微调 100 步） | 94.0 | 32.0 | 63.0 | 80.0 | 84.0 | 82.0 | 72.5 |
| ICRT | 54.0 | 0.0 | 27.0 | 4.0 | 96.0 | 50.0 | 38.5 |
| ContextAR | 94.0 | 12.0 | 53.0 | 16.0 | 92.0 | 54.0 | 53.5 |
| ContextFlow-Plain | 90.0 | 20.0 | 55.0 | 92.0 | 54.0 | 73.0 | 64.0 |
| ContextFlow | 86.0 | 42.0 | 64.0 | 76.0 | 90.0 | 83.0 | 73.5 |

π0 基线的配方：从 openpi 的 π0 base 出发，在训练任务上微调 30k 步，batch 32，不用 LoRA，也不用 EMA。FT 从这个 30k checkpoint 出发，只用 1 条示范再训 100 步，batch 2，学习率固定为 2.5e-5。

O2 上，只给指令的 π0 就有 80%。训练用的 LIBERO-10 里有一个任务是 `put both the alphabet soup and the tomato sauce in the basket`，O2 的动作在训练里出现过，见 A1。

### 1.4 论文没说清楚的地方：按默认做法执行，并在报告里写明

| # | 问题 | 默认做法 |
|---|---|---|
| A1 | 训练任务数。正文写的是 Spatial、Object 各 8 个加上全部 Goal 和 LIBERO-10，共 36 个；项目页写的是"32 seen tasks" | 默认用 36 个，记作 text 划分。另做 strict 划分：再去掉 Goal 和 LIBERO-10 里提到留出物体的任务（目前只有上面那个番茄酱任务），共 35 个 |
| A2 | SigLIP 训练时是否冻结 | 冻结 |
| A3 | 上下文专家随机初始化时，词嵌入是否也随机 | 词嵌入沿用 π0.5 的，transformer 层随机初始化 |
| A4 | 推理时给完整示范，和训练时只取 8 帧不一致 | 默认推理时和训练一样，下采样到 8 帧 / 128 步 / 128 步；另加一组"完整示范"的推理对照（6.3 的 c5） |
| A5 | π0.5 的本体状态怎么输入 | 按 π0.5 的方式，离散成 256 档写进文本前缀（`discrete_state_input=True`）。基线也这样做 |
| A6 | 压缩器的内部宽度、头数、位置编码 | 宽度 1024，16 头，用可学习的时间位置编码，最后投影到 2048 |
| A7 | 训练时怎么选示范 | 从同一任务的其他 episode 里均匀随机取一条 |
| A8 | 评测时用哪条示范 | 每个留出任务固定 1 条：LeRobot 数据里该任务 episode_index 最小的那条。所有模型、所有评测条件都用这一条 |
| A9 | 是否用 EMA | 不用 |
| A10 | 动作块长度和每次执行的步数 | H=50（openpi `Pi0Config` 的默认值）。评测时每 5 步重新推理一次，只执行前 5 个动作，和 openpi 的 LIBERO 客户端一致 |

## 2. 之前的结果：为什么要加对照

在 `icl/` 那个项目里，我们在 LIBERO-90 的 49 个新任务上（每个任务 10 次）做过两组实验：

- **RICL 复现**（π0-FAST）：成功率 16.3%，比不检索的 pi0_fast_libero（24.9%）还低。检索相似示范和随机检索的结果没有差别。
- **π0.5-RICL-mix**：成功率 36.3%，和 pi05_libero 的 36.1% 一样；改成随机检索是 38.2%。

两组实验都说明模型没有用上下文。所以这次除了复现论文的数字，还要证明模型确实用了示范的内容。详细情况见 `icl/README.md` 和 `icl/report/REPORT.md`。

## 3. 机器、环境和规则

### 3.1 先检查

- `hostname` 里应包含 `t-20261124024819-5fnmt`。用 `nvidia-smi` 记下 GPU 的数量、型号和显存，并确认没有被占用。
- 能读写 `/high_perf_store3/users/fuhu/`。
- 执行 `source env.sh` 之后（env.sh 见 3.4）：
  - `python -c "import jax; print(jax.devices())"` 能看到全部 GPU；
  - `import openpi`、`import libero` 都成功；
  - LIBERO 能用 EGL 渲染出一个 libero_spatial 任务的第一帧。

### 3.2 可以使用的资源（全部只读）

| 资源 | 路径 |
|---|---|
| conda 环境（jax 0.5.3，flax 0.10.2，torch 2.7.1） | `/high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi` |
| 上游 openpi（`215abfb`，不要修改） | `/high_perf_store3/users/fuhu/zero-wam/icl/openpi` |
| π0.5 base（JAX） | `/high_perf_store3/users/fuhu/shared/models/pi05_base/params` |
| pi05_libero（只做参考：它见过全部 40 个任务，不能当起点） | `/high_perf_store3/users/fuhu/shared/models/pi05_libero` |
| PaliGemma tokenizer | `/high_perf_store3/users/fuhu/zero-wam/icl/.cache/openpi/big_vision/`（`OPENPI_DATA_HOME` 指向它的上一级） |
| LIBERO 的代码、资源和初始状态 | `/high_perf_store3/users/fuhu/shared/libero/LIBERO`，配置在 `/high_perf_store3/users/fuhu/zero-wam/icl/libero_config` |
| LIBERO 四个套件的示范（LeRobot 格式，40 个任务，1693 条，273,465 帧，10 fps） | `/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot` |
| 已有代码：数据转换、闭环评测、策略封装、π0.5 训练循环 | icl 仓库 `master` 分支的 `ff999b3`：`libero_icl/`、`openpi_icl/` |

已经统计过的情况：4 个留出任务各有 42 到 47 条示范，中位长度 98 到 140 步；所有 episode 长度在 75 到 505 步之间。

### 3.3 不能动的东西

- **`/high_perf_store3/users/fuhu/zero-wam/icl/` 工作目录**：另一个会话在 t-20261118181804-f7nx7 上一直在这里改代码、提交、跑训练和评测。不要在 `icl/` 下修改文件或提交，也不要运行任何会往 `icl/outputs` 写东西的命令。
- **`icl/openpi`、`icl/data`、`/high_perf_store3/users/fuhu/shared/` 下的所有内容**：只读。
- **其他机器上的进程**。
- **git**：不要 `git push`；不要删除不是你自己创建的文件。

### 3.4 工作目录

项目根目录是 `/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/`，也就是本文件所在的目录。

- **`code/`**：从 icl 仓库克隆一份，在新分支 `contextflow` 上工作，提交只留在本地。克隆出来的是一个独立的仓库，不会影响 icl：
  ```bash
  git clone /high_perf_store3/users/fuhu/zero-wam/icl /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code
  git -C /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code checkout -b contextflow ff999b3
  ```
  新代码放在 `code/contextflow/` 这个新包里。需要修改 `libero_icl` 时，只改 `code/` 里的这份副本。
- **`env.sh`**：参照 `icl/env.sh` 写一份。
  - `ICL_ROOT` 指向本项目根目录，这样默认的输出都写到这里。
  - `PYTHONPATH` 包含 `code/`、`icl/openpi/src`、`icl/openpi/packages/openpi-client/src` 和 LIBERO 的目录。
  - `LIBERO_CONFIG_PATH` 和 `OPENPI_DATA_HOME` 指向 icl 下面的只读路径。
  - 保留原文件里的离线开关和 EGL 设置。
- **`data/`、`outputs/`**（下设 `checkpoints/`、`eval/`、`report/`）、**`logs/`**。
- **`PROGRESS.md`**：每完成一个里程碑或遇到问题时更新，写明时间、做了什么、结果和下一步。我会从别的机器上看这个文件。

### 3.5 长时间运行的任务

- 训练和评测都用 nohup 或 setsid 放到后台运行，日志写到 `logs/`，并记下 PID。
- 都要能断点续跑：训练定期保存 checkpoint；评测每个任务写一个结果文件，已经存在的就跳过。
- 不要覆盖已有的 checkpoint。

## 4. 数据准备

1. **转换全部示范**。用 `code/` 里的 `libero_icl.convert_lerobot`，参数为 `--max_eps 1000`（保留全部 episode）、`--out_dir data/libero4`、`--task_offset 100`。大约需要 200 GB：已有的每任务 20 条的版本是每个任务 2.4 GB。
   - 验收：每个任务的 episode 数和 LeRobot `meta/episodes.jsonl` 里的统计一致，总数为 1693。
2. **建立套件映射**。用 `libero.libero.benchmark` 取出 libero_spatial、libero_object、libero_goal、libero_10 中每个任务的语言指令，和 LeRobot 的任务文本逐条匹配，生成 `data/libero4/suite_map.json`。每一项记录 LeRobot 的 task_index、套件名、套件内的 task id 和指令。
   - 验收：40 个任务一一对应。
   - 留出任务的套件内 id 一律从这个文件里查，不要凭记忆写死。
3. **写划分文件** `data/splits.json`，内容包括：
   - text 划分（36 个训练任务）和 strict 划分（35 个）各自的任务列表；
   - 4 个留出任务；
   - 每个留出任务评测用的示范（按 A8 选）和错配示范（见 6.3）。
4. **计算归一化统计**。只用训练任务的数据，计算 state（8 维）和 actions（7 维）的 q01 和 q99，也就是 π0.5 默认的分位数归一化。所有模型都用这一份。
   - 验收：把结果和 pi05_libero 自带的统计量并排打印出来，两者的量级应该接近。

## 5. 模型：ContextFlow-π0.5

在 openpi 的 `pi0.Pi0`（`pi05=True`）基础上实现，写法参照 `openpi_icl/model.py`：继承 Pi0，只重新组织输入。

### 5.1 输入

- **当前观测**：俯视和腕部两路图像（224×224），8 维状态（按 A5 离散化后写进文本），以及任务指令。
- **示范**：同一任务的另一条 episode。
  - 图像：两路相机各均匀取 8 帧，包括第一帧和最后一帧。
  - 状态和动作：按时间均匀重采样到 128 步；短于 128 步的 episode 用最近邻重复补齐。
- **训练目标**：从当前步开始的 50 步动作块。超出 episode 末尾的部分按 `libero_icl.episodes.action_chunk` 的规则补齐。动作补零到 32 维，loss 只算前 7 维。

### 5.2 结构

- **SigLIP**：用 pi05_base 的权重，冻结。负责编码当前图像和示范帧。
- **压缩器**：新增，随机初始化，全量训练。
  - **图像压缩器**：每路相机取 8 帧共 8×256 个 SigLIP token，加上帧序号嵌入。用 32 个可学习的 query，经过 4 层"交叉注意力 → 自注意力 → MLP"。两路相机共享权重，各加一个相机嵌入，共输出 2×32=64 个 token。
  - **状态压缩器、动作压缩器**：输入先做线性投影，加上时间位置嵌入；各用 32 个 query，2 层，各输出 32 个 token。
  - 三部分最后投影到 2048 维，一共 128 个示范 token。
- **上下文专家**：就是 `PaliGemma.llm` 里的第 0 个专家（Gemma 2B 的形状）。分两个变体：
  - **变体 A（按论文）**：transformer 层随机初始化，词嵌入沿用 π0.5 的（A3），全量训练。
  - **变体 B（π0.5 原生）**：直接用 pi05_base 的预训练权重，全量训练。
- **前缀顺序和注意力**：
  - 顺序是 [示范的 128 个 token] → [当前图像的 512 个 token + 文本]。
  - 示范块内部双向注意力；当前块内部也是双向，并且能看到示范块；示范块看不到当前块。
  - 这样推理时，示范块的 KV 每个回合只需要算一次。
- **动作专家**：pi05_base 的 gemma_300m，用 adaRMS 做时间条件，加 LoRA（rank 32，α 32；openpi 的 `gemma_300m_lora` 变体就是这个配置）。50 个带噪动作 token 能看到全部前缀，彼此之间也能互相看到。
- **flow matching**：和 π0.5 的做法一致，推理用 10 步。

### 5.3 训练配方（两个变体相同）

- 20k 步，全局 batch 32。
- AdamW 用 openpi 的默认参数，梯度裁剪 1.0。
- cosine 学习率：前 1000 步 warmup，峰值 2.5e-5，到第 20k 步降到 2.5e-6。
- 不用 EMA。
- 图像增强沿用 π0.5 的做法，只用在当前观测上。
- 8 张卡用 FSDP 或数据并行。
- 每 2k 步保存一次 checkpoint；最终保留 10k、20k 和最新的一个。

### 5.4 代码要求

- 新包 `code/contextflow/`，包括：
  - `config.py`；
  - `data.py`：数据集、数据变换和示范采样；
  - `model.py`；
  - `train.py`：参照 `openpi_icl/train.py`；
  - `policy.py`：评测用，缓存示范块的 KV。
- 在 `code/libero_icl/eval_libero.py` 里加上：
  - `--policy contextflow`；
  - 选择示范的参数 `--demo {task,none,mismatch,full,other}`；
  - 去掉指令的开关 `--no_prompt`。
- 测试放在 `code/contextflow/tests/`，用 dummy 尺寸在 CPU 上就能跑（具体内容见 M2）。

## 6. 实验

### 6.1 模型

| 名称 | 说明 | 训练设置 |
|---|---|---|
| B0 | 只给指令的 π0.5：从 pi05_base 出发，在训练任务上微调，不给示范。状态格式、动作块长度 H、归一化和图像增强都和主模型一样 | 30k 步，batch 32，不用 LoRA 和 EMA；cosine 学习率，warmup 1000 步，从 2.5e-5 降到 2.5e-6 |
| B1 | B0 再用 1 条示范微调：每个留出任务单独一个模型，从 B0 的最终 checkpoint 出发，用 A8 选出的那条示范训 100 步 | batch 2，学习率固定 2.5e-5，全量微调 |
| CF-A | ContextFlow-π0.5，变体 A | 按 5.3 |
| CF-B | ContextFlow-π0.5，变体 B | 按 5.3 |
| B0-strict、CF-B-strict（可选） | 在 strict 划分下重新训练，用来检查 O2 的泄漏 | 同上 |

### 6.2 评测方式

- 用 `code/` 里的 `libero_icl.eval_libero`：
  - `--suite libero_spatial` 或 `libero_object`，task id 从 `suite_map.json` 里查；
  - `--num_trials 50 --init_offset 0 --seed 7 --replan_steps 5`；
  - 最大步数按 `common.MAX_STEPS`，分别是 220 和 280。
- 所有模型、所有条件用同一组 50 个初始状态，这样能逐个配对比较。
- 每个模型另外在 4 个训练任务上各测 50 次（Spatial 和 Object 各 2 个），检查训练本身是否正常。

### 6.3 CF-A、CF-B 的评测条件

| 条件 | 给什么示范 | 给不给指令 | 回答的问题 |
|---|---|---|---|
| c1 正确示范 | A8 选出的示范 | 给 | 主结果，对应论文的 ContextFlow |
| c2 没有示范 | 把示范 token 全部 mask 掉 | 给 | 去掉示范后还剩多少 |
| c3 错配示范 | 同套件另一个留出任务的示范：S1 用 S2 的，S2 用 S1 的，O1 用 O2 的，O2 用 O1 的 | 给 | 模型是否读了示范的内容 |
| c4 只给示范 | A8 选出的示范 | 不给，指令为空 | 仅凭示范能否说明要做的任务 |
| c5 完整示范 | A8 选出的示范，不下采样 | 给 | 论文的推理设置（A4） |
| c6 换一条示范（可选） | 同一任务的另一条 episode | 给 | 选哪条示范带来的波动 |

c3 用的是另一个留出任务的示范，两边都是没训练过的任务，这样不会因为"见没见过这个示范"而产生偏差。c3 的对应关系要写进 `splits.json`。

### 6.4 统计方法

- 每个结果报告"成功次数 / 50"以及 Wilson 95% 置信区间。
- 配对比较用双侧精确 McNemar 检验，按同一任务、同一初始状态配对。需要比较的组：
  - CF 对 B0、CF 对 B1；
  - c1 对 c2、c1 对 c3、c1 对 c4；
  - CF-A 对 CF-B。
- 4 个任务合计 200 次的平均值单独报告。

## 7. 资源估计

| 步骤 | 估计 |
|---|---|
| 数据转换 | 约 200 GB，32 个进程大约 1 小时 |
| B0 | 30k 步，8 卡，大约 10 小时。先跑 200 步测速，再修正这个估计 |
| CF-A、CF-B | 各 20k 步，各大约 10 到 15 小时 |
| B1 | 4 个模型各 100 步，几分钟 |
| 评测 | 大约 3000 个 episode，每个 10 到 20 秒，8 卡并行大约 2 小时 |
| 合计 | 大约 2 天 |

一个 π0.5 checkpoint 光参数就有 12 GB，加上优化器状态还要更大，所以只保留需要的 checkpoint。

## 8. 里程碑和验收

- **M0 环境和工作目录**：3.1 的检查全部通过；`code/`、`env.sh`、`PROGRESS.md` 都已建好。
- **M1 数据**：第 4 节的每一项验收都通过。
- **M2 代码单元测试**（CPU，dummy 尺寸）：
  - 压缩器输出 128 个 token，形状正确。
  - 注意力掩码正确：示范 token 看不到当前块；当前块能看到示范块；动作 token 能看到全部前缀；padding 被屏蔽。
  - 冻结和可训练的范围正确：SigLIP 冻结；动作专家只有 LoRA 参数可训练；上下文专家和压缩器全部可训练。打印各部分的参数量。
  - 变体 A 的上下文专家权重和 pi05_base 不同，变体 B 的相同。
  - loss 是有限值；训练 3 步后能保存 checkpoint，也能重新加载。
  - c2 的 mask 真的生效：把被 mask 的示范内容换成随机值，模型输出完全不变。
- **M3 GPU 冒烟测试**：用真实尺寸加载 pi05_base，在 2 个训练任务上训 300 步，loss 明显下降。记录推理延迟。完整跑通 1 个闭环评测的 episode。
- **M4 B0**：
  - 训练完成；
  - 4 个训练任务的平均成功率不低于 70%，低于这个值说明流程有问题，要先排查再往下做；
  - 4 个留出任务评测完成。
- **M5 CF-A、CF-B**：
  - 训练完成；
  - 训练任务的成功率同样不低于 70%；
  - 离线检查：在留出任务的示范帧上，分别算 c1、c2、c3 的动作误差，报告数值，这一项不作为是否通过的条件。
- **M6 评测**：6.3 的 c1 到 c5（c6 可选）和 B1 全部跑完，结果文件齐全。
- **M7 报告**：`outputs/report/REPORT.md`，内容包括：
  - 和论文主表同样格式的结果表：B0、B1、CF-A、CF-B，旁边列出论文的数字；
  - 6.3 的对照结果和 6.4 的统计检验；
  - 训练曲线和测速；
  - 1.4 里每一项的实际做法，以及所有和论文不一致的地方；
  - 结论：回答第 0 节的三个问题。

## 9. 什么时候停下来问我

- M0 不通过：没有 GPU、读不到共享盘、环境导入失败或 LIBERO 渲染失败。
- pi05_base 加载失败或缺少权重。
- M4 或 M5 里训练任务的成功率低于 70%，而且排查后仍找不到原因。
- 需要改动 3.3 里列出的任何东西。

除此之外的决定都自己做，并记在 `PROGRESS.md` 里。

## 10. 不在本任务范围内

- 论文的真机实验。
- ICRT、ContextAR、ContextFlow-Plain 这几个基线。
- 在 LIBERO-90 的 49 个新任务上评测。这一项等主结果出来之后另行决定。
