# 任务书：E5.1 训练和评测：在 LIBERO-Latent 上用 DPT 重标训练带历史的策略，看它能不能从失败里推断隐变量（d9r42）

给 t-20261129233922-d9r42 上新开的 goal 会话使用，写于 2026-12-04。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$LL=$ZW/libero_latent`：E5.0、E7.1 的代码和结果。只读，包括 `$LL/code_cf`（E7.1 的工作区）。
- `$CF=$ZW/contextflow_pi05`：B0 的代码、训练数据和检查点 `$CF/outputs/checkpoints/b0/run/29999`。只读。
- `$E51=$ZW/latent_e51`：本任务的目录，也是唯一能写的目录。本文件是 `$E51/GOAL_train.md`，执行记录写 `$E51/PROGRESS_train.md`。
- `$R=$E51/ll`：代码仓库。E5.1 数据准备时从 `$LL` 克隆，分支 `e51`，HEAD 1c4479d，tag `e51_m1` 在 211aac4。数据、检查点、结果、日志、缓存都放在它下面。`$R/code_cf` 是模型代码的克隆，现在停在 `demo_swap_m1`（808064f）。

## 0. 目标

B 线要证明：同一场景多次尝试时，看得到自己前一次失败的策略，比同一个模型独立重试同样次数成功得更多。计划 `$ZW/embodied_icl/ICML2027_PLAN.md` 第 7.7 节把主证据放在 LIBERO-Latent（E5.1）上：隐变量（L1 隐藏的目标，L2 动作坐标系的旋转角）在画面里看不到，只能从历史里推断。G2 决策点是 2026-12-13（计划第 10 节）。

已有的结果：
- E5.0（`$LL/outputs/report/REPORT.md` 第 2、3 节）：LIBERO-Latent 成立。
- E5.1 数据准备（`$R/outputs/report/REPORT_E51_DATA.md`）：L2 训练角度 {25, 28, 31}；训练（初始状态 0–29）和验证（30–34）场景上，专家和 B0 的尝试都存了每步仿真状态，没有图像。
- E7.1（`$LL/outputs/report/REPORT_E71.md`）：普通任务上 4 次内累计 H 177/200、NH 177/200、R 184/200、R0 148/200，看前一次失败没有帮上忙。它的重放、上下文、数据集、训练和评测代码都验证过，本任务复用。

本任务照 DPT 重标：上下文是同一场景里做错的一次尝试，目标是知道隐变量的专家的动作。要回答 4 个问题：
1. L1：H 在 2 次、4 次内的累计成功率比 R 高吗？比 NH、R0 呢？和第 1.8 节的贝叶斯参考差多少？
2. L2：同样的比较，训练角度、15°、45° 分开报告。
3. H 多出来的成功，是不是来自这个场景的失败？看第 1.7 节的两个对照。
4. G2 达到了没有（按第 1.8 节事先定的读法）。

**和 E7.1 一样的风险**：H 可能和 NH、R 差不多。这本身是要报告的结果，不要为了让 H 赢去改设计。

**完成标准**：
- 第 6 节的里程碑全部通过验收；
- `$R/outputs/report/REPORT_E51_TRAIN.md` 由脚本生成，逐条回答上面 4 个问题；
- 报告里每个数字都能追溯到 `$R/outputs/`、`$R/data/e51/` 下的文件，或者 `$LL/outputs/` 下 E5.0 的结果文件。

## 1. 设计

### 1.1 上下文

- 用 E7.1 的格式，不用计划第 6.3 节的历史块（进度摘要、最多 3 次尝试，那是 E5.2 的事）：
  - 一次尝试：两个相机各 8 帧（`uniform_indices(T, 8)`），状态和动作各重采样成 128 步，用 B0 的归一化统计量；
  - 训练和推理都调用 `contextflow.history.attempt_context`（`$LL/code_cf` 分支 `e71`）；
  - 测试时 `HistoryPolicy.set_history_arrays` 用最近一次失败。
- 后果（bowl 组，N = 3）：第 3 次只看得到第 2 次的失败，可能重选第 1 次已经错过的候选。所以第 1.8 节的贝叶斯参考有三条：记住全部失败的后验采样、只排除最近一次失败、独立均匀重试。
- 上下文和目标里的动作，一律是策略自己要输出的动作，也就是交给 `env.step`、L2 环境旋转之前的指令。上下文里同时有指令和实际状态，模型才可能从两者的差别看出旋转。L1 没有旋转，指令就是执行的动作。

### 1.2 训练数据（M2）

- **来源**：`$R/outputs/report/e51_index.json`（每个场景的尝试、角色、npz 路径和数组前缀；角色的定义见 `$R/lib/e51_index.py` 的说明）和 `e51_l1`、`e51_l2` 的 41 个格子（初始状态 0–34）。角色照索引用，不重新判。曲线和复现格子不用。
- **重放**：照 E7.1（`$LL/lib/e71_data.py` 的 `replay_attempt`；`$LL/PROGRESS.md` E7.1 M1 的"重建场景的方式"）：npz 里的 numpy 状态、截断 `object_property_initializers`、`env.reset()`、`set_init_state`、10 步空动作，再逐步执行 `aK_actions_executed`，取 `env.step` 返回的观测（`obs_to_images`、`obs_to_state`）。
  - 每个格子一个进程，按评测时的顺序（初始状态 0–34，每个 K 次）把全部尝试都重放，只写要用的。TS2（libero_spatial 4）的 sampler 列表长度要靠这个顺序。
- **每次尝试都核对**：
  - 场景哈希、reset 前 numpy 哈希、步数；
  - 每个策略步之前和最后的仿真状态和 `aK_states` 逐位相同（E7.1 是 1200/1200 最大差 0.0）；末端轨迹等于 `eef_path`；
  - L2：env 的 `done` 只在成功的最后一步出现；
  - L1：格子用的是 `instructed` 判定，env 的 `done` 不算数，改为核对每个候选的 goal 第一次成立的步等于记录里的 `l1.goal_first_step`。
- **动作**：
  - L1 和不补偿的 B0：`aK_actions_policy`；
  - 补偿专家：`latent.rotate_translation(aK_actions_policy, -θ)`，θ 是带符号的场景角度（`latent.scene_theta`），也就是 `RotatedActions.compensate` 做的事。不要另写旋转。
  - 写文件时核对：L1 的动作等于 `aK_actions_executed`；L2 `rotate_translation(指令, θ)` 和 `aK_actions_executed` 的最大差 < 1e-12。
  - 补偿后的指令不再正好是 float32。按 float32 存，记下舍入的最大误差；E7.1 `replay_attempt` 里"executed actions are not exactly float32"的断言对它不适用。
- **写什么**（`$R/data/e51/`，文件格式同 E7.1 的 `data/e71`）：
  - 目标，存每个策略步：L1 全部专家的成功（它是自己候选的目标，也是别的隐藏目标下的失败；当上下文时从中取 8 帧）；L2 补偿专家的成功。
  - 只当上下文，存 8 帧加整条状态和动作：L2 不补偿 B0 的失败；L1 什么候选都没完成的尝试（训练划分里 2 次）。
  - 其余尝试（L2 B0 的成功、补偿专家的失败）只重放核对，不写。
  - `index.json`：场景、划分、L1 每种隐藏目标下的目标和失败、L2 的目标和失败、θ（带符号）、文件。
- **个数**（`e51_counts.json` 加总）：
  - 目标帧：L1 训练 27,426（298 次）、验证 4,603（50 次）；L2 训练 116,439（1,060 次）、验证 19,570（177 次）；合计 168,038。
  - L2 不补偿 B0 的失败：训练 1,004 次，验证 172 次。
  - 重放：3,500 次尝试，577,753 个策略步（`e51_counts.json` → `attempts`）。
- **占用和用时**（估计）：
  - E7.1 的 104,146 帧目标占 31.36 GB，645 次失败占 1.57 GB（`$LL/outputs/report/e71_data_check.json`）。照此，目标约 50.6 GB，上下文约 2.9 GB，合计约 54 GB。`$R/data/e51` 超过 70 GB 就停下来问我。
  - E7.1 M2 每个任务进程用了 532–1293 s（`$LL/PROGRESS.md` E7.1 M2），按 E0.4 的成功帧数加每次失败 400 步估计约 3.6 万步，约 28–68 步/s。这里 41 个进程、每卡 3 个，约 0.5–1 小时。
- **policycheck**（照 `e71_data.policy_check`，改成读 E5.1 的格子）：L1 专家的第 2 次、L2 不补偿 B0 的第 2 或 3 次、补偿专家的第 2 次，各至少一个。B0 在重放出的画面和状态上给出的动作，要和 `aK_actions_policy` 逐位相同。`policy_check` 在 TS2 这种带开关类初始条件的场景只支持初始状态 0。

### 1.3 训练样本

| 类型 | 比例 | 目标帧 | H 的上下文 | NH 的上下文 | 指令 |
|---|---|---|---|---|---|
| L1 历史 | 25% | 训练场景里隐藏目标 g 的专家成功，27,426 帧 | 同一场景在 g 下的一次失败，均匀抽 | 空 | 空字符串 |
| L2 历史 | 25% | 有失败的 440 个训练场景（任务，初始状态，θ）里补偿专家的成功，99,195 帧 | 同一场景不补偿 B0 的一次失败，均匀抽 | 空 | 任务原文 |
| L1 无历史 | 10% | 同 L1 历史 | 空 | 空 | 空字符串 |
| L2 无历史 | 10% | 全部 540 个训练场景的补偿专家成功，116,439 帧 | 空 | 空 | 任务原文 |
| libero4 | 30% | `$CF/data/libero4` 的 36 个训练任务（B0 的训练数据），251,068 帧 | 空 | 空 | 原文 |

- 帧数来源：L1、L2 按 `e51_counts.json` 和 `e51_index.json` 算；libero4 是 E7.1 训练日志里的数（`$LL/PROGRESS.md` E7.1 M3）。
- 为什么这样分：
  - 历史 50%、无历史 20%、原数据 30%，和 E7.1 相同；历史在 L1、L2 之间对半。
  - 无历史样本就是 DPT 的"第 1 次尝试"：看不到隐变量时，模型要学会按先验做（L1 在候选之间随机选，L2 在训练角度之间随机补偿）。L1 的帧数只有 L2 的约四分之一，按帧均匀抽会让 L1 的第 1 次几乎学不到，所以 L1、L2 各 10%。
  - L2 有 100 个训练场景 B0 三次都成功（25° 48 个、28° 37 个、31° 15 个，`e51_counts.json` 的 `failures_per_scene`），没有失败可配，只给无历史样本。
- 抽样照 `E71Dataset`：样本 i 的类型和目标帧由 `default_rng([seed, i])` 定，H 的上下文由 `default_rng([seed, i, 1])` 定。H 和 NH 每一步的目标帧和噪声完全相同。10k 步 × 32 = 320,000 个样本，实际比例写进训练日志。
- 只用训练划分（0–29）。验证（30–34）只给探针用，测试（35–49）绝不出现。wine 组没有任何训练数据。

### 1.4 模型和训练（M3）

- 和 E7.1 完全相同（`$LL/code_cf` 的 `contextflow/e71_config.py`），只换数据：
  - 结构 `E71_MODEL`：B0 加三个上下文压缩器，`ctx_init="pretrained"`；从 B0 第 29999 步初始化；
  - batch 32，10k 步，cosine 学习率（warmup 500，2.5e-5 → 2.5e-6），AdamW 其余同 B0，seed 42，不用 EMA；
  - 只存第 5000、9999 步的检查点（E7.1 每个约 32 GB）；
  - `--fsdp_devices 4`，H 用 GPU 0–3，NH 用 4–7；照 `scripts/e71_train.sh`，每个模型一个新建的空 HOME，JAX 编译缓存不共用。
- 配置名 `e51_h`、`e51_nh`，检查点 `$R/outputs/checkpoints/e51_{h,nh}/run/`。`e71_config.py` 的 `LL_ROOT` 没设时默认指向 `$LL`。E5.1 的配置不能有这个默认值：`LL_ROOT` 没设或不在 `$E51` 下面就报错。
- 核对：
  - 参数报告：B0 的张量全部载入，新建的只有三个压缩器（E7.1：载入 51 个，新建 251 个，`REPORT_E71.md` 第 3 节）；
  - 第 0 步（`e71_step0` 加 `--data e51`）：空上下文和 B0 的损失、动作之差，不超过误差基准（B0 自己 batch 16 对 32）的 10 倍。E7.1 两者都是 0.0，因为 psnzm 上设了 `--xla_gpu_autotune_level=0`；记下本机的 `XLA_FLAGS`；
  - H 和 NH 的目标帧摘要每次都相同。
- 速度参照：E7.1 中位数 3.03 s/步，每个模型约 8.5 小时（`REPORT_E71.md` 第 3 节）。评测用第 9999 步，不按测试结果挑检查点。

### 1.5 离线探针（M4，只看 H，第 5000 和 9999 步）

- 照 `contextflow/e71_probe.py`：每一帧固定噪声和时间，算三种上下文下的流匹配损失；报告 (b) − (a)、(c) − (a) 和按场景 bootstrap 的 95% 区间；L1、L2 分开。只是诊断，不作为停下的条件。
- L1：验证场景里 g 的专家成功的每一帧（4,603 帧）。(a) 同一场景在 g 下的一次失败；(b) 同组另一个验证场景的一次尝试，在它的全部尝试里均匀抽，所以它完成的候选和 g 无关；(c) 空。
- L2：有失败的 76 个验证场景里补偿专家成功的帧（17,323 帧，按 `e51_index.json` 算），每 4 步取 1 帧。(a) 同一场景不补偿 B0 的一次失败；(b) 同一任务、别的初始状态、任意训练角度的 B0 失败；(c) 空。
- 等训练结束再跑：E7.1 在训练的卡上跑探针，NH 从 2.9 s/步降到 6.3 s/步。
- 用时（估计）：E7.1 的 5,993 帧在评测期间用了 4,717–5,691 s（`$LL/PROGRESS.md` E7.1 M4）。这里约 8,900 帧，每个检查点约 2–2.5 小时。

### 1.6 评测（M5）

- **测试场景**（候选和任务号由 `latent.resolve_group` 查）：
  - L1 训练过的组：bowl（N = 3，LIBERO-Goal 任务 1 的场景）、switch（N = 2，任务 7），初始状态 35–49，每个初始状态每种隐藏目标都测：45 + 30 = 75 个（场景，隐藏目标）；
  - L1 wine（N = 2，任务 2 的场景，候选 cabinet、rack）：没训练过，50 个初始状态都用，100 个；
  - L2：6 个任务 × 初始状态 35–49 × 5 个角度（训练角度和测试角度 15°、45°，都从 `e51_theta.json` 读；偶数号初始状态 +θ，奇数号 −θ），450 个；
  - 合计 625 个。
- L1 一律空指令（E5.0 测的就是空指令），`--l1_judge hidden --l1_hidden fixed:<隐藏目标>`：第一个满足的候选结束这次尝试，是隐藏目标才算成功。L2 用任务原文。
- **格子**：每个（条件，组和隐藏目标，或任务和角度）一个，共 37 个场景格子 × 下表的条件。都带 `--save_states 1 --seed 7 --replan_steps 5` 和颜色修正；bowl、switch、L2 用 `--init_offset 35 --num_trials 15`，wine 用 `--init_offset 0 --num_trials 50`。

| 条件 | 模型 | 运行方式 | 得到 | 次/场景 |
|---|---|---|---|---|
| `e51t_h` | e51_h 第 9999 步 | `--demo history --branches 1 --attempts 4 --save_context 1` | H、R | 7 |
| `e51t_nh` | e51_nh 第 9999 步 | `--demo history --history none --attempts 4` | NH | 4 |
| `e51t_b0` | B0 | `--history none --attempts 4` | R0 | 4 |
| `e51t_or` | B0 | L1 给隐藏目标的真实指令，判定仍是 hidden，加 `--save_context 1`；L2 `--compensate 1`；`--attempts 1` | Oracle 的 q | 1 |
| `e51t_ca` | e51_h 第 9999 步 | `--demo history --attempts 2 --context_bank <库>` | 对照 a | 2 |
| `e51t_cb`（只 L1） | e51_h 第 9999 步 | 同上，用成功库 | 对照 b | 2 |

- L1 的条件名不要用 `l1_<组>_<候选>`：`cells.cell_args` 会把第二段当成指令。例如用 `l1h_<组>_<隐藏目标>`。
- **次数**：H/R 4,375，NH 2,500，R0 2,500，Oracle 625，对照 a 1,250，对照 b 350，合计 11,600；另有 `e51t_repro` 35 次。
- **用时**（估计）：E7.1 M5 的 3,000 次用了 76 分钟（02:00:26–03:16:41，7 张卡、每卡 3 个进程，`$LL/PROGRESS.md` E7.1 M5），约 32 进程·秒一次；E5.1 数据准备 4,760 次用了 61 分钟（24 个进程，`REPORT_E51_DATA.md` 第 6 节），约 18.5 进程·秒一次。24 个进程跑 11,635 次，约 2.5–4.5 小时。
- **场景和复现**：
  - 初始状态 35–49 的场景，和 E5.0、`e51_curve` 里同号的不完全一样。家具的随机摆放用进程里全局 numpy 的随机数，第 1 次尝试也接着用评测的策略随机流，两者都取决于这个进程前面跑过几个初始状态（`$LL/outputs/report/REPORT.md` 第 1 节）。从 35 开始的进程和从 0 开始的不同。所有测试格子偏移相同，彼此之间场景相同。所以 Oracle 要在测试格子里重跑，不用 E5.0 的结果。
  - B0 的复现：`e51t_repro`（偏移 0，K = 1，参数同 E5.0）跑 L1 bowl 空指令初始状态 0–4，对 `$LL/outputs/eval/e50/l1_bowl_empty`；L2 30° 6 个任务初始状态 0–4，对 `e50/l2_t30`。wine 的偏移也是 0：R0 的第 1 次对 `e50/l1_wine_empty`，Oracle 对 `e50/l1_wine_{cabinet,rack}`。判定不同，轨迹应当相同（E5.0 里专家途中从没满足过别的候选）。比较选中的候选（L1）或成败（L2）、步数、查询次数、末端轨迹、场景哈希，都要逐个相同。
- **核对**（照 `e71_checks`，写 `outputs/report/e51t_checks.json`）：
  - 次数、初始状态、K、种子（运行器的规则；H、R 和对照的第 2 次是同一组种子）、指令、判定、隐藏目标、θ、补偿、模型和检查点、颜色修正、主机、GPU、版本不带 dirty；
  - 同一（任务，初始状态）在所有条件里场景哈希相同；
  - H 分支里上下文为空的尝试和 R 的同一次逐位相同（E7.1 是 340/340）；对照格子的第 1 次和 H 格子的第 1 次逐位相同；
  - L1：同一初始状态、不同隐藏目标的格子里，H/R 的第 1 次、R 分支、NH、R0 的轨迹逐个相同（隐藏目标没有进入策略的输入）；
  - B0 格子的设置和 E5.0 相同；Oracle 的 q 每个区块 ≥ 85%（L1 每个组；L2 每个角度 6 个任务合计）。E5.0 的参照：L1 专家 90–100%，补偿专家 45° 和 90° 都是 97%。

### 1.7 对照组和上下文库

- **共享第 1 次**：对照格子用 H 的模型、同样的场景和随机数，第 1 次是空上下文，应当和 H 格子的第 1 次逐位相同；第 2 次换成库里的上下文。只比第 2 次：在第 1 次失败的场景上，第 2 次成功的比例，和 H、R 的第 2 次按场景配对。
- **(a) 别的场景的失败**，隐变量和本场景无关：
  - L1（组 G，初始状态 i）：用 `np.random.default_rng([组号, i])` 在 G 的别的测试初始状态里均匀抽 i′，取 H 格子在 i′ 的第 1 次尝试。这次尝试在 G 的各隐藏目标格子里相同（第 1.6 节的核对），所以 i 的各隐藏目标用同一条上下文，它和隐藏目标无关。报告时按"上下文里完成的候选是不是本场景的隐藏目标"分开。
  - L2（任务，初始状态 i）：用 `np.random.default_rng([SUITE_CODE, 任务号, i])`，在同一任务、别的初始状态、5 个角度里 H 第 1 次失败的尝试中均匀抽一条。(任务, i) 的 5 个角度用同一条，所以它和本场景的 θ 无关。
- **(b) 成功当上下文**（只 L1，对应计划第 7.7 节的"成败标签对调"）：同一场景、同一隐藏目标的 Oracle 尝试。Oracle 那次没成功的场景，第 2 次给空上下文，分析时去掉，报告写个数。
- 计划里的"尝试顺序打乱"要上下文里有多次尝试，单次上下文做不了，不做；"空历史"就是 R。
- **代码**：
  - 运行器 `--save_context 1`：第 1 次尝试结束时，把交给 `set_history_arrays` 的那种数组存进 npz：两个相机在 `uniform_indices(T, 8)` 的 8 帧和下标、整条状态、整条指令。B0 也能用，但不调用 `set_history_arrays`。
  - 运行器 `--context_bank <文件>`（初始状态 → npz、数组前缀、来源格子）：第 k ≥ 2 次之前，用库里的这一条调用新方法 `HistoryPolicy.set_context_arrays`。它照给的尝试设上下文，不看成败；`set_history_arrays` 只用失败，成功的上下文进不去。记录里写库的条目。
  - `lib/e51_bank.py` 在 H 格子和 L1 Oracle 格子都有结果以后生成库。库文件不存在时，对照格子报错，不退回空上下文。

### 1.8 分析和贝叶斯参考（M6）

- 区块：L1 训练过的组（另按 bowl、switch 分开）、L1 wine、L2 训练角度、L2 15°、L2 45°。每个区块：
  - H、R、NH、R0 的 K = 1–4 累计成功率，按场景 bootstrap 2000 次的 95% 区间；条件成功率（Wilson）；Oracle 的 q；
  - 按场景配对的精确 McNemar，K = 2 和 K = 4：H–R、H–NH、H–R0、R–NH；对照 a、b 的第 2 次对 H、R 的第 2 次；
  - 累计和条件成功率只看第一次成功之前的尝试（E7.1 的规则）。
- L1 另外报告：R、NH、R0 第 1 次选了哪个候选（含 none）；第 k ≥ 2 次重选已经错过的候选的比例，分"重选最近一次的"和"重选更早的"。
- L1 离线标签：用保存的每步状态，在 CPU 上判全部 10 个 LIBERO-Goal 任务的 goal（照 `e71_analysis` 打子任务标签的做法：`model_xml` 重置，逐步设回状态），看 none 的尝试做了什么（第 1.9 节第一条）。
- **贝叶斯参考**：脚本按每个组实测的 q 和 N 算。模型同计划第 5.4 节：每次执行成功的概率是 q；执行完了没成功，就知道这个候选不对；执行失败什么也不排除。三条：
  - 记住全部失败的后验采样（计划的表）；
  - 只排除最近一次失败（单次上下文能做到的最好）；
  - 独立均匀重试；
  - 另外按 N = 5 再算一行（第 1.9 节第一条）。
  - 单元测试：脚本要复现计划第 5.4 节的表（例如 N = 2、q = 0.9：后验采样 45/90/99/100%，独立重试 45/70/83/91%）。起草时按同一模型算的"只排除最近一次"：N = 3、q = 0.9 是 30/60/77/87%；N = 3、q = 1 是 1/3、2/3、5/6、11/12；N = 2、q = 1 时和后验采样相同。
  - 报告写明：按实测的 q，R 若在候选之间均匀选，K = 2、4 时这三条参考之间各差多少。
- **G2**，原文照抄：
  - 计划第 7.7 节："L1 上 H 比 R 的 4 次累计高 ≥ 15 个点，并且和 Bayes 参考差距在 10 个点以内；对照组和 R 没有显著差别。"
  - 计划第 10 节："E5.1：L1 上 H 比 R 的 4 次累计高 ≥ 15 个点，对照组没有提升"。
  - 事先定的读法："L1"是训练过的两组（75 个场景），wine 和合在一起的结果另外报告；"Bayes 参考"是记住全部失败的后验采样，按组的 q、N 算，按场景数合并，另外报告和"只排除最近一次"的差距；"没有显著差别"是对照的第 2 次和 R 的第 2 次配对 McNemar p ≥ 0.05；"没有提升"是对照的第 2 次不高于 R。
  - 同样的比较在 K = 2 上也报告。
- 报告 `REPORT_E51_TRAIN.md` 和 `numbers_e51_train.json` 由脚本生成：设置和数据、训练和核对、探针、各区块的主表和曲线、配对检验、L1 的选择和重选、贝叶斯参考、对照、G2、实施中的决定和偏离、局限。

### 1.9 已知风险（照实报告，不为了让 H 赢去改设计）

- **空指令下可能分不清组**。bowl、switch、wine 的场景是同一个 LIBERO-Goal 布局，bddl 只有 language、obj_of_interest、goal 不同（`$R/lib/latent.py` 的说明）。起草时用 `torch.load` 读过 `/high_perf_store3/users/fuhu/shared/libero/LIBERO/libero/libero/init_files/libero_goal/` 里任务 1、7、2 的初始状态：标准化后最大的均值差，任务 1 对 7 是 0.42，1 对 2 是 0.25，任务 1 前后两半之间是 0.54。
  - 所以空上下文时模型学到的，可能是 5 种行为（bowl 3 种、switch 2 种）的混合。在 bowl 场景开炉子、开抽屉，按 bowl 组的判定只是 none。
  - 训练数据里没有"做了别组的事"的失败，H 看到这种上下文，可能接着做别组的另一件事。
  - E5.0 里 switch、wine 空指令记为 none 的 50 次、45 次，也可能是把碗放到了盘子上：这两组的判定不看碗（`L1Judge.check` 只判本组的候选），E5.0 没存状态，查不了。
  - 第 1.8 节的离线标签和 N = 5 的参考就是为了这件事。
- 上下文来自 B0 和专家（DPT 第一轮的数据），测试时却是 H 自己的失败。L2 里 H 的第 1 次可能往错的方向补偿，失败的样子和不补偿的 B0 不同。
- 无历史样本让第 1 次按先验做。L2 15° 时 H 的第 1 次可能不如 B0（E5.0 B0 在 15° 是 78%）。
- wine 的候选在训练里从没做过，wine 的结果可能接近 0。

## 2. 规则

- **只写 `$E51`**。`$LL`（包括 `$LL/code_cf`）、`$CF`、`$ZW/embodied_icl`、`$ZW/cappro` 和其他项目都只读；`$ZW/conda_envs` 只用不改，不装包。只读的仓库用 `git --no-optional-locks status` 查：普通的 `git status` 会临时建、删 `.git/index.lock`，改动只读仓库 `.git` 目录的时间戳（`$E51/PROGRESS.md` 18:50 那条）。
- **代码**（M1 第一步）：
  - `$R`：`git -C $R checkout -b e51_train e51`；`git -C $R fetch origin`（origin 就是 `$LL`，push 地址已经是 `DISABLED_no_push`）；`git -C $R merge --no-ff fc67abc`。fc67abc 是 E7.1 最后的版本（`$LL` 的 `e71_m1-9-gfc67abc`）。`$LL` 如果又有新提交，仍然只合并 fc67abc，记下来。
  - 冲突：`e71_m1` 以后两边都改过的只有 `lib/e71_data.py`（e51 改了 `LL` 默认值那一行；E7.1 改了说明、`write_attempt`、`replay_task`、`check`、`main`）和 `scripts/e71_train.sh`（e51 改了 `source` 那一行；E7.1 加了写版本的几行）。改动的位置不挨着，git 应能自动合并。`lib/cells.py` 只有 e51 改过。真有冲突时，保留 e51 的路径改动（`LL_ROOT`、自己的 `env.sh`）和 E7.1 的功能改动。
  - 合并后用 `grep` 确认，`lib`、`scripts`、`tests` 里指向 `zero-wam/libero_latent` 的只剩只读的 `LL_SRC`。
  - `$R/code_cf`：`git -C $R/code_cf remote add e71src $LL/code_cf`，`git -C $R/code_cf remote set-url --push e71src DISABLED_no_push`，`git -C $R/code_cf fetch --tags e71src`，`git -C $R/code_cf checkout -b e51_train a05e24a`（`$LL/code_cf` 分支 `e71` 的 HEAD，`e71_m1-1-ga05e24a`）。
  - 合并后、写新代码之前跑一遍原有测试：`scripts/unit_tests.sh` 预计 53 个（e51 的 52 个，`$E51/PROGRESS.md`；E7.1 在 `e71_m1` 之后加了 1 个，`$LL/PROGRESS.md` E7.1 M1 是 43 个、M6 是 44 个）；`scripts/e71_cf_tests.sh` 预计 49 个（E7.1 M6，约 17 分钟）。
- **改动的范围**：
  - 模型代码尽量是新增文件；`contextflow/config.py`、`data.py`、`model.py` 要和 ce84a63 逐字相同（`test_demo_swap.py` 检查）。
  - 运行器的改动不能改变不带新选项时的结果：E7.1 的 `test_policy_without_arrays_unchanged` 照样通过，第 1.6 节 B0 的复现逐个相同。
- **版本**：每次重放、训练、跑格子之前先提交，数据、检查点、结果里记的版本不能带 dirty。评测格子开跑以后到跑完，不改两个仓库里已跟踪的文件。M1 完成时 `$R` 和 `$R/code_cf` 各打 tag `e51_train_m1`。
- **不按测试结果调参**：设计、比例、配方、检查点（第 9999 步）、G2 的读法都在评测之前定好。看到结果以后只修 bug，修过的写进报告。
- **JAX 编译缓存**：不用共享的 `~/.cache/jax`。E7.1 的 CPU 测试从里面载入过算错的可执行文件（`$LL/PROGRESS.md` E7.1 M1"JAX 持久编译缓存的问题"）。`$R/env.sh` 已经把 HOME 设成 `$R/.cache/home`；训练和 code_cf 的测试每次用 `$R/.cache` 下新建的空 HOME（`e71_train.sh`、`e71_cf_tests.sh` 的做法）。
- 后台任务一律 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &`；运行时设 `PYTHONDONTWRITEBYTECODE=1`；git 命令用绝对路径；后台命令里也用绝对路径，不靠前面的 `cd`（E7.1 因此误写过 `$ZW/PROGRESS.md`）。
- 执行记录写 `$E51/PROGRESS_train.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境

- **机器**：t-20261129233922-d9r42-worker-0，8×H20。E5.1 数据准备 12-03 19:30 结束时 8 张卡空闲（`$E51/PROGRESS.md`）。
- **开始前确认**：
  - 8 张卡上没有别的计算进程。平台的 `keep_gpu_alive_8gpu.py --auto-pause` 不算：它在没有别的 GPU 进程时起占卡进程（每卡 2 GB），看到别的计算进程就停，别的进程消失 30 s 后才重启（`$ZW/cappro/PROGRESS_offload_p5wsv.md` 第 1 节）。
  - `$R/logs/driver.lock` 不存在。
  - 渲染自检 `$R/scripts/m0_egl.sh`：每卡同时 4 个进程，结果要是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173（`$E51/GOAL.md` 第 3 节）。它会覆盖 `logs/m0/` 和 `outputs/report/render_check_m0.json`，先备份到 `logs/train/m0/orig_backup/`。
  - 1 张卡不通过：从 `logs/m0/egl_good_gpus.txt` 去掉，它不做任何渲染（还可以训练），记下来接着做。2 张或更多不通过：停下来问我。
- 渲染一律 `CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，和自检的写法相同（E7.1 发现 EGL 和 CUDA 的编号不是同一套，`$LL/PROGRESS.md` E7.1 M2）。
- 评测每卡最多 3 个进程，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`；训练 0.9（`e71_train.sh`）；评测期间的探针用 `scripts/e71_gpu_job.sh`，`MEM=0.3`。
- **占用**（估计）：数据约 54 GB；检查点 4 个，每个约 32 GB（`$LL/PROGRESS.md` E7.1 M3）；评测的状态文件按 E5.1 数据准备的 4,760 次 507.8 MB（`REPORT_E51_DATA.md` 第 5.3 节）估计约 1.3 GB，上下文库约 2 GB。`$E51` 合计约 190 GB，超过 250 GB 停下来问我。
- **时间表**（估计）：M0 0.5 小时；M1 5–8 小时；M2 1–1.5 小时；M3 约 9 小时；M4 约 2.5 小时（和 M5 同时）；M5 3–5.5 小时；M6 约 2 小时。合计约 1–1.5 天，在 G2（12-13）之前有余量。

## 4. 代码（M1）

libero_latent 一侧（`$R/lib`、`$R/tests`）：
- 合并（第 2 节），单独一个提交。
- `multi_attempt.py`：
  - 交给 `set_history_arrays` 的动作改成交给 `env.step` 的指令 `a_env`。现在 `run_attempt` 里是 `T.l2.last_executed`，即旋转以后的，对 L2 不对；没有 θ 时两者相同。
  - `--save_context 1`、`--context_bank <文件>`（第 1.7 节）。
- `e51_data.py`：第 1.2 节的重放、核对、写数据、`index`、`check`（写 `outputs/report/e51_data_check.json`）、`policycheck`、`thumbs`。尽量调用 `e71_data` 的函数。要改的地方：结果从 E5.1 的格子读；L1 核对 goal 步而不是 `done`；动作用指令。
- `cells.py`：`e51t_*` 组和 `e51t_repro`（第 1.6 节）。角度从 `e51_theta.json` 读，读不到或不对就报错；对照格子的库文件不存在就报错。
- `e51_bank.py`（第 1.7 节）、`e51t_checks.py`（第 1.6 节）、`e51_goals.py`（L1 离线标签）、`e51_bayes.py`、`e51_analysis.py`、`e51t_report.py`（第 1.8 节；复用 `retry_stats`、`e71_analysis`）。

模型代码一侧（`$R/code_cf` 分支 `e51_train`）：
- `contextflow/e51_config.py`：`e51_h`、`e51_nh` 和 CPU 用的 debug 配置（第 1.4 节）。
- `contextflow/e51_data.py`：`E51Dataset`（第 1.3 节）。
- `contextflow/train.py`：配置有 `e51_dir` 时用 `E51Dataset`，照 E7.1 记类型计数和目标帧摘要，写参数报告；别的配置行为不变。
- `contextflow/history.py`：`HistoryPolicy.set_context_arrays`。
- `contextflow/e71_step0.py` 加 `--data e51`；`contextflow/e51_probe.py`（第 1.5 节）。

CPU 测试（新的都要通过，原有的照样通过）：
- **指令一致性**（第 1.1 节）：假环境、θ = 25°、带 `set_history_arrays` 的假策略。
  - 交给策略的动作等于策略的输出，也就是 npz 的 `aK_actions_policy`，不等于 `aK_actions_executed`；
  - 按 `e51_data` 的规则从 npz 做出的不补偿尝试，和运行器内存里的数组，给出逐位相同的 `attempt_context`；
  - 补偿尝试的目标等于 `latent.rotate_translation(aK_actions_policy, -θ)`，再转 θ 回到 `aK_actions_executed`（差 < 1e-12）；
  - 没有 θ 时和 E7.1 的测试结果一样。
- **库**：`--save_context` 存下的数组和内存里的数组给出相同的上下文；对照格子第 1 次是空上下文，第 2 次是库里那一条；设过库上下文再设空历史，缓存回到空上下文；从不选本初始状态；L1 一个初始状态的各隐藏目标是同一条，L2 一个 (任务, 初始状态) 的 5 个角度是同一条；生成两次结果相同；不带新选项时结果和以前逐位相同。
- **E51Dataset**：L1 的上下文只来自同一场景同一隐藏目标下的失败，L2 的只来自同一场景不补偿 B0 的失败；L1 的指令是空字符串；L2 的目标动作是补偿指令；只有训练划分；比例和第 1.3 节差 < 0.015（2 万个样本）；H 和 NH 每个样本的目标帧相同。
- debug 配置（fp32）空上下文和 B0 结构的输出差 < 1e-5（沿用 E7.1 的测试，换成 E5.1 的配置）。
- **格子参数**：每个 `e51t` 格子的模型、检查点、K、偏移、初始状态、指令、判定、隐藏目标、θ、补偿、`--branches`、`--history`、`--save_states`、`--save_context`、库文件。
- **贝叶斯参考**：第 1.8 节的数。
- **核对和统计**：在假结果上改坏场景、种子、上下文记录、分支、第 1 次尝试各一处，都能查出来；累计、条件、McNemar、L1 的选择和重选比例算得对。

## 5. 运行

- **M2**：`python -m e51_data run`（每个格子一个进程，按 `egl_good_gpus.txt` 分卡，每卡最多 3 个），再跑 `index`、`check`、`policycheck`、`thumbs`。
- **M3**：先在一张卡上做第 0 步核对。然后 `setsid nohup bash $R/scripts/e71_train.sh e51_h 0,1,2,3 >> $R/logs/train/m3/train_e51_h.log 2>&1 < /dev/null &`，NH 同样用 `4,5,6,7`。训练期间可以写、提交分析和报告的代码。
- **M4**：训练结束后，第 5000、9999 步的探针各用一张卡，和 M5 同时跑。
- **M5**：
  - 队列 `$R/logs/queue_train.txt` 先只放 `e51t_repro`，驱动 `python -m driver --queue $R/logs/queue_train.txt --per_gpu 3 --log_dir $R/logs/train/eval`；
  - 复现通过后追加主格子：`e51t_h` 在前（最长），然后 `e51t_or` 的 L1、其余 `e51t_or`、`e51t_nh`、`e51t_b0`；
  - `e51t_h` 和 L1 的 `e51t_or` 都有结果以后，`python -m e51_bank` 生成库，再追加 `e51t_ca`、`e51t_cb` 和一行 `#end`（先写临时文件再 `mv`）；
  - 全部有结果以后跑 `python -m e51t_checks`。
- **M6**：`e51_goals`、`e51_analysis`、`e51t_report`。

## 6. 里程碑和验收

- **M0 环境**：hostname；GPU 空闲；渲染自检通过（旧的自检文件已备份）；`$R` 在 `e51`（1c4479d）、`$R/code_cf` 在 `demo_swap_m1`，工作区干净；只读地记下 `$LL`（fc67abc）和 `$LL/code_cf`（a05e24a）的版本；记下 `XLA_FLAGS` 和磁盘剩余。
- **M1 代码**：合并提交；合并后的原有测试通过（预计 53 + 49）；第 4 节的代码和测试全部通过；`grep` 路径通过；两个仓库各打 tag `e51_train_m1`。
- **M2 数据**：
  - 3,500 次尝试全部重放，第 1.2 节的核对全部通过，写进 `e51_data_check.json`；
  - 目标帧、上下文的个数按划分和类型和 `e51_counts.json` 一致（第 1.2 节的数）；动作的核对通过；
  - policycheck 至少 3 次，全部逐位相同；
  - 数据里没有初始状态 ≥ 35 的场景；占用 ≤ 70 GB；
  - L1、L2 各 2 条目标轨迹的缩略图，看过画面正常。
- **M3 训练**：参数报告和第 0 步核对通过；两个模型训完 10k 步，没有 NaN，存了第 5000、9999 步；类型比例和第 1.3 节差 < 0.01；H 和 NH 的目标帧摘要每次都相同；记下损失曲线和速度。
- **M4 探针**：第 5000、9999 步，L1、L2 各一份结果。
- **M5 评测**：
  - `e51t_repro`、wine 的 R0 和 Oracle 和 E5.0 逐个相同；
  - 199 个格子（192 个测试格子加 7 个复现格子）都有结果，第 1.6 节的核对全部通过，Oracle 的 q 每个区块 ≥ 85%；
  - 库按第 1.7 节的规则生成，对照格子的上下文记录和库一致。
- **M6 报告**：`REPORT_E51_TRAIN.md` 和 `numbers_e51_train.json` 由脚本生成，逐条回答第 0 节的 4 个问题，按第 1.8 节给出 G2 的结论（达不到也照实写），写明局限。

## 7. 什么时候停下来问我

- GPU 被别的任务占着，或者渲染自检有 2 张或更多卡不通过。
- 重放有任何一次尝试的场景哈希、状态（不是逐位相同）、末端轨迹、goal 步或 `done` 对不上，或者 policycheck 不是逐位相同，查过版本、缓存和机器以后还解释不了。
- 第 0 步核对：空上下文和 B0 的差超过误差基准的 10 倍，并且找不到原因。
- 训练出现 NaN，或者比 E7.1（3.03 s/步）慢一倍以上。
- B0 的复现（`e51t_repro`、wine 的 R0 和 Oracle）有任何一个和 E5.0 不同。
- Oracle 在某个区块的 q 低于 85%。
- `$R/data/e51` 超过 70 GB，或者 `$E51` 超过 250 GB。
- 发现验证或测试场景进了训练数据。
- 结果和单元测试矛盾：H 空上下文的尝试和 R 不逐位相同；对照格子的第 1 次和 H 不同；L1 同一初始状态不同隐藏目标的格子里，H/R 的第 1 次、R、NH、R0 的轨迹不同。
- 要完成任务就必须往 `$E51` 以外写文件，或者改变 B0 的行为。

其他决定自己做，写进 `PROGRESS_train.md`。

## 8. 不在本任务范围内

- E5.2：历史怎么表示（计划第 6.3 节的历史块、多次尝试、原始帧、只给成败、模板语言）。
- 第二轮 on-policy 数据、仿真纠正、critic、E5.3。
- LIBERO-90 挖出的 L1 组；中性句指令；L2 末端误差随尝试次数的变化。
- 对 `$LL`、`$CF` 和其他项目的任何修改。

## 附：goal 文本

在 d9r42 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/latent_e51/GOAL_train.md 在本机（d9r42）做 E5.1 的训练和评测：在 latent_e51/ll 上从 e51 开 e51_train 分支，合并 libero_latent 的 fc67abc（E7.1 最后的版本）；latent_e51/ll/code_cf 从 libero_latent/code_cf 取 a05e24a，开 e51_train 分支。M0 环境检查（8 卡空闲、渲染自检）；M1 写代码和 CPU 测试（运行器交给策略的是旋转前的指令、--save_context、--context_bank、E5.1 数据重放、E51Dataset、e51_h 和 e51_nh 配置、cells 的 e51t 组、上下文库、核对、贝叶斯参考、分析和报告），两个仓库打 tag e51_train_m1；M2 用 E7.1 的方法重放 E5.1 训练和验证场景的全部尝试并渲染，逐位核对状态，做 policycheck；M3 照 E7.1 的配方从 B0 训练 e51_h 和 e51_nh（10k 步，H 用 GPU 0–3，NH 用 4–7），核对参数报告和第 0 步；M4 验证场景上的离线探针；M5 在测试场景（L1 bowl、switch 初始状态 35–49 的每种隐藏目标，wine 0–49，L2 6 个任务 35–49 × 5 个角度）上评测 H/R、NH、R0、Oracle 和两个对照，核对复现和场景；M6 写 latent_e51/ll/outputs/report/REPORT_E51_TRAIN.md，逐条回答第 0 节的 4 个问题，按第 1.8 节事先定的读法给出 G2 的结论。完成标准：第 6 节的里程碑全部通过验收，每个数字都能追溯到结果文件。执行记录写 latent_e51/PROGRESS_train.md。只写 latent_e51 目录；libero_latent（含 code_cf）、contextflow_pi05、embodied_icl、cappro 等都只读；验证和测试场景绝不进训练；不按测试结果调参。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
