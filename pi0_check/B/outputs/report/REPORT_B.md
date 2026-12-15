# pi0_check B：用我们的代码训的两个只给指令的 π0（B36、B32）

本报告由 `python pi0_check/B/scripts/make_report_b.py` 生成（2026-12-06 07:22:00 UTC）。每个数字都读自 `pi0_check/B/outputs/`、`pi0_check/B/logs/` 下的文件，或任务书第 1 节列出的已有结果文件（relayout 的 b0h 格子、contextflow_pi05 的 B0 训练任务格子、`contextflow_pi05/GOAL.md` 第 49 行的论文数），文件路径写在每节末尾和 `outputs/report/numbers_b.json` 里。任务书 `pi0_check/GOAL.md` 第 4 节，执行记录 `pi0_check/B/PROGRESS.md`。

## 1. 设置

| 项目 | B36（`pc_b36`） | B32（`pc_b32`） | B0（`b0`，已有） |
|---|---|---|---|
| 底座 | π0（`pi05=False`），pi0_base | 同左 | π0.5，pi05_base |
| 训练任务 | text 划分 36 个（1516 条，251,068 帧） | 官方 32 个（1350 条，223,060 帧） | text 划分 36 个 |
| 状态 | 连续，动作专家的一个 token（`state_proj`） | 同左 | 离散成 256 档文字放进提示词 |
| 时间条件 | 和动作 token 拼接后过 MLP（`action_time_mlp_in/out`） | 同左 | adaRMS |
| 提示词 | π0 格式（不含状态），最长 48 token | 同左 | π0.5 格式（含状态），最长 128 |
| 数据、归一化 | `contextflow_pi05/data/libero4`（224×224）；分位数归一化，`contextflow_pi05/data/norm_stats.json`（36 个任务的绝对动作，B32 也用它，不重算） | 同左 | 同左 |
| loss、动作 | 前 7 维，H = 50，动作专家 gemma_300m，SigLIP 也训练，openpi 的图像增强 | 同左 | 同左 |
| 配方 | 30k 步，batch 32，cosine（warmup 1000，峰值 2.5e-5，30k 降到 2.5e-6），AdamW（openpi 默认，梯度裁剪 1.0），无 EMA，seed 42 | 同左 | 同左 |
| 训练 | 4 张 H20（GPU 0–3），FSDP 4 | 4 张 H20（GPU 4–7），FSDP 4 | 8 张卡 |

和 `b0` 配置逐字段比（`contextflow/config.py`，脚本读配置对象得出；其余字段全部相同）：

| 配置 | 模型字段（b0 → 这个配置） | 训练字段（b0 → 这个配置） |
|---|---|---|
| `pc_b36` | `max_token_len` 128 → 48；`pi05` True → False；`discrete_state_input` True → False；`continuous_state` False → True | `name` b0 → pc_b36；`init_params` /high_perf_store3/users/fuhu/shared/models/pi05_base/params → /high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params；`splits_path` /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json → /high_perf_store3/users/fuhu/zero-wam/pi0_check/B/data/splits.json |
| `pc_b32` | `max_token_len` 128 → 48；`pi05` True → False；`discrete_state_input` True → False；`continuous_state` False → True | `name` b0 → pc_b32；`init_params` /high_perf_store3/users/fuhu/shared/models/pi05_base/params → /high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params；`split` text → official32；`splits_path` /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json → /high_perf_store3/users/fuhu/zero-wam/pi0_check/B/data/splits.json |

- 代码：`pi0_check/B/code`（contextflow_pi05/code 的克隆，分支 `pi0_check`，从 ce84a63 开出），训练和评测用 tag `pc_b_m1`（c000691）；当前 `git describe`：`pc_b_m1`。评测外挂 `layout_eval` 是 layout_test 的 tag `layout_m1`。
- 机器：t-20261203020019-p5wsv-worker-0；渲染自检 8 张卡都是 top_sum 17989059、wrist_sum 18617173（all_identical = True，`outputs/report/render_check.json`）。
- 32 个任务的核对（`outputs/report/splits_check.json`）：官方 `LIBERO_UNSEEN_TASKS` 对应 task_index [1, 5, 10, 17, 25, 28, 35, 36]；32 个任务的指令和 40 个任务去掉这 8 条逐字相同 = True。

- 归一化统计量：B36、B32 都直接用 `contextflow_pi05/data/norm_stats.json`（B0 的，按 36 个训练任务的绝对动作算的分位数），不重算；B32 的训练任务少 4 个，统计量仍是 36 个任务的（任务书第 4.3 节）。官方客户端对我们的客户端只在 A 做（A32），B 没有这一项。

**训练**

| 模型 | 第 0 步 loss | 最后记录的步 | 最后 1000 步平均 loss | 中位 s/步 | 墙钟时间（小时） | 日志 |
|---|---|---|---|---|---|---|
| B36 | 0.3682 | 29950 | 0.0301（29000–29999） | 1.7 | 14.5 | `logs/train_pc_b36.log` |
| B32 | 0.4106 | 29950 | 0.0273（29000–29999） | 1.7 | 14.4 | `logs/train_pc_b32.log` |

测速（M1，两个模型同时各跑 200 步，`logs/speed_pc_b36.log`、`logs/speed_pc_b32.log`）：中位 1.7 / 1.7 s/步；每张卡显存峰值 35,121 MiB（`logs/speed_gpu.csv`，15 s 采样）。30k 步的正式训练见上表。

训练日志解析后存在 `outputs/report/train_logs.json`（每 50 步的 loss 和梯度范数、起止时间、步速、测速），上表、测速和 loss 曲线都读自它的来源日志 `logs/train_pc_b3*.log`、`logs/speed_*.log`。

![训练 loss](figures/b_train_loss.png)

**第 0 步核对**（`outputs/report/step0_check.json`，`scripts/step0_check.py`，CPU float32）：pi0_base 按训练的做法装进 B36 的 π0 路径和 openpi 的 `pi0.Pi0(Pi0Config(pi05=False))`，B36 训练第 0 步的那一批数据（32 个样本），同一个 rng：

| 量 | 我们 | openpi（LIBERO 输入，3 个相机，第 3 个 mask 掉） | 最大差 | openpi（只给 2 个相机）对我们的最大差 |
|---|---|---|---|---|
| 前 7 维 loss（不增强） | 0.387385398 | 0.387385398 | 3.8e-06 | 0.0e+00 |
| 速度 v_t | — | — | 6.2e-06（最大绝对值 5.93） | 0.0e+00 |
| `sample_actions`（10 步） | — | — | 5.7e-05（最大绝对值 3.39） | 0.0e+00 |

- loss 一致（< 1e-5）。openpi 在 LIBERO 上多一个全零、mask 掉的相机，它只改变 float32 归约的长度：openpi 自己 3 个相机对 2 个相机的 `sample_actions` 也差 5.7e-05；只给 2 个相机时（和我们相同的 token 序列）三项都逐位相同。
- 带训练图像增强的第 0 步 loss：CPU float32 0.3651；训练日志（GPU bf16）0.3682。

## 2. π0 路径的测试（第 4.2 节）

`contextflow/tests/`（CPU，`outputs/report/pi0_path_tests.log`，2026-12-05 06:50:18 t-20261203020019-p5wsv-worker-0 code pc_b_m1）：22 passed, 6983 warnings。

| 测试 | 结果 |
|---|---|
| 等价（dummy 尺寸，float32，openpi `pi0.Pi0(pi05=False)` 的参数原样装进我们的模型） | 最大差：v_t 1.7e-06，前 7 维 loss 1.4e-06，32 维 loss 1.2e-06，`sample_actions` 7.2e-07（都要求 < 1e-5） |
| 分词（40 个任务的指令，加 butter 和空指令） | 42 条和 openpi π0 的 `TokenizePrompt(PaligemmaTokenizer(48))` 逐位相同，有效 token 2–21 个，没有截断 |
| 加载 pi0_base（真实权重，CPU） | pi0_base 50 个数组、3.238B 参数；模型 50 个数组；只在模型里 []，只在 pi0_base 里 []，形状不同 []；训练初始化后 50 个数组（['float32']）有 0 个和 pi0_base 不同 |
| B0 不变（对 ce84a63） | 配置、数据集样本、策略输入、真实尺寸模型带增强的 loss 和 `sample_actions` 逐位相同 |
| 推理 | `ContextFlowPolicy`（`--config pc_b36 / pc_b32`）对训练帧构造的输入和训练样本逐位相同；`debug_pc` 训练 3 步、存、加载、推理 |
| 官方 fork（可选） | 同样的参数放进 `cf_official/code_official` 的 `pi0.Pi0`（另一个进程、另一个环境），`sample_actions` 最大差 9.5e-07 |

## 3. 协议复核（第 4.5 节）

B0 第 29999 步，用本机和 `pi0_check/B/code` 重跑 relayout 的 b0h 的 S2、O2 两格，逐次对照（`outputs/report/protocol_recheck.json`）：

| 格子 | b0h | 重跑 | 差 | 成败相同 | 步数相同 | 第一次合夹爪的步数相同 | 完全相同的试验 |
|---|---|---|---|---|---|---|---|
| S2 | 14/50 | 14/50 | 0 | 50/50 | 50/50 | 50/50 | 50/50 |
| O2 | 4/50 | 4/50 | 0 | 50/50 | 50/50 | 50/50 | 50/50 |

b0h 在 t-20261129224425-xl5lq-worker-0 上用 relayout 代码 f6ca429 跑；重跑在 t-20261203020019-p5wsv-worker-0，代码 6934a19。差不超过 8 次的要求：通过。

## 4. B0 的小检查（第 4.6 节，现有的 `--config b0`，只用到 `--instruction`）

| 检查点 | 指令 | S1 | S2 | O1 | O2 | 文件 |
|---|---|---|---|---|---|---|
| 10000 | true | 8/50 [8, 29] | 12/50 [14, 37] | 0/50 [0, 7] | 25/50 [37, 63] | `outputs/eval/b0/10000/true/<suite>/task_XX.json` |
| 20000 | true | 5/50 [4, 21] | 9/50 [10, 31] | 0/50 [0, 7] | 7/50 [7, 26] | `outputs/eval/b0/20000/true/<suite>/task_XX.json` |
| 29999 | butter | — | — | 0/50 [0, 7] | 13/50 [16, 40] | `outputs/eval/b0/29999/butter/<suite>/task_XX.json` |
| 29999 | empty | — | — | 0/50 [0, 7] | 43/50 [74, 93] | `outputs/eval/b0/29999/empty/<suite>/task_XX.json` |

第 29999 步 `true` 的已有结果（b0h）和去向见第 5、6 节。

## 5. 成功次数（每格 50 次，[ ] 是 Wilson 95% 区间，%）

### 5.1 留出任务，`true` 指令

| 模型 | 检查点 | S1 | S2 | O1 | O2 | Spatial | Object | 合计 |
|---|---|---|---|---|---|---|---|---|
| 论文 π0 | — | 26/50 | 0/50 | 23/50 | 40/50 | 26/100 | 63/100 | 89/200 |
| B0 | 10000 | 8/50 [8, 29] | 12/50 [14, 37] | 0/50 [0, 7] | 25/50 [37, 63] | 20/100 [13, 29] | 25/100 [18, 34] | 45/200 [17, 29] |
| B0 | 20000 | 5/50 [4, 21] | 9/50 [10, 31] | 0/50 [0, 7] | 7/50 [7, 26] | 14/100 [9, 22] | 7/100 [3, 14] | 21/200 [7, 16] |
| B0 | 29999 | 9/50 [10, 31] | 14/50 [17, 42] | 0/50 [0, 7] | 4/50 [3, 19] | 23/100 [16, 32] | 4/100 [2, 10] | 27/200 [9, 19] |
| B36 | 10000 | 35/50 [56, 81] | 2/50 [1, 13] | 0/50 [0, 7] | 6/50 [6, 24] | 37/100 [28, 47] | 6/100 [3, 12] | 43/200 [16, 28] |
| B36 | 20000 | 26/50 [39, 65] | 0/50 [0, 7] | 7/50 [7, 26] | 13/50 [16, 40] | 26/100 [18, 35] | 20/100 [13, 29] | 46/200 [18, 29] |
| B36 | 29999 | 7/50 [7, 26] | 1/50 [0, 10] | 2/50 [1, 13] | 3/50 [2, 16] | 8/100 [4, 15] | 5/100 [2, 11] | 13/200 [4, 11] |
| B32 | 10000 | 41/50 [69, 90] | 0/50 [0, 7] | 14/50 [17, 42] | 26/50 [39, 65] | 41/100 [32, 51] | 40/100 [31, 50] | 81/200 [34, 47] |
| B32 | 20000 | 27/50 [40, 67] | 7/50 [7, 26] | 30/50 [46, 72] | 35/50 [56, 81] | 34/100 [25, 44] | 65/100 [55, 74] | 99/200 [43, 56] |
| B32 | 29999 | 28/50 [42, 69] | 8/50 [8, 29] | 11/50 [13, 35] | 36/50 [58, 83] | 36/100 [27, 46] | 47/100 [38, 57] | 83/200 [35, 48] |

![留出任务随检查点的变化](figures/b_steps.png)

B0 第 29999 步是 relayout 的 b0h（`relayout/outputs/eval/b0h/none/<suite>/task_XX.json`），第 10000、20000 步是本任务的 B0 小检查（任务书第 4.6 节，本报告第 4 节）。

### 5.2 训练任务门槛（第 29999 步，`true`，门槛 TS1 + TS2 + TO1 + TO2 ≥ 140/200）

| 模型 | TS1 | TS2 | TO1 | TO2 | 合计 | 过门槛 |
|---|---|---|---|---|---|---|
| B0 | 50/50 [93, 100] | 47/50 [84, 98] | 48/50 [87, 99] | 46/50 [81, 97] | 191/200 [92, 98] | 是 |
| B36 | 50/50 [93, 100] | 43/50 [74, 93] | 46/50 [81, 97] | 47/50 [84, 98] | 186/200 [89, 96] | 是 |
| B32 | 50/50 [93, 100] | 44/50 [76, 94] | 48/50 [87, 99] | 47/50 [84, 98] | 189/200 [90, 97] | 是 |

B0 的训练任务格子是 contextflow_pi05 的（`contextflow_pi05/outputs/eval/b0/<suite>/task_XX.json`，它报告的第 6 节，没有颜色修正）；B36、B32 用本任务的协议（带颜色修正）。TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4。

### 5.3 换指令（第 29999 步，O1、O2）

“成功”仍是原任务的判定（O1：牛奶进篮子；O2：番茄酱罐进篮子）；黄油进篮子的次数见第 6 节去向表的“进篮子”。

| 模型 | 指令 | O1 | O2 | Object |
|---|---|---|---|---|
| B0 | true | 0/50 [0, 7] | 4/50 [3, 19] | 4/100 [2, 10] |
| B0 | butter | 0/50 [0, 7] | 13/50 [16, 40] | 13/100 [8, 21] |
| B0 | empty | 0/50 [0, 7] | 43/50 [74, 93] | 43/100 [34, 53] |
| B36 | true | 2/50 [1, 13] | 3/50 [2, 16] | 5/100 [2, 11] |
| B36 | butter | 29/50 [44, 71] | 0/50 [0, 7] | 29/100 [21, 39] |
| B36 | empty | 2/50 [1, 13] | 31/50 [48, 74] | 33/100 [25, 43] |
| B32 | true | 11/50 [13, 35] | 36/50 [58, 83] | 47/100 [38, 57] |
| B32 | butter | 38/50 [63, 86] | 0/50 [0, 7] | 38/100 [29, 48] |
| B32 | empty | 3/50 [2, 16] | 2/50 [1, 13] | 5/100 [2, 11] |

## 6. 去向（第 29999 步，O1、O2，三种指令）

每格 50 次：第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类），抓起了什么（`lifted`，抬高超过 5 cm），什么进过篮子（`goal_predicates` 在某一步为真）。读自各格的 `task_XX.layout.json`。

| 模型 | 任务 | 指令 | 合夹爪时最近的物体 | 抓起 | 进篮子 |
|---|---|---|---|---|---|
| B0 | O1 | true | 奶油奶酪 50 | 奶油奶酪 50 | 奶油奶酪 50 |
| B0 | O1 | butter | 奶油奶酪 36，黄油 14 | 奶油奶酪 36，黄油 14 | 奶油奶酪 35，黄油 11 |
| B0 | O1 | empty | 奶油奶酪 49，黄油 1 | 奶油奶酪 49，黄油 1 | 奶油奶酪 49，黄油 1 |
| B0 | O2 | true | 牛奶 46，番茄酱罐 4 | 牛奶 41，番茄酱罐 4 | 牛奶 39，番茄酱罐 4 |
| B0 | O2 | butter | 黄油 18，番茄酱罐 17，烧烤酱 11，牛奶 3，橙汁 1 | 黄油 27，番茄酱罐 14，牛奶 4，烧烤酱 2 | 黄油 18，番茄酱罐 13，烧烤酱 2，牛奶 2 |
| B0 | O2 | empty | 番茄酱罐 48，没合夹爪 1，橙汁 1 | 番茄酱罐 47 | 番茄酱罐 43 |
| B36 | O1 | true | 奶油奶酪 30，牛奶 18，黄油 2 | 奶油奶酪 31，牛奶 10，黄油 2 | 奶油奶酪 26，黄油 2，牛奶 2 |
| B36 | O1 | butter | 牛奶 50 | 牛奶 29，奶油奶酪 1 | 牛奶 29 |
| B36 | O1 | empty | 奶油奶酪 34，牛奶 10，番茄酱罐 4，巧克力布丁 2 | 奶油奶酪 27，牛奶 5，巧克力布丁 1，番茄酱罐 1 | 奶油奶酪 21，牛奶 2 |
| B36 | O2 | true | 牛奶 22，番茄酱罐 19，没合夹爪 9 | 牛奶 19，番茄酱罐 6 | 牛奶 17，番茄酱罐 3 |
| B36 | O2 | butter | 牛奶 50 | 牛奶 42 | 牛奶 40 |
| B36 | O2 | empty | 番茄酱罐 45，没合夹爪 2，烧烤酱 1，黄油 1，牛奶 1 | 番茄酱罐 35，黄油 1，牛奶 1 | 番茄酱罐 31，黄油 1，牛奶 1 |
| B32 | O1 | true | 牛奶 30，奶油奶酪 16，黄油 4 | 牛奶 20，奶油奶酪 18，黄油 2 | 奶油奶酪 16，牛奶 11，黄油 1 |
| B32 | O1 | butter | 牛奶 50 | 牛奶 43 | 牛奶 38 |
| B32 | O1 | empty | 奶油奶酪 43，牛奶 5，没合夹爪 1，黄油 1 | 奶油奶酪 36，牛奶 4 | 奶油奶酪 32，牛奶 3 |
| B32 | O2 | true | 番茄酱罐 47，没合夹爪 2，橙汁 1 | 番茄酱罐 40 | 番茄酱罐 36 |
| B32 | O2 | butter | 牛奶 50 | 牛奶 38 | 牛奶 29 |
| B32 | O2 | empty | 番茄酱罐 41，牛奶 6，没合夹爪 3 | 番茄酱罐 12，牛奶 9 | 牛奶 2，番茄酱罐 2 |

按第 6 节问题 6 的规则（`true` 时离目标最近 ≥ 50% 且 `butter` 时离黄油最近 ≥ 50% 为“按物体名找目标”；三种指令最常去的是同一个物体、比例两两相差不到 20 个百分点为“不看物体名”）：

| 模型 | 任务 | `true` 离目标最近 | `butter` 离黄油最近 | 三种指令最常去的物体 | 该物体的比例（true / butter / empty） | 判定 |
|---|---|---|---|---|---|---|
| B0 | O1 | 0% | 28% | 奶油奶酪 / 奶油奶酪 / 奶油奶酪 | 100% / 72% / 98%（同一个物体，最多差 28 个百分点） | 其他 |
| B0 | O2 | 8% | 36% | 牛奶 / 黄油 / 番茄酱罐 | 92% / 6% / 0%（不是同一个物体，最多差 92 个百分点） | 其他 |
| B36 | O1 | 36% | 0% | 奶油奶酪 / 牛奶 / 奶油奶酪 | 60% / 0% / 68%（不是同一个物体，最多差 68 个百分点） | 其他 |
| B36 | O2 | 38% | 0% | 牛奶 / 牛奶 / 番茄酱罐 | 44% / 100% / 2%（不是同一个物体，最多差 98 个百分点） | 其他 |
| B32 | O1 | 60% | 0% | 牛奶 / 牛奶 / 奶油奶酪 | 60% / 100% / 10%（不是同一个物体，最多差 90 个百分点） | 其他 |
| B32 | O2 | 94% | 0% | 番茄酱罐 / 牛奶 / 番茄酱罐 | 94% / 0% / 82%（不是同一个物体，最多差 94 个百分点） | 其他 |

## 7. B 内部的比较（第 29999 步，`true`，Object 100 对为主）

按（任务，初始状态）配对，双侧精确 McNemar；判定照第 6 节：差 ≥ 20 次且 p < 0.01 为高于 / 低于，差 < 10 次且 p ≥ 0.05 为没有明显差别，其他为不确定。

| 比较 | 范围 | 前者 | 后者 | 差 | 只有前者成功 | 只有后者成功 | p | 判定 |
|---|---|---|---|---|---|---|---|---|
| B36 对 B0（问题 2（底座）） | Object | 5/100 | 4/100 | +1 | 5 | 4 | 1 | 没有明显差别 |
| B36 对 B0（问题 2（底座）） | Spatial | 8/100 | 23/100 | -15 | 6 | 21 | 0.0059 | 不确定（补充） |
| B36 对 B0（问题 2（底座）） | 4 个任务 | 13/200 | 27/200 | -14 | 11 | 25 | 0.029 | 不确定（补充） |
| B32 对 B36（问题 4（训练任务）） | Object | 47/100 | 5/100 | +42 | 44 | 2 | 3.1e-11 | 高于 |
| B32 对 B36（问题 4（训练任务）） | Spatial | 36/100 | 8/100 | +28 | 30 | 2 | 2.5e-07 | 高于（补充） |
| B32 对 B36（问题 4（训练任务）） | 4 个任务 | 83/200 | 13/200 | +70 | 74 | 4 | 1.0e-17 | 高于（补充） |

只有 Object 进结论（第 6 节）；Spatial 和 4 个任务合计只作补充。合并报告里另有问题 3、5（A32、A40）。

B 这一侧的结果：底座（问题 2）B36 对 B0 是“没有明显差别”（Object 5 对 4，p = 1）；训练任务（问题 4）B32 对 B36 是“高于”（47 对 5，p = 3.1e-11）。

## 8. 核对

- `outputs/report/cells_check_recheck.json`（`scripts/check_cells.py recheck`）：2/2 格通过（50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置和检查点、指令条件和实际发给模型的指令、颜色修正、代码版本）。
- `outputs/report/cells_check_b0_small.json`（`scripts/check_cells.py b0_small`）：12/12 格通过（50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置和检查点、指令条件和实际发给模型的指令、颜色修正、代码版本）。
- `outputs/report/cells_check_m3.json`（`scripts/check_cells.py m3`）：40/40 格通过（50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置和检查点、指令条件和实际发给模型的指令、颜色修正、代码版本）。

## 9. 文件

- 结果：`pi0_check/B/outputs/eval/<b36|b32|b0>/<步数>/<true|butter|empty>/<suite>/task_XX.json` 和 `.layout.json`；协议复核 `outputs/eval/b0h_recheck/29999/true/`；B0 第 29999 步 `true`：`relayout/outputs/eval/b0h/none/`、`contextflow_pi05/outputs/eval/b0/`。
- 检查点：`pi0_check/B/outputs/checkpoints/<pc_b36|pc_b32>/run/<10000|20000|29999>`。训练日志 `pi0_check/B/logs/train_<pc_b36|pc_b32>.log`。
- 本报告的数字：`outputs/report/numbers_b.json`；图：`outputs/report/figures/`。
