# 任务书：示范里放哪一段——上下文索引的对比（ContextFlow 的均匀取帧 vs 按阶段对齐）

2026-12-08 写，给 t-20261203020019-p5wsv（下称 p5wsv）上的 goal 会话使用。单机完成，不依赖别的机器。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$CI=$ZW/ctx_index`（本任务，只有本会话写）
- `$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`，`$CO=$ZW/cf_official`，`$DS=$ZW/demo_swap`，`$VA=$ZW/vlm_critic/A`
- `$SH=/high_perf_store3/evad-autolabeling/fuhu/shared`（LIBERO 代码和素材、模型、LeRobot 数据）。**旧目录 `/high_perf_store3/users/fuhu/shared` 从 2026-12-08 起不能用**，任何进程都不读它（第 2 节）。`/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/` 下的 `physical-intelligence/libero` 等是指向旧目录的软链接，也不能用；LeRobot 数据用 `$SH/datasets/libero_lerobot`。两边内容逐个文件相同（`$ZW/reports/shared_migration_check_20261208/`）。

## 0. 目标

我们所有 ContextFlow 式的模型（CF\*、CF\*+DS、relayout 的 rl_\* 各版、video_icl）给示范的方式都照 ContextFlow：整条示范按时间均匀取 8 帧图像、128 步状态和 128 步动作，每一步推理看到的都是同一份（第 1.1 节）。VICTR（arXiv:2611.08698）和 ICI-VLA（arXiv:2609.07581）只把和当前执行阶段对应的那一段示范放进上下文，两篇都报告这个选择影响很大（第 1.2 节）。本任务在我们自己的模型和评测协议上回答：示范里放哪一段，会不会改变留出任务的成功率。

做法：结构、数据、训练步数、示范 token 数都不变，只换"从示范里取哪几帧、哪几步"（下称**索引**）。四种索引（第 3.1 节）：
- **U**：ContextFlow 的均匀索引（CF\* 就是它，已有结果）；
- **K**：按夹爪事件取 8 个关键帧，步还是均匀的（`$ZW/embodied_icl/ICML2027_PLAN.md` 第 275 行提过"按子目标边界取 8 帧"，没做过）；
- **L**：只放当前阶段附近的局部窗口，每次推理按对齐位置重取；
- **GL**：U 的全部内容再加一个局部窗口。

要回答的问题（判定规则在第 6 节，评测之前定好）：
1. 只换索引，K、L、GL 在留出任务（S1 S2 O1 O2，各 50 次）上，不动和挪 10 cm 时比 U（CF\*：138/200、68/200）高还是低？
2. 按阶段对齐以后，模型是更依赖还是更少依赖重放示范轨迹？看挪 10 cm 时第一次合夹爪离老位置更近的比例（CF\* 0.477，开环重放 0.975）、"去老位置而失败"的次数，以及把示范动作换成配对任务的以后成功率掉多少。
3. 对齐信号有多重要：模型用夹爪阶段（`phase`）训练，测试时换成只按步数、末端状态最近（relayout 的 `replay_state` 规则）、DINOv2 画面最近（RICL / VICTR 的视觉检索），成功率变多少？各种信号的对齐误差多大？
4. 第 1 题的结论在第二个训练种子上是否成立？换到我们的解耦配方 v9（`rl_mate_nat_shf`）上是否成立？
5. 结论：主模型要不要换索引，论文里这一点怎么写。

**完成标准**：
- 第 8 节的里程碑全部通过验收；
- `$CI/outputs/report/REPORT.md`、图片内嵌的 `REPORT_inline.md` 和 `numbers.json` 由脚本生成，按第 6 节逐条回答上面 5 个问题（我这边只能看 md）；
- 每个数字都能追溯到 `$CI/outputs/` 下的文件，或者第 1 节列出的已有结果文件。

## 1. 背景（已核实）

### 1.1 现在的索引

- **训练**：`contextflow/data.py`（`$CF/code`、`$RL/code` 里相同）的 `demo_arrays` 用 `uniform_indices(L, n) = round(linspace(0, L−1, n))` 取 8 帧（俯视、腕部各 8 张）和 128 步状态、动作；示范是同一任务里随机取的另一条回合。`CFDataset`（`contextflow/data.py`）和 relayout 的 `LayoutPairDataset`（`relayout/data.py` 第 225 行）都通过 `demo_arrays` 取示范，所以索引只在这一个函数里。
- **推理**：`contextflow/policy.py` 的 `set_task` 对每个任务算一次示范的 KV 缓存，整个回合都用它。示范固定是 A8 示范（该任务 LeRobot 回合号最小的一条）：S1 1278（101 步）、S2 1280（107）、O1 814（175）、O2 821（132）、TO1 807（143）、TO2 808（148）。
- **模型**（`contextflow/model.py`）：示范图像先过 SigLIP，再由 Perceiver 压缩器压成每路相机 32 个 token；状态、动作各压成 32 个 token；一共 128 个示范 token，和帧数、步数无关。压缩器的时间位置编码是可学习的表 `Perceiver.pos`，长度等于帧数 / 步数（长度不同时线性插值）。
- **官方 ContextFlow** 也是整条均匀取，`np.linspace(0, num_frames − 1, num, dtype=int)`（向下取整，`$CO/GOAL.md` 第 1.2 节）。
- 搜过的代码（`$CF/code`、`$RL/code`、`$LT/code_cf`、`$ZW/video_icl/code*`）都只有 `uniform_indices` 这一种取法。

### 1.2 两篇论文

**VICTR**（arXiv:2611.08698v2，2026-11-10，NYU；项目页 https://ai4ce.github.io/VICTR/ 说放了代码；arXiv HTML 版的全文文本存在 `$CI/refs/victr_2611.08698v2.txt`）
- 上下文：一个块 = 块起点的 3 路图像和本体状态 + 这个块的动作（FAST token）。每个任务给 10 条示范，切成和策略动作块对齐的块，建块级的键值库。
- 检索：每一步用 IC-VFE 估计当前进度，取进度最接近的一个块。对照：只用视觉（RICL 的做法，DINOv2 特征 L2 最近）；视觉 + 进度（两个距离各自标准化后相加）。
- IC-VFE：冻结的 Gemma 3 4B 视觉编码器 + Gemma 3 270M 解码器，输入参考示范（库里最短的一条）、指令和当前观测，输出 201 档进度；用 Robo-Dopamine 的伪标签训练。
- 策略训练时上下文块按**真值进度**选（来自训练集以外的一组示范），测试时按估计的进度选。
- 真机 8 个没见过的任务（成功率 / 进度 %）：π0.5 6.2 / 28.9，RICL（视觉检索）15.0 / 42.1，VICTR 23.8 / 55.5，视觉 + 进度 21.2 / 47.8。训练过的任务上差别小（检索方法的进度 87.5–90，π0.5 82.2）。
- 训练和测试用不同的检索信号会变差（论文 Q6）；库里示范从 1 条加到 5 条会变好，之后饱和（Q5）。
- LIBERO-100 附录（30 个没见过的任务，成功率 %）：π0.5 不检索 37.8，RICL 取 1 块、不插值 41.2，VICTR 取 1 块 45.87、取 4 块 39.73。

**ICI-VLA**（arXiv:2609.07581）
- 上下文：3 段 25 步的短示范，从约 13.97 万段的库里按当前子任务检索（检索器 RD-Encoder 用 Qwen3-VL-Embedding-2B、DTW 挖正例）。Recall@1/@5 从 27.8/52.4 提到 70.8/90.1；LIBERO 完整方法 97.7%，去掉 DTW 正例 92.5%，去掉语义过滤 88.4%，不遮挡目标动作（naive ICL）71.5%——都是在训练过的任务上测的。
- 复现在 r5hcz 上做（`$ZW/ici_vla`），本任务不重复。

两篇的共同点：放进上下文的是和当前执行阶段对应的那一段，而不是整条示范。

### 1.3 已有结果（只读，用来对比）

协议都是 layout_test 的（包装模块 `layout_eval`，tag `layout_m1`；50 个初始状态 0–49，seed 7，每 5 步重新推理，纹理颜色修正，给指令，A8 示范）。留出 4 个任务 /200（交换只有 O1+O2，/100），训练任务 TO1+TO2 /100。来源：`$RL/outputs/report/layout_tables.json`（键 `<模型>|held|<扰动>`、`<模型>|train|<扰动>`），结果目录 `$LT/outputs/eval/<模型>/`、`$RL/outputs/eval/<模型>/`。

| 模型 | 留出 不动 | 挪 5 cm | 挪 10 cm | 交换 | 训练 不动 | 训练 挪 10 cm |
|---|---|---|---|---|---|---|
| CF\*（`cf_a2`，即 U，种子 42） | 138 | 111 | 68 | 0 | 100 | 28 |
| CF\*+DS（`cf_a2_demo_siglip`） | 136 | 99 | 48 | 0 | 98 | 10 |
| 开环重放示范（`replay_open`，不用模型） | 142 | 25 | 0 | 0 | 81 | 0 |
| 按状态对齐重放（`replay_state`，不用模型） | 139 | 25 | 0 | 0 | 84 | 0 |
| B1（用这条示范微调 100 步） | 161 | 145 | 127 | 14 | – | – |
| `track_oracle`（从仿真读物体位置，上限） | 191 | 175 | 170 | 50 | – | – |
| `rl_cpl` 种子 42 / 43（耦合配对，CF\* 配方） | 133 / 135 | 98 / 108 | 67 / 76 | 0 / 0 | 97 / 97 | 40 / 21 |
| v9 `rl_mate_nat_shf` 种子 42 / 43（解耦配方） | 111 / 93 | 118 / 93 | 95 / 95 | 22 / 10 | 66 / 78 | 70 / 72 |

- 挪 10 cm 时"第一次合夹爪离老位置更近的比例"和"不动时成功、挪了以后去老位置而失败"的次数：CF\* 0.477（新 104、老 95、没合 1）/ 59；开环重放 0.975 / 142；v9 种子 42 0.291 / 7；B1 0.040 / 6。
- 评测是确定性的：`$RL/outputs/eval/cf_a2_retest/none/` 和 `$LT/outputs/eval/cf_a2/none/` 的 200 次逐次相同（成功与否和步数都一样，12-08 核对过）。
- 官方 ContextFlow 权重在我们的协议下不动 153 / 159 / 146（run1 / run2 / run3；`$CO/outputs/report/numbers.json`，`$RL/PROGRESS.md` 第 529 行）。
- 示范部分替换（`$DS/outputs/report/REPORT.md`，CF\*，/200）：本任务示范 138，只换图像 131，只换状态 97，只换动作 4，全换 0。那里 S1、S2 是原始渲染，所以本任务要在同一协议下重跑 U 的替换格子（第 5.2 节的 D）。
- 训练：`cf_a2` 20k 步在 4 张 H20 上用了 10 h 9 min（1.8 s/步）；v9 约 10.5 h。训练时每张卡加 1 个评测进程，训练就从 1.8 s/步 慢到 3.7–3.8 s/步（`$RL/PROGRESS.md` 第 41、279 行）。
- 评测：CF\* 的 22 个格子（1,100 次）在 8 卡、每卡最多 3 个进程下 15 分钟跑完（`$LT/PROGRESS.md`，12-01 16:48–17:04）。

### 1.4 训练数据里的夹爪事件（12-08 在 CPU 上核对，`$CF/data/libero4` 的 `actions.npy`、`state.npy`）

- 动作第 7 维（夹爪）只有 ±1（+1 合，−1 开）。6 条 A8 示范都正好切换 2 次：S1 第 46 / 96 步、S2 56 / 100、O1 55 / 161、O2 55 / 114、TO1 52 / 130、TO2 51 / 131。
- 夹住东西时的手指开度（`state[6] − state[7]`）：训练任务里夹碗时各任务中位数 0.0046–0.0071，橙汁 0.054，番茄酱瓶 0.034；抓空那次是 0.0026–0.0046，和夹碗重叠。所以**不能用手指开度判断有没有夹住**，阶段只看夹爪指令。
- 指令切换（新符号连续保持 3 步才算）：36 个训练任务的 1,516 条回合里，91.7% 的切换次数等于本任务的众数；同任务的有序回合对里 85.4% 次数相同。多出来的大多是抓空重抓：LIBERO-Goal、Object、Spatial 的训练任务里，两次夹持的第一次，从合上到松开的末端水平净位移 |xy(o) − xy(c)| 中位数 2.5 cm（56 次）；一次就成功的搬运中位数 28.8 cm、1% 分位 7.8 cm（944 次，只算以松开结束的）。
- 加一条"合上到松开的末端水平净位移 ≥ 6 cm 才算一次搬运"以后：97.4% 的训练回合搬运次数等于众数，95.7% 的同任务回合对次数相同。没有搬运的任务（对齐退化成只按步数）：`push the plate to the front of the stove`（LeRobot task_index 15）、`turn on the stove`（16）、`open the middle drawer of the cabinet`（19）、`pick up the book and place it in the back compartment of the caddy`（9）。
- 上面的数用的是每一步的状态。测试时策略只在推理时看到状态（每 5 步一次），所以第 3.2 节的规则在本回合这一侧改用推理网格上的状态。按网格版本算是 97.5% / 95.8%（回合结束时还没被确认的最后一次松开，用最后一帧的状态判定；这只用于统计，有 86 次）。M1 要在训练任务上把两个版本都重算一遍（门槛见第 9 节第 5 条）。
- 这两个阈值（3 步、6 cm）只用训练任务定，本任务不再改。

### 1.5 机器和算力

- p5wsv（`t-20261203020019-p5wsv-worker-0`，`$VA/PROGRESS.md` M0，12-07）：8 张 H20（97,871 MiB），驱动 535.261.03，CPU 180 核，内存 1.8 TB；渲染自检 8 张卡都是 `top_sum` 17989059、`wrist_sum` 18617173。容器自带的保活进程 `keep_gpu_alive_8gpu.py`（当时 pid 743）不算占用。
- vlm_critic A 在这台机器上 12-07 21:45 做完（`$VA/DONE_A.json`）。`$VA` 只读，不要动；vlm_critic B 在另一台机器上跑，只读 A 的文件。
- 环境：`$ZW/conda_envs/openpi`（Python 3.11，jax 0.5.3，flax 0.10.2，torch 2.7.1），relayout 一直用它训练和评测；不往里装包。

## 2. 规则

- **只写 `$CI`**。要用别人的代码就 `git clone` 到 `$CI` 下：
  - `$CI/code` ← `$RL/code`，检出提交 `91e63f02c82c`（分支 relayout 的最新提交，12-08 工作区干净），新建分支 `ctx_index`；
  - `$CI/layout_lib` ← `$LT`，检出 tag `layout_m1`；
  - 两个克隆的 push 地址都改成 `DISABLED_no_push`。只读仓库用 `git --no-optional-locks` 查，不用 `describe --dirty`（它会建 `index.lock`）。
  - 提交 `91e63f02c82c` 里没有 M0 要用的 `contextflow/render_check.py`：从 `$LT/code_cf/contextflow/render_check.py` 复制进 `$CI/code/contextflow/`，提交到 `ctx_index` 分支。
  - `layout_eval` 从 `$ZW/embodied_icl` 导入 `eicl.cf_colorspace_eval`（只读，不克隆）；M0 记下这个文件的 sha256。
- **只读**：`$CF`（数据 `data/libero4`、`splits.json`、`norm_stats.json`、检查点）、`$RL`（`data/`、结果、检查点）、`$LT`、`$CO`、`$DS`、`$VA`、`$ZW/icl`（openpi 代码 `icl/openpi`、tokenizer `icl/.cache/openpi`、DINOv2 `icl/.cache/torch`）、`$ZW/embodied_icl`、`$ZW/critic`、`$ZW/ici_vla`、`$ZW/reports`、`$ZW/paper_icml2027`、`$SH`。不往这些地方写任何文件，包括 `__pycache__`、锁文件、缓存和 git 元数据。
- **不调用、不 source 别的会话目录里的脚本**（例如 `$RL/scripts/*.sh` 把结果和日志写进 `$RL`）。照着抄到 `$CI/scripts/`，所有根目录、日志和缓存变量换成 `$CI` 下的。
- **不用旧的 shared 目录**：
  - `$CI/env.sh` 照 `$RL/env.sh` 写：`SHARED_ROOT=$SH`；PYTHONPATH 里的 LIBERO 换成 `$SH/libero/LIBERO`，`layout_lib` 换成 `$CI/layout_lib/lib`；`LIBERO_CONFIG_PATH=$CI/libero_config`（自己写 `config.yaml`，5 个路径指向 `$SH/libero/LIBERO/libero/libero/` 下的 `benchmark`、`bddl_files`、`init_files`、`datasets`、`assets`；`datasets` 目录在新旧两边都不存在，照写路径即可、不检查它；`$SH` 里 LIBERO 自带的 `config.yaml` 和 `$ZW/icl/libero_config` 都指向旧目录，不能用）；`ICL_ROOT=$CI`；`OPENPI_DATA_HOME`、`TORCH_HOME` 指向 `$CI/.cache` 下从 `icl/.cache` 复制来的 tokenizer 和 DINOv2（复制后核对 sha256）。
  - 克隆里写死旧路径的地方要改：`contextflow/policy.py` 的 `ROOT`（读 LeRobot 的 `meta/`，改成 `$SH/datasets/libero_lerobot`）、`contextflow/config.py` 和 `openpi_icl/config.py` 的 `SHARED_ROOT` 默认值、克隆自带的 `libero_config/config.yaml`。改了哪些、哪些没改但不导入，都记进 PROGRESS.md。
  - 克隆里还有这些写着旧路径、本任务不用的文件：`contextflow/prep_data.py`、`relayout/gen*.py`、`relayout/shapes.py`、`relayout/replay_ratio.py`、`libero_icl/report.py`、`libero_icl/check_openpi_policy.py`、`libero_icl/convert_lerobot.py`、`scripts/pipeline.sh`、`scripts/v2_jobs.sh`、克隆自带的 `env.sh`；`layout_lib` 里的 `env_cf.sh`、`env_vid.sh`、`scripts/eval_cell.sh`（它 source `$LT/env_cf.sh`）也不用。`$CF/data/libero4/*/ep_*/meta.json` 的 `src` 字段写着旧的 parquet 路径，只是记录，代码不打开它。
  - 核对：`$CI` 下的代码、配置、环境脚本里 `grep` 不到旧路径（不导入的文件列出来）；M1 冒烟时检查训练和评测进程打开的文件（`/proc/<pid>/maps`、`/proc/<pid>/fd`），没有旧目录下的。
- **新的输出都在 `$CI`**：检查点 `$CI/outputs/checkpoints/<配置>/<exp>/`，评测 `$CI/outputs/eval/<模型>/<扰动>/<suite>/`，日志 `$CI/logs/`。relayout 的配置把 `checkpoint_base_dir` 写成 `$RL` 下的，新配置要显式写成 `$CI/outputs/checkpoints`。`RL_ROOT` 只用来读 `$RL/data`。每个里程碑结束时用 `find <只读目录> -newer <里程碑开始时建的时间戳文件>` 检查没有写到别处。
- **缓存和临时文件**放 `$CI/.cache/`：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`MPLCONFIGDIR`、`TORCH_HOME`、JAX 编译缓存（按主机分目录 `$CI/.cache/jax/<hostname>`）。根目录的 `/tmp` 很小。`contextflow/train.py` 第 190 行把 JAX 编译缓存写死成 `~/.cache/jax`，要改成 `$CI/.cache/jax/<hostname>`。里程碑结束时的 `find` 检查也要包括 `~/.cache`、`~/.nv`、`~/.triton`、`/tmp`。
- **不装包**到 `$ZW/conda_envs`。缺包时在 `$CI/envs/` 建 `--system-site-packages` 的 venv，版本记进 PROGRESS.md。
- **留出任务**：S1 S2 O1 O2 的任何数据都不能进训练，包括统计量和对齐规则的阈值。它们的 A8 示范只在测试时作为给定的示范。
- **不按测试结果调参**：索引、对齐规则、抖动、配置、选 best 的规则、判定规则都按本文件。每个格子的测试只跑一次；看到结果以后只修 bug，修过的写进报告，受影响的训练和格子全部重跑。
- 工程约定：git 命令用绝对路径；后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；运行时设 `PYTHONDONTWRITEBYTECODE=1`；凭据不写进文件和日志。
- 执行记录只写 `$CI/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 方法

### 3.1 四种索引

记号：示范长度 L，对齐位置 j（第 3.2 节），截断 c(x) = min(max(x, 0), L − 1)。图像和状态在示范两端以外按 c(·) 重复端点；**动作**在两端以外换成"不动 + 最近一端的夹爪指令"（和 `replay_open` 在示范结束后的做法一样）。

| 索引 | 图像帧 | 状态、动作的步 | 帧数 / 步数 | 推理时 |
|---|---|---|---|---|
| U | round(linspace(0, L−1, 8)) | round(linspace(0, L−1, 128)) | 8 / 128 | 每个任务算一次（和现在一样） |
| K | 8 个关键帧（见下） | 同 U | 8 / 128 | 每个任务算一次 |
| L | c(j + 8m)，m = −2…5（偏移 −16, −8, 0, 8, …, 40） | c(j + n)，n = −16…111 | 8 / 128 | 每次推理按 j 重取 |
| GL | U 的 8 帧 + c(j + 8m)，m = −1…2（偏移 −8, 0, 8, 16） | U 的 128 步 + c(j + n)，n = −8…55 | 12 / 192 | 每次推理按 j 重取 |

- **K 的关键帧**：按第 3.2 节的规则找出示范里的每次搬运（合上 c_k、松开 o_k）。候选按优先级排：0、L−1；各次搬运的 c_k、o_k；各次的 c_k−8、c_k+8、o_k−8、o_k+8（按时间顺序）。截断、去重后取前 8 个，按时间排序；不到 8 个时，反复在最大的空档中点（四舍五入）插一帧。一次搬运、o + 8 < L − 1 时正好是 {0, c−8, c, c+8, o−8, o, o+8, L−1}；S1（o = 96，L = 101）和 S2（o = 100，L = 107）的 o + 8 截断后和 L − 1 重复，按上面的规则补一帧。没有搬运的示范和 U 相同。
- **GL** 的前 8 帧 / 前 128 步和 U 完全一样，后面 4 帧 / 64 步是局部窗口；压缩器的位置表长 12 / 192，各槽位的含义由训练学出来。示范 token 仍是 128 个，LLM 的计算量不变；压缩器的输入和示范帧的 SigLIP 多算约 50%。
- **L** 和 U 的帧数、步数相同，只是取的位置不同。

### 3.2 对齐规则（训练和测试用同一个函数）

输入：到当前为止**已经执行**的夹爪指令 g_0 … g_{t−1}（动作第 7 维的符号），以及**推理网格**上的本体状态；示范的全部动作和状态。推理网格是 t = 0, 5, 10, …：测试时策略只在这些时刻被调用、看到状态（`replan_steps` = 5，开头 10 步等待不算）；训练时对目标回合用同样的网格（从回合第 0 帧起每 5 帧），网格以外的状态不用。示范是事先给定的完整回合，分段用每一步的动作和状态。

1. **切换**：新符号连续保持 3 步才算一次切换，切换时刻记为新符号的第一步。
2. **搬运**：一次合上（c）到下一次松开（o）之间，末端水平净位移（`state[0:2]`）≥ 6 cm 才算一次搬运。本回合这一侧用网格上的状态：取 ≥ c + 3 的第一个网格点和 ≥ o + 3 的第一个网格点（也就是切换被确认以后的第一次推理），在后一个网格点判定；示范这一侧用 c、o 两步的状态。
3. **阶段**：0 = 第一次搬运之前；搬运 k（从 0 数）合上以后是阶段 2k+1，松开以后是阶段 2k+2。合上以后、判定之前先按 2k+1 算；判定不是搬运（抓空）就退回阶段 2k，阶段 2k 的起始时刻不变。
4. **示范的分段**：同样的规则作用在示范上，边界 B = [0, c_0, o_0, c_1, o_1, …, L]；示范里抓空的那段算在接近阶段里。
5. **对齐位置**：当前阶段 q，本回合进入这个阶段的时刻 τ_q，j = min(B_q + (t − τ_q), B_{q+1} − 1)；本回合的阶段超过示范的最后一段时 j = L − 1。

- **训练**：目标回合第 s 帧的 j 用目标回合前 s 步的指令和网格上（第 0, 5, 10, … ≤ s 帧）的状态算（因果，和测试相同），再加抖动 δ ~ 均匀{−8, …, 8}，截断到 [0, L−1]。用 `CFDataset` 里取示范的那个 rng。
- **测试**：每次推理前，策略把上一次返回的动作块里实际执行的前 5 步（`replan_steps`）记进历史；t 从第一次推理算起（开头 10 步等待不算）。每个试验开始时调用 `reset()`，清空历史、阶段和 j（`libero_icl/eval_libero.py` 已经在每个试验开始时调用策略的 `reset()`）。
- 两条回合搬运次数不同（第 1.4 节：同任务回合对里 4.3%）时照第 5 步处理，不另设规则。

### 3.3 测试时的对齐信号（只换推理，不重训）

| 名字 | j 怎么来 | 对应什么 |
|---|---|---|
| `phase`（主） | 第 3.2 节 | 和训练一致 |
| `time` | j = min(t, L − 1) | 不看任何信号，只按步数 |
| `state` | `relayout/replay_policy.py` 的 state 规则：在 [j_prev, j_prev + 20] 里找"末端位置距离 + 1.0 × 手指开度差"最小的示范步 | 按本体状态对齐 |
| `vis` | 俯视图的 DINOv2 特征（`libero_icl/dinov2.py`：ViT-B/14，patch 特征 2×2 平均成 8×8，49,152 维）L2 最近的示范帧，在整条示范里找，不加窗 | RICL / VICTR 的视觉检索 |

- 只用在 L、GL 上；U、K 不需要对齐。
- L、GL 是用 `phase` 训练的，所以换信号测的是"训练和测试的对齐信号不一致时掉多少"（VICTR 的 Q6），不是哪种信号本身最好；信号本身的好坏看对齐误差。
- `vis` 的 DINOv2 在评测进程里跑（GPU），示范帧的特征在 `set_task` 时算一次。
- **诊断**（不影响策略）：每次推理把 t、q、j、已执行的夹爪指令和末端位置写进 `trials[i].retrieval`（`--save_retrieval 1`）。回合结束后离线用 DTW（末端位置 + 手指开度；起点对起点，成功的回合终点对终点，失败的终点不约束）求事后对齐 j\*，报 |j − j\*| 的中位数和 90% 分位。

### 3.4 实现要点

- `contextflow/ctx_index.py`（新）：四种索引、切换 / 搬运 / 阶段 / 对齐、抖动、示范两端以外的填充。`demo_arrays` 加参数（索引名、对齐位置）；索引为 U 时输出和原来逐字节相同。
- `CFDataset`、`LayoutPairDataset`：取示范时把目标回合和帧号传进去算 j。示范回合的搬运边界在数据集初始化时算好。
- 配置：`ContextFlowConfig` 已经有 `demo_frames`、`demo_steps`；`TrainConfig` 加 `demo_index`、`align_jitter`。`empty_demo` 等用到帧数、步数的地方都从配置取。
- 策略：`contextflow/policy.py` 加 `CtxIndexPolicy`（继承 `ContextFlowPolicy`）。U、K 和原来一样每个任务缓存一次；L、GL 每次推理按 j 重新取示范数组，用现有的 `self._demo_cache(obs)` 重算示范的 KV 缓存，再传给 `self._sample(..., cache=...)`（`contextflow/model.py` 的 `demo_cache`、`sample_actions` 已经支持）。不另做 SigLIP 预计算：结果不会和直接算的逐位相同，G2 就测不准。支持 `--align phase|time|state|vis`、`reset()`，以及示范部分替换（`--demo_images/--demo_state/--demo_actions mismatch`：被换的部分用同样的 (q, t − τ_q) 映到它自己那条回合的分段上）。
- `libero_icl/eval_libero.py` 加 `--policy ctxindex` 和 `--align`；`relayout/replay_policy.py` 加 `--replay_mode phase`：不用模型，按第 3.2 节的 j 执行示范动作，作为"用同样的对齐规则纯重放"的基线。
- 接进评测循环要注意：`ctxindex` 加进 `eval_libero.py` 第 231 行附近"每个进程只建一次策略"的那组名字里；`--replay_mode` 的 choices（第 178 行）和 `ReplayPolicy` 的断言加上 `phase`；策略要拿到 `replan_steps`；`reset()` 不能重设策略的随机数（`ContextFlowPolicy._rng` 跨试验延续，已有的结果就是这样跑出来的）。
- 单元测试至少包括：
  - U 的数组和原 `demo_arrays` 逐字节相同；
  - K、L、GL 在构造的示范上的帧号和步号，两端填充；
  - 切换去抖、抓空退回、阶段超过示范；
  - 同一条轨迹喂给数据集和策略，算出的 j 相同；
  - `reset()` 以后从阶段 0 开始，连续两个试验互不影响；
  - 每次推理重算的缓存和 `set_task` 时用同样数组算的逐位相同；
  - DINOv2 特征和 `libero_icl/dinov2.py` 原函数一致。

## 4. 训练

### 4.1 配置

除了索引（和 GL 的帧数 / 步数）、抖动和种子，其余全部和 `cf_a2` 相同：pi05_base 初始化（`$SH/models/pi05_base/params`），上下文专家随机初始化，SigLIP 训练，连续状态 token，动作专家 LoRA，36 个训练任务（`$CF/data/splits.json` 的 text 划分，数据 `$CF/data/libero4`），20k 步，batch 32，余弦学习率（warmup 1000，峰值 2.5e-5，最低 2.5e-6），不用 EMA，4 卡 FSDP（`--fsdp_devices 4`，和 `$RL/scripts/train_eval.sh` 的训练命令一样），保存设置照 `cf_a2`（每 2000 步存，保留第 10000 步和最后一步）。

| 配置 | 索引 | 训练时的对齐 | 帧 / 步 | 种子 | 轮次 |
|---|---|---|---|---|---|
| U 种子 42 | U | – | 8 / 128 | 42 | 不训：用 `$CF/outputs/checkpoints/cf_a2/run/19999` 和 `$LT/outputs/eval/cf_a2/` 的结果 |
| `ci_l` | L | phase + 抖动 ±8 | 8 / 128 | 42 | 1 |
| `ci_gl` | GL | phase + 抖动 ±8 | 12 / 192 | 42 | 1 |
| `ci_k` | K | – | 8 / 128 | 42 | 2 |
| `ci_u_s43` | U | – | 8 / 128 | 43 | 2 |
| `ci_<best>_s43` | 第 4.2 节选出的 | 同它 | 同它 | 43 | 3 |
| `ci_v9_<best>` | 同上 | 同上 | 同上 | 42 | 3 |

- `ci_v9_<best>`：配置照 `rl_mate_nat_shf`（数据 `$RL/data/relayout_v1`、`relayout_mate_nat_v1`、`relayout_shuffle_v1`，解耦配对，外观组份额 0.4，打乱场景份额 1.0），只换索引。对比的是 v9 已有的两个种子（第 1.3 节）。
- 不覆盖任何已有的检查点。

### 4.2 排程和选 best

- 每轮两个训练各用 4 张卡，同时跑。**训练期间不跑评测**（每卡 1 个评测进程就让训练慢一倍，第 1.3 节）；一轮训完先评测这一轮的模型，再开下一轮。
- **选 best**（第 2 轮评测完，按这条规则，不再改）：K、L、GL（种子 42）里，留出任务 不动 + 挪 10 cm 的成功次数之和（共 400 次）最高的；相同时看挪 10 cm；再相同按 K、L、GL 的顺序取前面的。不管 best 比 U 好还是差，第 3 轮都照跑。

### 4.3 预算和砍的顺序

| 里程碑 | 内容 | 时间（估计） |
|---|---|---|
| M0 | 环境、克隆、渲染自检 | 1 h |
| M1 | 代码、单元测试、核对、门槛 G1 G2、`replay_phase`、冒烟 | 5–7 h |
| M2 | 第 1 轮训练（约 10.5 h）+ 评测（约 1.5 h） | 12 h |
| M3 | 第 2 轮训练 + 评测 + 选 best + D 格子 | 12–13 h |
| M4 | 第 3 轮训练 + 评测 | 12 h |
| M5 | 报告 | 2 h |
| 合计 | | 约 45 h |

- GL 的示范帧多 50%，训练可能慢 10–20%，M1 冒烟时测。
- 超时按这个顺序砍：M2 结束时总用时超过 30 h → 不训 `ci_k`（best 只在 L、GL 里选）；M3 结束时超过 50 h → 不训 `ci_v9_<best>`；最后砍 `vis` 的消融格子。砍了什么写进报告。GL 慢 10–20% 时 M2 约 13–14 h，仍在门槛以内。
- 所有模型只测最后一步（19999）。

## 5. 评测

### 5.1 协议

和第 1.3 节完全一样：`python -m layout_eval --perturb <扰动>`（`$CI/layout_lib`，tag `layout_m1`），50 次、初始状态 0–49、`--seed 7`、`--replan_steps 5`、`--exclude ""`、`--init_offset 0`，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID` 等于 `CUDA_VISIBLE_DEVICES`，颜色修正（在 `layout_eval` 里），给指令，A8 示范，`--save_retrieval 1`。每卡最多 3 个进程，每个进程只跑一个任务（照 `$LT/scripts/eval_cell.sh`：策略的随机数跨任务延续，一个进程跑多个任务就和已有结果对不上）；`task_XX.json` 和 `task_XX.layout.json` 都在才算做完。

### 5.2 格子

| 名字 | 内容 | 每个模型的格子数 | 给谁 |
|---|---|---|---|
| G22 | 留出 S1 S2 O1 O2 × 不动 / 挪 5 cm / 挪 10 cm（12），O1 O2 交换（2），训练 TO1 TO2 × 不动 / 挪 5 / 挪 10 / 交换（8） | 22 | `ci_l`、`ci_gl`、`ci_k`、`ci_u_s43`、`ci_<best>_s43`、`ci_v9_<best>`、`replay_phase` |
| R | 留出 4 个任务 × 不动 / 挪 10 cm × 对齐信号 `time`、`state`、`vis` | 24 | `ci_l`、`ci_gl` |
| D | 留出 4 个任务不动 × 只换示范动作 / 只换示范图像（换成配对任务的，`splits.json` 的 `mismatch`） | 8 | U（`cf_a2`，在本协议下重跑）、best（种子 42） |
| G1 | `cf_a2` + 原来的 `ContextFlowPolicy` + `$SH` 路径，留出 4 个任务不动 | 4 | 门槛（M1） |
| G2 | `cf_a2` + `CtxIndexPolicy`（索引 U，强制每次推理重算示范缓存），留出 4 个任务不动 | 4 | 门槛（M1） |

一共约 11,300 次试验。照 CF\* 的速度（1,100 次 15 分钟），约 2.5–3.5 小时的 8 卡时间；L、GL 每次推理多算一次示范缓存，M1 测延迟。

### 5.3 每格要记的

- 成功次数和 Wilson 95% 区间，每个任务的数；
- 第一次合夹爪离老位置还是新位置近、"不动时成功、挪了以后去老位置而失败"的次数（`layout_eval` 已经记，表照 `relayout/report.py` 的定义算）；
- L、GL 的对齐记录（每次推理的 q、j）和对齐误差 |j − j\*|；
- 每次推理的用时。

## 6. 判定规则（评测之前定好）

- 按（任务，初始状态）配对，双侧精确 McNemar；差值用百分点，同时给配对差的 95% 区间（Newcombe 的配对方法）。
- 每个比较、每个指标分四类。主要指标是留出任务的不动（/200）和挪 10 cm（/200）；挪 5 cm、交换、训练任务的格子是次要指标，同样分类。
  - **更高**：差 ≥ +10 个百分点，且 p < 0.01；
  - **更低**：差 ≤ −10 个百分点，且 p < 0.01；
  - **没有明显差别**：|差| < 5 个百分点，且 p ≥ 0.05。这只说明没测出差别：200 对的区间大约是 ±7–9 个百分点，报告里写出区间，不写"一样"；
  - 其余写**不确定**，给出差值、区间和 p。
- **种子差别**：第 2 轮评测完，算 U 两个种子（`cf_a2` 对 `ci_u_s43`）在每个指标上的差 S_U。只有一个种子的比较，差的绝对值 ≤ S_U 时，不管 p 多少都加一句"在种子差别以内"。
- **问题 1**：
  - K、L、GL（种子 42）各自和 U（`cf_a2`）比，用上面的四类，标"单种子"。
  - 对 best 的结论用两个种子合起来：把（种子 42：best 对 `cf_a2`）和（种子 43：`ci_<best>_s43` 对 `ci_u_s43`）的 400 对放在一起做精确 McNemar。写"best 比 U 好"要同时满足：合并的差 ≥ +10 个百分点、p < 0.01，两个种子各自的差都 > 0。"比 U 差"对称。
  - 效应大小报种子 43 的差和合并的差。best 是在种子 42 上选出来的，种子 42 的差会偏大，不单独当效应大小。
- **问题 2**：
  - 挪 10 cm 时"离老位置更近的比例"和"去老位置而失败的次数"，和 U（0.477、59）比；
  - D 格子里只换示范动作以后的成功率，和 U 比（越接近 0，越是在重放动作）；
  - L、GL 不动时和 `replay_phase` 比：p ≥ 0.05 且差 < 5 个百分点，就写"和用同样对齐规则的纯重放分不出"。
- **问题 3**：L、GL 上 `time`、`state`、`vis` 各自和 `phase` 比，用上面的四类，解释成"测试时换对齐信号的敏感程度"（第 3.3 节）；每种信号的对齐误差 |j − j\*| 列表。
- **问题 4**：`ci_v9_<best>` 和 v9 种子 42（留出 不动 111、挪 10 cm 95、交换 22）比，用上面的四类。v9 两个种子在不动、挪 10 cm、交换上分别差 18、0、12 次；差的绝对值不超过 max(v9 的种子差, S_U) 时加"在种子差别以内"。
- **问题 5**：只有问题 1 合并以后是"更高"，才建议主模型换索引。要在论文里写"示范放哪一段不是瓶颈"，需要合并比较的 95% 区间上限 < +10 个百分点（排除了 10 个百分点以上的提升）；否则写"没有测出提升，但排除不了 X 个百分点以内的提升"（X 是区间上限）。

## 7. 报告

`$CI/outputs/report/` 下，用 `$CI` 里的一个脚本从结果文件生成（脚本路径写进 PROGRESS.md）：
- `REPORT.md`（图片用相对路径）、`REPORT_inline.md`（图片 base64 内嵌；我这边只能看 md）、`numbers.json`（报告里的所有数字）。
- 内容：
  - 第 0 节 5 个问题的回答，每条写判定类别、差值、95% 区间、p 和来源文件；
  - 索引示意图：O1 的 A8 示范上，U、K、L、GL 在 t = 0、40、80、120 时取了哪些帧（缩略图）和哪些步；
  - G22 总表：本任务的模型和第 1.3 节的已有模型放在一起，每格成功数和 Wilson 区间，按任务拆开；
  - 和 U 的配对比较表（第 6 节的类别）；
  - 挪 10 cm 的老位置 / 新位置表；D 格子的表；
  - 对齐：每种信号的对齐误差表，几个回合的 j–t 曲线（带事后 DTW 的 j\*）；
  - 训练 loss 曲线、每步用时、推理延迟；
  - 和两篇论文不同的做法（例如 VICTR 用 10 条示范的库和学出来的进度估计器，本任务是 1 条示范、规则对齐；VICTR 只放 1 个块，本任务放窗口）；
  - 砍掉的格子和修过的 bug。
- 生成后逐张看图；核对报告里的每个数字都能在 `numbers.json` 和结果文件里找到。

## 8. 里程碑和验收

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M0 | `hostname` 含 `p5wsv`；`nvidia-smi` 8 卡空闲（保活进程除外）；`df -h`；按第 2 节克隆两个仓库（补上 `render_check.py`）；写 `$CI/env.sh`、`$CI/libero_config`；记下 `eicl/cf_colorspace_eval.py` 的 sha256；用克隆里的 `contextflow/render_check.py` 做渲染自检 | 渲染 8 卡都是 17989059 / 18617173；`$SH` 能读，旧目录没有被打开；PROGRESS.md 记下所有克隆的提交号 |
| M1 | 第 3 节的代码和单元测试；在训练任务上重算第 1.4 节的数（每一步版本和网格版本），v9 的三个数据目录也算一遍（只报告）；不用模型的核对（同一条示范喂给自己，j 应接近 t；数据集和策略算出的 j 一致）；G1、G2；`replay_phase` 的 G22；每个新配置在 2 个任务上 300 步的 GPU 冒烟和一次闭环；静态 / 动态索引的推理延迟；`/proc` 打开文件检查；打 tag `ci_m1` | 单元测试全过；每一步版本和网格版本分别和第 1.4 节的 97.4% / 95.7%、97.5% / 95.8% 相差 < 0.5 个百分点；**G1 和 G2 都和 `$LT/outputs/eval/cf_a2/none/` 逐次相同（200 次的成功与否和步数）**；冒烟 loss 下降；没有打开旧目录下的文件 |
| M2 | 第 1 轮训练 `ci_l`、`ci_gl`；G22 和 R | 两个配置 20k 步训完；格子齐全，结果文件里记着 50 次、初始状态 0–49、seed 7、replan 5、代码版本、示范回合号、索引和对齐信号 |
| M3 | 第 2 轮训练 `ci_k`、`ci_u_s43`；G22；按第 4.2 节选 best；D 格子 | 同上；best 和选的依据写进 PROGRESS.md |
| M4 | 第 3 轮训练 `ci_<best>_s43`、`ci_v9_<best>`；G22 | 同上 |
| M5 | 报告 | 第 7 节的内容齐全；`find` 检查没有写到 `$CI` 以外 |

- 打 `ci_m1` 以后，索引、对齐、抖动和配置的代码不再改；要改只能是修 bug，改了以后受影响的训练和格子全部重跑，写进报告。报告和评测驱动脚本可以继续改。

## 9. 遇到这些情况停下来问我

1. G1 或 G2 和已有结果不是逐次相同，查 3 小时找不到原因。
2. 渲染自检的数和 17989059 / 18617173 不同。
3. 有进程打开了旧 shared 目录下的文件，改配置也去不掉。
4. GPU 被保活进程以外的进程占着。
5. 在训练任务上按网格版本重算第 1.4 节的数以后，搬运次数等于众数的回合 < 95%，或同任务回合对次数相同 < 93%。
6. 训练 loss 变成 NaN 或明显发散；没有评测时一步超过 3 秒。
7. 总用时超过 72 小时，或 `$CI` 超过 2 TB。
8. 想改第 3、4、6 节事先定好的任何东西。

其他决定自己做，记进 PROGRESS.md。

## 10. 不做的事

- 多条示范的库、从别的任务的示范里检索（ICI-VLA 那边在做）；
- 学出来的进度估计器（VICTR 的 IC-VFE、我们的 critic）：critic 在新回合上的子任务边界 F1@10 只有 0.111（`$VA/outputs/metrics/critic.json`，`rollout` test_unseen），先不用；
- 不给指令的评测、LIBERO-90（R8）、新物体（R9）、RoboTwin、真机；
- 改结构（加 token、改压缩器）、调学习率和步数；
- 改别的项目的代码、结果和论文稿。

## 附：goal 文本

在 p5wsv 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/ctx_index/GOAL.md 在本机（p5wsv）比较示范的四种索引对 ContextFlow 式策略的影响：M0 环境检查（8 卡空闲、渲染自检 17989059/18617173；把 relayout/code 的 91e63f02c82c 克隆到 ctx_index/code，layout_test 的 layout_m1 克隆到 ctx_index/layout_lib；自己写 env.sh 和 libero_config，LIBERO、模型和 LeRobot 数据全部用 /high_perf_store3/evad-autolabeling/fuhu/shared）；M1 实现第 3 节的四种索引（U 均匀、K 夹爪关键帧、L 局部窗口、GL 均匀加局部窗口）和夹爪阶段对齐规则（训练和测试同一个函数，训练加 ±8 步抖动）、测试时的对齐信号 phase/time/state/vis、CtxIndexPolicy 和 replay_phase，写单元测试，在训练任务上重算第 1.4 节的数，门槛 G1、G2 要和 layout_test 的 cf_a2/none 逐次相同，冒烟，打 tag ci_m1；M2 第 1 轮训 ci_l、ci_gl（各 4 卡，配方和 cf_a2 相同），跑 G22 和对齐信号消融 R；M3 第 2 轮训 ci_k、ci_u_s43，跑 G22，按第 4.2 节选 best，跑示范部分替换 D；M4 第 3 轮训 best 的种子 43 和 v9（rl_mate_nat_shf）换 best 索引，跑 G22；M5 用脚本写 ctx_index/outputs/report/REPORT.md、REPORT_inline.md 和 numbers.json，按第 6 节事先定好的规则逐条回答第 0 节的 5 个问题。完成标准：第 8 节的里程碑全部通过验收，每个数字都能追溯到 ctx_index/outputs/ 下的文件或第 1 节列出的已有结果文件。执行记录写 ctx_index/PROGRESS.md。只写 ctx_index；contextflow_pi05、relayout、layout_test、cf_official、demo_swap、vlm_critic、icl、embodied_icl、critic、ici_vla、reports、paper_icml2027 和 /high_perf_store3/evad-autolabeling/fuhu/shared 都只读；旧目录 /high_perf_store3/users/fuhu/shared 和 ~/.cache/huggingface/lerobot 下指向它的软链接都不能用；不调用别的会话目录里的脚本；不往 conda_envs 装包；S1 S2 O1 O2 的任何数据都不能进训练；训练期间不跑评测；打 ci_m1 以后不改索引和对齐代码，改了就重跑；不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
