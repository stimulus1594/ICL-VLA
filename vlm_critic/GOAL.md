# 任务书：用 VLM 当 critic（零样本、SFT、可验证奖励的 GRPO），在没见过的任务上和 critic 比

2026-12-07 写，给两个 goal 会话使用：
- **A**：t-20261203020019-p5wsv（下称 p5wsv），数据和评测（第 4 节）。重跑 pi0_check 的留出格子并存下全部画面，在训练任务上跑新回合，把所有来源统一成回合库和查询文件，跑 critic 等基线和零样本 VLM。
- **B**：t-20261203164853-7qgg5（下称 7qgg5），训练（第 5 节）。SFT 和 GRPO，最后写合并报告。
- 等待关系：B 的 M1 等 A 的 `DONE_STAGE1.json`，M2 等 `DONE_DATA.json`，M5（合并报告）等 `DONE_A.json`。其余互不等待。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$VC=$ZW/vlm_critic`（本任务）。`$VA=$VC/A` 只归 A 写；`$VB=$VC/B` 和 `$VC/report/` 只归 B 写。
- `$CR=$ZW/critic`，`$PC=$ZW/pi0_check`，`$PB=$PC/B`，`$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`，`$JD=/high_perf_store3/evad-autolabeling/junjie_data`。

## 0. 目标

critic 第一版（SigLIP 特征上的小网络，`$CR`）在训练任务上够用，到了没见过的 4 个任务（S1、S2、O1、O2）就差很多。它的成败 AUC 还有来源混淆：成功全是人的遥操作示范，失败全是 gxllll 的 π0 回合（第 1.2 节）。

本任务换成 VLM 当 critic，分三步：
1. **零样本**：现成的通用 VLM 和现成的机器人奖励模型；
2. **SFT**：用训练任务上的成功和失败数据；
3. **RL**：GRPO，奖励直接用仿真器给的成败和子任务标签（可验证奖励）。

每一步都在同一套测试集上和 critic、t/T、DGAC 式价值、进度回归比。新加一个同来源的测试集 `rollout`：同一个策略、同一个场景里的成功和失败（第 3.5 节），用来去掉来源混淆。

要回答的问题（判定规则在第 6 节，评测之前定好）：
1. 零样本的 VLM 和机器人奖励模型，在没见过的任务上比 critic 好吗？
2. 换成同来源的测试集，各方法的成败 AUC 还剩多少？只看第 0 帧时是不是接近 0.5？
3. SFT：加入训练任务上同来源的成功和失败，没见过的任务上提高多少？和加入 gxllll 失败（critic 用的那种数据）比呢？
4. RL：GRPO 比 SFT 在没见过的任务上好吗？从底座直接 RL 和 SFT 之后再 RL，哪个好？见过和没见过的任务之间的差距是不是更小？
5. 抓错物体：留出任务的失败回合里，一半在结束时是别的物体进了目标区域（第 1.3 节）。各方法会不会把这种回合判成成功？
6. 能不能达到计划 E1.3 的标准（没见过的任务上边界 F1 ≥ 0.7，AUC ≥ 0.8；`$ZW/embodied_icl/ICML2027_PLAN.md` 第 7.3 节）？

**完成标准**：
- 第 8 节两边的里程碑全部通过验收；
- A 写 `$VA/outputs/report/REPORT_A.md`；B 写 `$VB/outputs/report/REPORT_B.md`，再写合并报告 `$VC/report/REPORT.md` 和图片内嵌的 `REPORT_inline.md`，按第 6 节逐条回答上面 6 个问题；
- 报告都由脚本生成，每个数字都能追溯到 `$VA/outputs/`、`$VB/outputs/` 下的文件，或者第 1 节列出的已有结果文件。

## 1. 背景（已核实）

### 1.1 critic 第一版

来自 `$CR/outputs/eval/metrics.json`（12-02，d5f44）。没见过的任务：S1、S2、O1、O2 的全部 200 条示范；AUC 的失败类是这 4 个任务的全部 152 条 gxllll 失败（S1 27、S2 32、O1 74、O2 19）。

| 方法 | 没见过：F1@10 | AUC（最终进度） | 分叉排序 | 见过：F1@10 | AUC |
|---|---|---|---|---|---|
| critic | 0.412 [0.370, 0.455] | 0.710 [0.658, 0.761] | 0.658 | 0.906 | 0.968 |
| t/T | 0.917 | 0.5 | 0.5 | 0.807 | 0.5 |
| 进度回归 | 0.552 | 0.858 | 0.412 | 0.877 | 0.889 |
| SigLIP 余弦 | 0.427 | 0.739 | 0.5 | 0.443 | 0.811 |
| DGAC 价值 | 0.420 | 0.878 | 0.612 | 0.734 | 0.985 |

- 分叉排序只按扰动类型在训练集上的成功率打分，就有 0.82（没见过）和 0.88（见过）（`$CR/outputs/eval/fork_rung_prior.json`）。
- t/T 在示范上的边界 F1 高，是因为同一任务的示范节奏很接近。策略回合里有停顿、重抓和失败，t/T 就没有这个优势，所以边界 F1 还要在 `rollout` 集上比。
- 协议（`metrics.json` 的 `protocol`）：
  - 目标帧取同任务编号最小的另一条示范（demo 0；demo 0 自己用 demo 1）的子任务结束帧；
  - 阈值只在 val（训练任务的 demo 40–44）上标定；
  - F1 是全部 episode 合并，±10 / ±5 步内一对一匹配；bootstrap 1000 次。

### 1.2 来源混淆

- 成功概率头的 AUC 在没见过的任务上是 0.9995（critic）和 0.995（DGAC）。但只看第 0 帧也有 0.583 和 0.843；见过的任务上第 0 帧是 0.924 和 0.990（`metrics.json` 的 `first_frame_success_head_auc`）。第 0 帧什么都还没发生，这些分数只能来自来源。
- 原因（`$CR/PROGRESS.md` M2 第 3 条）：
  - 线性探针在第 0 帧就能分开 gxllll 和 HDF5（AUC 1.0，在留出任务上测）。
  - gxllll 从基准初始状态等 10 步开始，HDF5 示范的第 0 帧已经过了遥操作的前 5 步；40 个任务第 0 帧的末端位置平均差 1.0 cm（`$CR/outputs/eval/start_state_diff.json`）。
  - 渲染也不同：gxllll 是 `default` 纹理（偏暗），HDF5 是 `linear`；Minhao 用另一个渲染器，机械臂是绿、蓝、黄色（`$CR/lib/crit/render.py`、`translate.py`）。
- 已有数据里，同一来源成败都有的只有 Minhao 的分叉续写。critic 在没见过的 S1、S2 续写上：最终进度 AUC 0.814，成功概率头 0.939；DGAC 是 0.856 和 0.943（`metrics.json` 的 `minhao_auc_*`）。

### 1.3 pi0_check 的回合（同策略、同场景）

B 侧三个模型在留出任务上有 48 个格子，每格 50 次，共 2,400 次，成功 619 次。初始状态 0–49，seed 7，replan 5，`layout_eval --perturb none`（带颜色修正）；协议见 `$PC/GOAL.md` 第 1.3 节。

| 模型 | 检查点 | 指令 | 任务 | 格子 | 结果文件 |
|---|---|---|---|---|---|
| b32、b36 | 10000、20000、29999 | true | S1 S2 O1 O2 | 各 12 | `$PB/outputs/eval/<模型>/<步>/true/<suite>/task_XX.json` |
| b32、b36 | 29999 | butter、empty | O1 O2 | 各 4 | 同上，`true` 换成指令 |
| b0 | 10000、20000 | true | S1 S2 O1 O2 | 8 | `$PB/outputs/eval/b0/<步>/true/...` |
| b0 | 29999 | true | S1 S2 O1 O2 | 4 | `$RL/outputs/eval/b0h/none/<suite>/task_XX.json` |
| b0 | 29999 | butter、empty | O1 O2 | 4 | `$PB/outputs/eval/b0/29999/<指令>/...` |

- 按任务的成功次数：S1 186/450，S2 53/450，O1 136/750，O2 244/750。
- 1,781 次失败里，883 次在结束时有别的物体在目标区域里（`.layout.json` 里目标以外的物体 `goal_predicates.at_end` 为真）：Object 的 1,120 次失败里 624 次是别的物体进了篮子，Spatial 的 661 次里 259 次是另一只碗在盘子上。
- **没有画面**：`libero_icl/eval_libero.py` 只给每格的第 0 次试验存一段 224×224、10 fps 的俯视视频，不存腕部，不存状态。所以要重跑并存画面（第 3.2 节）。
- 评测是确定的：b0h 的 S2、O2 在 p5wsv 上用我们的代码复核，逐次相同（`$PB/PROGRESS.md` 协议复核一节）。
- 检查点都在：`$PB/outputs/checkpoints/pc_{b32,b36}/run/{10000,20000,29999}`，`$CF/outputs/checkpoints/b0/run/{10000,20000,29999}`。
- 速度：每次试验 11–15 秒（b32 第 29999 步 true 的中位数 11.0 秒，b0 empty 14.8 秒，`task_XX.json` 的 `seconds`）。B 当时每张卡跑 3 个进程（`$PB/scripts/run_cells.sh`）。
- 环境常量（`$PB/code/libero_icl/common.py`）：渲染 256×256，给模型前转 180° 再缩到 224；先空跑 10 步；最多步数 Spatial 220、Object 280、Goal 300、LIBERO-10 520。成功的那一步循环立刻结束。

### 1.4 子任务标签

- `$ZW/embodied_icl/outputs/subtasks/libero_raw/<suite>/<任务>.json`：6,500 条示范，每条 1–4 个子任务，名字如 `grasp milk_1`、`in milk_1 basket_1_contain_region`。示范在最后一个子任务结束后还有约 11 步（中位数 11，范围 1–62）。
- 标注器 `$ZW/embodied_icl/eicl/libero_subtasks.py`（sha256 前 16 位 `10941fcfd45b02f0`）：`StepLabeler` 只读仿真器，文件头写明可以给策略回合打标签。
- 画面和步的对应：标签的第 e 步是录制的第 e 个仿真状态，HDF5 的 `obs[t]` 是执行第 t 个动作之后录的，所以第 e 步的画面是 `obs[e-1]`（`$ZW/reports/libero_subtasks_viz_20261205/REPORT.md` 第 41 行，核对过关节角）。critic 用的是 `obs[e]`，差 1 步，在 ±5 步的容差以内。

### 1.5 模型和环境

- 本地没有 Qwen-VL：`shared/models` 只有 openvla-7b、paligemma_tokenizer、pi05_base、pi05_libero、sam3、vggt；`~/.cache/huggingface/hub` 是空的。
- 网络（2026-12-07 从 gl5th 查）：hf-mirror.com 能访问，huggingface.co 不能；PyPI 和 GitHub 能访问（走 `HTTPS_PROXY`）。p5wsv、7qgg5 上没查过。
- hf-mirror 上有（`/api/models` 查的）：

| 模型 | 底座 | 输出 | 大小 |
|---|---|---|---|
| `Qwen/Qwen3-VL-8B-Instruct` | — | 通用 | 17.5 GB |
| `Qwen/Qwen3-VL-4B-Instruct` | — | 通用 | 8.9 GB |
| `Qwen/Qwen3.5-9B` | — | 通用，原生多模态（2026-02） | 19.3 GB |
| `teetone/RoboReward-8B`（arXiv:2601.00675） | Qwen3-VL-8B-Instruct | 回合结束时的进度分 1–5 | 17.6 GB |
| `Philip-MIT/SOLE-R1-8B`（arXiv:2603.28730） | Qwen3-VL 8B | 先推理，再给进度 % | 17.6 GB |
| `robometer/Robometer-4B`（arXiv:2603.02115） | Qwen3-VL-4B-Instruct | 逐帧进度、逐帧成功、轨迹偏好；结构是 `RFM`，要用它 GitHub 上的代码 | 8.9 GB |

  另有 `aliangdw/Robometer-4B-LIBERO`、`jesbu1/robometer-4b-fft-libero` 这类在 LIBERO 上微调过的版本，可能见过留出任务，不用。
- 包（PyPI，2026-12-07）：vllm 0.34.0（要求 torch==2.14.0），trl 1.19.0，transformers 5.26.0，peft 0.22.0，deepspeed 0.20.2；rewardgen 0.1.4.5（SOLE-R1 的推理接口）钉死 torch 2.10.0、transformers 5.5.4、vllm 0.19.1。现有的 conda 环境里都没有 vllm、trl、peft、deepspeed。
- **CUDA 版本**：
  - p5wsv 和 r5hcz 都是 8 张 H20（97,871 MiB），驱动 535.261.03（`$PB/PROGRESS.md` M0）。
  - PyPI 上的 torch 2.14.0 默认用 CUDA 13.0（依赖 `cuda-toolkit==13.0.3`）。CUDA 13 要 580.65 以上的驱动（NVIDIA cuda-python 的安装说明），在这两台机器上跑不了；CUDA 12 的版本要 525.60 以上，可以跑。torch 2.10.0 用的是 CUDA 12.8。
  - PyTorch 的 cu126 索引有到 2.14.1+cu126 的版本。我们现有的环境都是 cu126（openpi 环境 torch 2.7.1+cu126，zero-wam 环境 2.9.0+cu126）。

### 1.6 相关工作（写报告时对照）

- RoboReward、Robometer、SOLE-R1 见上表。SOLE-R1 是 SFT 加 RLVR，报告在 24 个没见过的任务上好于 Robometer 和 RoboReward。
- CriticHack（arXiv:2610.02527）：用 Robometer 当奖励微调策略开抽屉，成功率升了 10.2 个点，开错抽屉的失败也升了 10.9 个点。和问题 5 是同一件事。
- arXiv:2611.39097：在线奖励里，VLM 当"这一步完成了没有"的验证器，比直接给整体进度好。本任务的 `sub` 查询就是这种用法。
- "SFT Memorizes, RL Generalizes"（arXiv:2501.17161）；arXiv:2604.06628 给出了反例。

## 2. 规则（两个会话都要遵守）

- **只写自己的目录**：A 只写 `$VA`；B 只写 `$VB` 和 `$VC/report/`。不写对方的目录，不改本文件。要用对方的代码，就 `git clone` 到自己的目录，切到对方打的 tag。
- **只读**：`$CR`、`$PC`、`$CF`、`$RL`、`$LT`、`$ZW/embodied_icl`、`$ZW/latent_e51`、`$ZW/libero_latent`、`$ZW/cappro`、`$ZW/icl`、`$ZW/reports`、`$ZW/paper_icml2027`、`$JD`、`/high_perf_store3/users/fuhu/shared`。
  - 不往这些地方写任何文件，包括 `__pycache__`、锁文件和 git 元数据；只读的仓库用 `git --no-optional-locks` 查。
- **不装包**到 `$ZW/conda_envs`。新环境建在自己目录的 `envs/` 下，`pip freeze` 存进 PROGRESS.md。
- **缓存和临时文件**放在自己目录的 `.cache/` 下：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_HOME`、JAX 编译缓存。根目录只剩约 3 GB，`/tmp` 很小。
- **下载**：`HF_ENDPOINT=https://hf-mirror.com`，只在下载那一步设 `HF_HUB_OFFLINE=0`。模型放自己目录的 `models/`，记下每个文件的 sha256。不用、不写任何 token。
- **划分**（第 3.1 节）：留出任务 S1、S2、O1、O2 的任何数据都不能进训练，包括新跑的回合、HDF5 示范、gxllll 失败和 Minhao 分叉。测试时只用留出任务的 demo 0（demo 0 自己用 demo 1）当参照，和 critic 的协议一样。
- **不按测试结果调参**：查询、帧的取法、提示词、读出方式和判定规则，都在任何方法跑测试之前定好（第 3、6 节）。选模型、定阈值只用 val；测吞吐、试提示词也只用 val。每个方法的测试只跑一次，放在它定下来以后；看到结果后只修 bug，修过的写进报告。B 在 M5 以前不看 A 的测试结果。
- 工程约定：git 命令用绝对路径；后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；运行时设 `PYTHONDONTWRITEBYTECODE=1`；凭据不写进文件和日志。
- 执行记录：A 写 `$VA/PROGRESS.md`，B 写 `$VB/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 数据和查询（A 做，B 用）

### 3.1 划分

| 角色 | HDF5、Minhao | gxllll | 新回合 | 用途 |
|---|---|---|---|---|
| train | 训练任务的 demo 0–39 | 训练任务，rank % 5 ∈ {2, 3, 4} | 训练任务，初始状态 0–39 | 梯度更新 |
| val | demo 40–44 | rank % 5 == 1 | 初始状态 40–44 | 标定阈值，选模型 |
| test_seen | demo 45–49 | rank % 5 == 0 | 初始状态 45–49 | 见过的任务 |
| test_unseen | S1 S2 O1 O2 的全部 | 同左 | 同左 | 没见过的任务 |

- 前两列和 critic 相同（`$CR/lib/crit/data.py` 的 `split_of`、`is_val`），所以 critic 的数可以直接对照。
- 训练任务 = 130 个任务去掉 S1 S2 O1 O2，共 126 个。新回合只在 LIBERO-40 的 36 个训练任务上跑。

### 3.2 新回合

**录制**：在评测循环外面包一层，像 `layout_eval` 那样替换 `libero_icl.common.make_env` 返回的 env 的方法，不改原代码。每次试验记下：
- 每一帧的俯视和腕部画面：256×256，已转正，也就是 `common.obs_to_images` 缩放之前的样子。第 0 帧是空跑 10 步之后策略看到的第一帧，第 i 帧是第 i 个策略动作之后的观测，最后一帧是结束那一步的观测；
- 动作，8 维状态，每一帧的 MuJoCo 扁平状态（`sim.get_state().flatten()`），每次试验的 `env.sim.model.get_xml()`（固定件的位置不在扁平状态里，原样重渲染要用）；
- 每一帧的 `StepLabeler` 输出（目标谓词、抓取、隐含步骤），和画面来自同一个仿真状态；第 0 帧调一次 `reset()`（它记下抬起判断用的初始高度）；
- 成败，成功的那一帧，模型、检查点、指令条件、初始状态、代码版本。

帧号的对应：成功回合的成功帧 = `task_XX.json` 里这次试验的 `steps` + 1；失败回合共 `steps` + 1 帧；`.layout.json` 里的 `first_step` 换成帧号也要加 1。单元测试逐次核对。

画面每帧单独压成 JPEG（质量 95），一次试验存一个文件。存下的就是 `vc.frames`（第 3.3 节）对这一帧的输出，读的时候不再压第二次。不用视频编码：帧间压缩会把相邻帧混在一起。

**格子**：

| 用途 | 模型和检查点 | 指令 | 任务 | 格子 | 次数 |
|---|---|---|---|---|---|
| 测试（重跑） | 第 1.3 节的 48 个格子 | | S1 S2 O1 O2 | 48 | 2,400 |
| 训练、val、test_seen | b32、b36、b0 × 第 10000、29999 步 | true | 36 个训练任务 | 216 | 10,800 |
| 同上 | b32、b0 × 第 29999 步 | empty | 36 个训练任务 | 72 | 3,600 |

- 参数照 `$PB/scripts/eval_cell.sh`：`--perturb none`，50 次，初始状态 0–49，seed 7，replan 5，`--exclude ""`，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID` 等于 `CUDA_VISIBLE_DEVICES`；另加 `--video 0`。
- 不调用、不 source `$PB` 下的脚本：`eval_cell.sh` 默认把结果和日志写进 `$PB`，`$PB/env.sh` 把 `ICL_ROOT`、`TMPDIR`、`HF_HOME` 和 JAX 缓存都指到 `$PB`。复制到 `$VA` 以后，所有根目录和缓存变量都换成 `$VA` 下的。
- `empty` 用来多得一些"做了别的事"的失败：LIBERO-Goal 的 10 个任务在同一个场景里，不给指令时策略多半去做别的目标。
- 每张卡 3 个进程。每次 11–45 秒（LIBERO-10 失败的回合最长 520 步），预计 4–6 小时。
- **复现核对**：48 个留出格子，加上 b32、b36 第 29999 步的 8 个门槛格子（`$PB/outputs/eval/<模型>/29999/true/` 里的 Spatial 4、6 和 Object 4、9），逐次比成败和步数。
  - `rollout` 以重跑的结果为准，第 1.3 节的 619 次成功可能因此变动；不一致的逐次列进报告。
  - b0 第 29999 步的 4 个留出格子原来是在 xl5lq 上用 relayout 的代码跑的，p5wsv 上只复核过 S2、O2。

**回合的子任务标签**：用 `eicl.libero_subtasks` 的 `demo_events` 和 `assemble_subtasks`，隐含步骤用这个任务 HDF5 标签里的 `canonical_implicit`。
- 所有回合（成功和失败）用同一条规则："抓 X"的结束帧是第一段抓取开始的那一帧（`StepLabeler` 的抓取标志，至少 3 帧，相隔不超过 10 帧的合并，和 eicl 一样）。其余子任务照 eicl：谓词变真、并且一直保持到回合结束的那一帧。示范的标签不变（eicl 取导致放置的最后一次抓取）。
- 核对：train 角色里只抓了一段的成功回合上，这条规则和 eicl 原规则相差不超过 5 帧的比例应 ≥ 95%。抓了不止一段的回合，两种规则的差单独报告。

### 3.3 回合库

A 的代码 `$VA/code` 里的 `vc` 包统一读所有来源。B 只通过 `vc` 读数据。

- **索引** `$VA/data/episodes.jsonl`，每条回合一行：编号、来源（hdf5 / gxllll / minhao / rollout）、suite、任务、留出名（S1 等）、角色、模型、检查点、指令条件、示范编号或初始状态、帧数、成败、成功帧、子任务名和结束帧、"别的物体在目标区域"标记、画面位置。
- **画面统一**（`vc.frames`）：转正（HDF5、Minhao 转 180°；gxllll 和新回合本来就是正的）→ 缩放到 256×256（128 的用双三次插值放大）→ JPEG 质量 95 编解码一次。所有来源、所有方法（包括零样本的奖励模型）都走这一个函数，这样各来源的分辨率和压缩痕迹一样。统一后的 JPEG 可以缓存在 `$VA/data/frames/`，供 B 直接读。
- **已有来源**的画面不复制，`vc` 从原位置只读。
  - HDF5：子任务结束帧按第 1.4 节换成画面编号（第 e 步 → `obs[e-1]`）。有 27 条示范最后一帧目标不成立（标签里 `success` 为假），不进 `done` 查询；其中 2 条是 S2 的 demo 21、45，所以 `demo_gx` unseen 是 198 条示范。
  - Minhao：续写接在它的历史帧后面，当成一条回合（`history_<t>` 的前 t 帧，再加续写）。最后一帧的 `done` 标签用 `_result.json` 的 `success_final`；critic 用的是 `success_any`，两者有不一致的续写，用 `success_any` 的版本另报一份，供和 critic 对照。

### 3.4 查询

所有方法看到的输入完全相同：查询文件里写死每个查询用哪几帧、哪个参照、什么指令、标签是什么。

- **任务指令**：一律用任务自己的指令（`task_XX.json` 顶层的 `prompt`，和 HDF5 里的 `language_instruction` 相同），不用发给策略的指令（`butter`、`empty` 格子里不一样）。单元测试核对。
- **`done`（任务完成了没有）**，在第 t 帧问：
  - 输入：从第 0 帧到第 t 帧均匀取 8 帧俯视画面（`round(linspace(0, t, 8))`，去重），第 t 帧的腕部画面，任务指令。
  - 标签：第 t 帧时任务的全部目标谓词是否为真。新回合用录下的谓词；示范是 t ≥ 最后一个子任务的结束帧；gxllll 都是 0；Minhao 见第 3.3 节。
  - 回合的成败分数就是最后一帧的 `done`；第 0 帧的 `done` 用来查来源线索。
- **`sub`（这一步完成了没有）**，在第 t 帧问第 k 个子任务：
  - 输入：参照示范第 k 个子任务结束帧的俯视和腕部画面；当前回合第 t−10、t−5、t 帧的俯视画面（不够的取第 0 帧）和第 t 帧的腕部画面；子任务的文字；任务指令。
  - 每个时间点都对参照示范的每个子任务问一次（读出要用），k 按参照示范的顺序。
  - 标签：回合自己的同名子任务在第 t 帧是否已经完成。参照里有、回合里没有的子任务，标签全是 0。130 个任务里有 8 个任务的示范之间子任务顺序不一样，在报告里列出来。
  - 子任务的文字由名字按固定规则生成，例如 `in milk_1 basket_1_contain_region` → "the milk is in the basket"。全部名字的对照表放进报告。
- **提示词**（英文，写死在 `vc.prompts` 里，零样本和训练用同一套）：
  - 只答模式：最后一句是 `Answer yes or no.`。分数 = 第一个回答 token 上 yes 的概率，在 yes、no 两类 token 之间归一化。
  - 推理模式：最后一句换成"先在 `<think></think>` 里推理，再在 `<answer></answer>` 里答 yes 或 no"。贪心解码，分数取 `<answer>` 之后第一个 token 上 yes 的归一化概率。没有 `<answer>` 或者回答被截断的，分数记 0.5，比例写进报告。
  - 奖励模型用各自的格式：RoboReward 的 1–5 分取期望；SOLE-R1 取进度 %；Robometer 取逐帧成功概率。画面同样来自 `vc.frames`，帧同样来自查询文件。
- **时间点**：
  - 示范：每 5 帧一个，加最后一帧；gxllll 的 `done`：每 10 帧一个，加最后一帧；Minhao 的 `done`：第 0 帧和最后一帧；
  - 新回合的 `done`：每 10 帧一个，加最后一帧；
  - 新回合的 `sub`：每 5 帧一个，只在固定子集上做。unseen 每个留出任务 200 条，成功和失败各一半，成功不够就用全部成功，其余用失败补足；val 和 test_seen 里每个训练任务各 10 条；seed 0 抽取。
- **`gvl`**（只给 `zs_gvl` 用）：16 帧均匀取，用 seed 0 打乱顺序，写死在查询文件里；只有 unseen。
- **规模**：默认 8 帧、256×256，不再调。
  - A 只用 val 查询测吞吐，只答模式和推理模式分开测。
  - 一个方法跑完全部 val 和测试查询如果超过 8 卡 2 小时，就按固定规则缩小 seen 和 val 的子集；两种模式可以缩得不一样；unseen 的 `done` 查询不缩。
  - 这些都在任何方法跑测试之前定好，写进 PROGRESS.md 和 `DONE_STAGE1.json` / `DONE_DATA.json`。
- 查询文件 `$VA/data/queries/<集合>_<角色>_<类型>.jsonl`。定好后，查询文件、`episodes.jsonl` 和 `vc/prompts.py` 的 sha256 写进 `DONE_STAGE1.json` 或 `DONE_DATA.json`，之后不再改。

### 3.5 测试集

| 集合 | 内容 | unseen 的回合数 | 查询 |
|---|---|---|---|
| `demo_gx` | critic 原来的测试集：HDF5 示范（成功）对 gxllll（失败），来源不同 | 198 条示范 + 152 条失败 | `done`；`sub` 只在示范上 |
| `rollout` | 第 3.2 节的新回合，同策略、同场景 | 2,400 条，619 条成功（以重跑为准） | `done`；`sub` 在子集上 |
| `branch` | Minhao 的分叉续写，同来源 | S1、S2 的 300 个分叉点 × 6 条 = 1,800 条 | `done`（第 0 帧和最后一帧） |

- 每个集合都有 val、test_seen、test_unseen 三份（按第 3.1 节）。
- `rollout` 的 test_seen 是 36 个训练任务 × 初始状态 45–49 × 8 种条件 = 1,440 条。
- `demo_gx` 的 val 和 test_seen 算 AUC 时，和 critic 一样只用有 gxllll 失败的 36 个任务的示范（critic 的 test_seen 是 180 条对 226 条，去掉第 3.3 节那 27 条里落在这里的，会少几条）；边界 F1 用全部示范。

### 3.6 指标和读出（`vc.score`，A 写，B 照用）

输入是每个查询的分数（`predictions/<方法>/<查询文件名>.jsonl`，每行 `qid` 和 `score`），输出 `metrics/<方法>.json`。每个方法都要跑 val（`zs_gvl` 只作描述，不跑）。

- **AUC_end**：最后一帧 `done` 的分数，成功对失败。这是主指标。
- **AUC_first**：第 0 帧 `done` 的分数。
  - "有来源线索"：`demo_gx` unseen 上 |AUC_first − 0.5| ≥ 0.1，并且 95% 区间不含 0.5。
  - `rollout` 上同一个（任务，初始状态）的第 0 帧在 9–15 种条件下都一样，AUC_first 反映的是初始状态难不难，不是来源。所以 `rollout` 只作对照：同时报告"初始状态先验"的 AUC（同一个任务和初始状态在其余条件下的成功率当分数）。
- **边界 F1@10、F1@5**：
  - 读出：按顺序找第 k 个子任务。在上一个边界之后，`sub` 分数连续两个时间点 ≥ θ_sub，其中第一个时间点就是第 k 个边界。
  - θ_sub 在同一集合的 val 上选，使 val 的 F1@10 最大。critic 在 `demo_gx` 上沿用它原来在示范 val 上标定的读出（就是同一集合的 val）；在 `rollout` 上，从它自己的候选读出参数（`crit.evaluate` 的 `candidates`）里按 `rollout` val 重新选。
  - 匹配和 critic 一样：全部回合合并，±10 / ±5 帧内一对一。新回合的真值来自第 3.2 节的标签；失败的回合可能只有 0 或 1 个边界，多报的都算错。
- **进度 ρ**：进度 = (已到达的子任务数 + 下一个子任务的 `sub` 分数) / M。标签进度用 eicl 的 `progress_from_subtasks`（和 critic 相同）。算逐回合的 Spearman 再取平均，只算成功的示范和回合。
- **分叉排序**：同一分叉点里，成功续写的 AUC_end 分数高于失败续写的比例，平局算 0.5。critic 的分叉排序用的是动作块（事前预测），这里看的是续写的画面（事后），对照时要写明。
- **抓错物体**（只在 `rollout` unseen 上）：θ_done 在 `rollout` val 上按平衡准确率选。报告"别的物体在目标区域"的失败里分数 ≥ θ_done 的比例（FPR_wrong），以及其余失败里的这个比例。
- **误报和提前**：失败回合里任何一个时间点的 `done` ≥ θ_done 的比例；成功回合里第一次 ≥ θ_done 比成功帧早 10 帧以上的比例。
- **区间和比较**：bootstrap 1000 次，按簇重采样。`rollout` 的簇是（任务，初始状态），在每个留出任务里重采样；`demo_gx` 的簇是回合；`branch` 的簇是分叉点。比较两个方法时，两边用同一组重采样，得到差值的 95% 区间。
- 每个留出任务单独再报一遍。
- **哪些方法有哪些指标**：只有 `done` 的方法（三个奖励模型）没有 F1；ρ 只有能给逐帧进度的方法才有（有 `sub` 的方法、`zs_gvl`、`zs_sole`、`zs_robometer`）。没有的指标在表里写"无"，对应的比较也写"无"。

## 4. A：数据和评测（p5wsv）

### 4.1 目录和代码

- `$VA/code`：`git init`。`vc` 包（读数据、画面、查询、提示词、打分），录制模块，脚本和测试。打两个 tag：
  - `vc_a_m1`：已有来源、查询生成、提示词、打分；
  - `vc_a_m2`：加上新回合和全部查询文件。
  - 之后如果修了打分的 bug，打新 tag，写进 `DONE_A.json`。最终的数都用 `DONE_A.json` 里写的那个版本算。
- 克隆（只读用，切到指定版本）：
  - `$PB/code` 的 `pc_b_m1`（c000691），跑策略；
  - `$LT` 的 `layout_m1`（5d22a59），`layout_eval` 和颜色修正；
  - `$CR` 的 92526ba，critic 和基线的模型代码。
- `eicl`（`StepLabeler` 和颜色修正）照 `$PB/env.sh` 的做法，把 `$ZW/embodied_icl` 放在 PYTHONPATH 上只读使用（它不是 git 仓库）。开头记下 `eicl/libero_subtasks.py` 的 sha256。
- `$PB/lib/pb_site/sitecustomize.py` 复制到自己目录，放进 PYTHONPATH。它防止 numpydantic 往 conda 环境里写文件。

### 4.2 环境

- 跑策略：`$ZW/conda_envs/openpi`。环境脚本照 `$PB/env.sh` 抄一份到 `$VA`，PYTHONPATH 换成自己的克隆，根目录和缓存变量换成 `$VA` 下的（第 3.2 节）。
- 零样本 VLM：在 `$VA/envs/` 下另建环境。
  - torch 用 CUDA 12 的版本（第 1.5 节）。
  - 优先用 vLLM：找一个支持 Qwen3-VL、又能配 CUDA 12 的 torch 的版本。vLLM 装不上，就用 transformers 推理，记下吞吐。
  - rewardgen、Robometer 的依赖和主环境冲突时，各建一个环境。
- M1 里回合用 7 张卡，留 1 张给零样本环境的冒烟和测吞吐。

### 4.3 基线

方法：critic 主模型、`critic_s2k`、DGAC 价值（`value_dgac`）、进度回归（`progress_reg`）、SigLIP 余弦、t/T。权重只读（`$CR/outputs/models/<名字>/model.pt`）。

- **`demo_gx`**：critic 已有逐回合的输出 `$CR/outputs/eval/curves/<方法>.json`（键是 `$CR/outputs/features/bank/episodes.json` 的行号；`p` 是逐帧进度，`det` 是检出的边界，`value` 是最后一帧的成功概率头）。把它们换成 `vc` 的预测格式，这样可以和 VLM 成对比较。
  - 单元测试：在 critic 原来的 200 + 152 条上重算，要和 `metrics.json` 相同（unseen AUC 0.710、F1@10 0.412）；然后在 198 + 152 条上算。
- **`branch`**：critic 没有存逐条续写的分数，直接引用 `metrics.json` 的 `minhao_auc_*`，不做成对比较。
- **`rollout`**（三份都要算）：
  - 图像：新回合是 `linear` 纹理、256、已转正；critic 的统一格式是 HDF5 那样的 128、原方向、`linear`。所以转回 180°、缩到 128，不用 gxllll 的 U-Net（那个是把 `default` 纹理转成 `linear` 的）。特征校正用 critic 给本机渲染的那一种（`$CR/outputs/models/translators/feat_align.json` 里 render → recorded 的那组）；`feat_align.npz` 里没有这一组就不校正。用了哪种写进 PROGRESS.md。
  - 先核对：取 20 个仿真状态，256 渲染再缩到 128，和直接渲染 128 比 SigLIP 特征的余弦，结果写进 PROGRESS.md。
  - 读出参数按第 3.6 节在 `rollout` val 上重新选；θ_done 也在 `rollout` val 上定。
  - critic 的回合分数有两种读法（最终进度、成功概率头），按 `rollout` val 的 AUC_end 选一种进第 6 节的比较，另一种也列出来。
  - t/T：按参照示范的相对时间换算边界，和 critic 的 `time` 一样。

### 4.4 零样本 VLM

| 名字 | 模型 | 查询 |
|---|---|---|
| `zs_qwen3vl8b` | Qwen3-VL-8B-Instruct，只答模式 | `done`、`sub` |
| `zs_qwen3vl8b_cot` | 同上，推理模式 | `done`、`sub` |
| `zs_gvl` | Qwen3-VL-8B-Instruct，GVL 式（arXiv:2411.04549）：打乱顺序的 16 帧，逐帧给进度 | `gvl`；只报 ρ（`demo_gx` unseen 的示范）和最终进度的 AUC（`rollout` unseen），不进第 6 节的选择 |
| `zs_roboreward` | RoboReward-8B | `done` |
| `zs_sole` | SOLE-R1-8B | `done` |
| `zs_robometer` | Robometer-4B | `done`；逐帧进度另算 ρ |
| `zs_qwen35_9b`（时间不够时最先砍） | Qwen3.5-9B，只答模式 | `done`、`sub` |

- 三个机器人奖励模型：读它们的模型卡和数据集说明，写下训练数据里有没有 LIBERO、有哪些任务。有 LIBERO 的，它们在没见过的任务上的数标"可能见过"。
- 测试查询只在 M3 跑，每个方法一次。

### 4.5 输出

- `$VA/data/`：`rollouts/`（每格的 `task_XX.json`、`.layout.json` 和逐次的回合文件）、`episodes.jsonl`、`queries/`、`frames/`（可选）。
- `$VA/outputs/`：`predictions/<方法>/`、`metrics/<方法>.json`、`report/`。
- `$VA/DONE_STAGE1.json`：`vc_a_m1` 的提交号；`demo_gx`、`branch` 的查询文件；第 3.4 节说的 sha256；回合数。
- `$VA/DONE_DATA.json`：`vc_a_m2` 的提交号；全部查询文件和 sha256；复现核对的结果；每个集合每个角色的回合数、成功数、失败数。
- `$VA/DONE_A.json`：A 的方法列表，每个方法的 metrics 路径，最终打分用的 `vc` 版本。

## 5. B：训练（7qgg5）

### 5.1 目录和代码

- `$VB/code`：`git init`。训练、推理、打分脚本和测试。
- `$VB/vc_code`：`$VA/code` 的克隆。先切 `vc_a_m1`，`DONE_DATA.json` 出来后切 `vc_a_m2`，M5 切到 `DONE_A.json` 里写的版本。只用它读数据、生成查询、写提示词和打分，不改它；发现 bug 就写进 PROGRESS.md，停下来问我。`vc` 要用的 numpy、pillow、h5py、pyarrow、scipy 装进自己的环境。

### 5.2 环境

- M0 先查机器：GPU 型号、张数、显存、驱动版本。驱动是 535 的话，torch 只能用 CUDA 12 的版本（第 1.5 节）。
- 训练环境建在 `$VB/envs/`。默认 TRL（SFT 和 GRPO）加 PEFT，生成用 vLLM（colocate）。vLLM 配不上 CUDA 12 时，改用 transformers 生成，或者换 EasyR1 / verl。选了哪个、为什么，写进 PROGRESS.md。
- 冒烟测试：Qwen3-VL-8B-Instruct 读 9 张图生成；SFT 走 1 步；GRPO 走 1 步；记下显存和速度。

### 5.3 训练数据

只用 train 角色的回合，查询用 `vc` 按第 3.4 节同样的规则生成。和测试只有两处不同：`sub` 的参照可以随机换成同任务的另一条训练示范；`done` 和 `sub` 的时间点在回合里随机取。

| 名字 | 数据 |
|---|---|
| `demo` | HDF5 训练示范（126 个任务）：`done`（最后一个子任务结束前的帧是负例，之后的是正例）和 `sub` |
| `x` | `demo` 加 gxllll 的训练失败（都是负例），也就是 critic 用的那种数据 |
| `s` | `demo` 加新回合（train）和 Minhao 训练续写；Minhao 不超过 20% |

- 每批正负各半，按来源和查询类型分层。默认每个 SFT 模型 6 万个查询，训 1 遍。
- 测试：训练取样器碰到的回合全部是 train 角色；训练代码不打开 `test_*` 的查询文件；用 `vc` 按测试规则生成的 val 查询和 A 的 val 查询文件逐条相同。

### 5.4 模型

| 名字 | 起点 | 数据 | 方法 | 里程碑 |
|---|---|---|---|---|
| `sft_demo` | Qwen3-VL-8B-Instruct | `demo` | SFT，只答模式 | M1 |
| `sft_x` | 同上 | `x` | SFT，只答模式 | M1 |
| `sft_s` | 同上 | `s` | SFT，只答模式 | M2 |
| `rl_base` | Qwen3-VL-8B-Instruct | `s` | GRPO，推理模式 | M3，先做 |
| `rl_sft` | `sft_s` | `s` | GRPO，推理模式 | M3，后做 |

- 默认 LoRA（r 64，语言模型的全部线性层），视觉塔冻结，5 个模型用同一种做法。要不要换全量微调，只在 M1 根据 `sft_demo` 的 val 决定一次，之后不再换。
- SFT 默认：学习率 1e-4，cosine，warmup 3%，全局 batch 64，bf16，loss 只算回答。训 1 遍，取最后的检查点。
- GRPO 默认：
  - 每个提示 8 个回答，温度 1.0，回答最长 384 token，每步 32 个提示，400 步；
  - 奖励 = 答对 1 分 + 格式对 0.1 分；8 个回答奖励全相同的组没有梯度，框架支持的话换新的提示补上（DAPO 的动态采样），不支持就用普通 GRPO，写进 PROGRESS.md；
  - 每 50 步存一个检查点，在 `rollout` val 上测，按 val 的 AUC_end 选；
  - 每个 RL 模型最多跑 12 小时。val 到第 400 步还在升、时间也够，可以加到 800 步。
- 记录：loss、奖励、val 准确率、回答长度、KL，画进报告。
- 时间不够时按这个顺序砍：先不加 800 步，再砍 `rl_sft`。

### 5.5 评测

- 5 个模型都定下来以前，只跑 val。测试查询只在 M4 跑，每个模型一次。
- 预测写进 `$VB/outputs/predictions/`，用 `vc.score` 算指标。`sft_*` 用只答模式，`rl_*` 用推理模式。
- M5 以前不打开 A 的测试预测和测试指标（`$VA/outputs/` 下 `test_*` 的部分）。
- M5 用 `DONE_A.json` 里写的 `vc` 版本把 B 的全部指标重算一遍（只重算分数，不重跑推理），和 A 用同一个版本。

## 6. 判定规则（评测前定好）

主指标：`rollout` test_unseen 的 AUC_end（4 个留出任务合并）。其他指标作补充。

**两个方法比**（第 3.6 节的成对 bootstrap，差 = 前者 − 后者）：
- "高于"或"低于"：差的绝对值 ≥ 0.05，并且 95% 区间不含 0；
- "没有明显差别"：差的绝对值 < 0.02，并且区间含 0；
- 其他：不确定。

F1@10 用同样的阈值。某个方法没有某项指标时，这项比较写"无"。

| 问题 | 比较或判断 |
|---|---|
| 1 零样本 | 零样本方法里 `rollout` val 的 AUC_end 最高的那个，对 critic：`rollout` 和 `demo_gx` 的 unseen AUC_end。F1@10 另选：有 `sub` 的零样本方法里 `demo_gx` val 的 F1@10 最高的那个，对 critic 比 `demo_gx` 和 `rollout` 的 unseen F1@10 |
| 2 来源 | 每个方法 `demo_gx` 和 `rollout` 的 unseen AUC_end 并排列出；按第 3.6 节判断有没有来源线索 |
| 3 SFT | `sft_s` 对 `zs_qwen3vl8b`；`sft_s` 对 `sft_demo`；`sft_x` 对 `sft_demo` |
| 4 RL | `rl_base` 对 `sft_s`；`rl_sft` 对 `sft_s`；`rl_base` 对 `zs_qwen3vl8b_cot`（区分推理提示和 RL 训练的作用）；每个模型的差距 = `rollout` test_seen 的 AUC_end − test_unseen 的 AUC_end |
| 5 抓错物体 | 每个方法的 FPR_wrong 和其余失败的比例；前者高 10 个百分点以上并且差值的 95% 区间不含 0，记为"会被抓错物体骗" |
| 6 E1.3 | 每个同时有这两项的方法：`demo_gx` unseen 的 F1@10 ≥ 0.7，并且 `rollout` unseen 的 AUC_end ≥ 0.8（点估计） |

总结论按下表读，取第一条符合的；都不符合就照实写"不确定"。"最好的 VLM"在 A 和 B 的全部 VLM 方法里（不含 `zs_gvl`）按 `rollout` val 的 AUC_end 选。

| 条件 | 结论 |
|---|---|
| 最好的 VLM 高于 critic，它在 `rollout` unseen 上的 AUC_end ≥ 0.8，在 `demo_gx` unseen 上没有来源线索 | VLM 当 critic 在没见过的任务上明显好于 critic，值得接进 A、B |
| 最好的 VLM 高于 critic，但 AUC_end < 0.8 或者有来源线索 | 比 critic 好，但还不够用，或者有来源线索 |
| 最好的 VLM 和 critic 没有明显差别，或者低于 critic | 在这个数据量下，VLM 没带来好处 |

问题 4 另外这样读："RL 泛化更好"要求 `rl_base` 或 `rl_sft` 在 unseen 上高于 `sft_s`，并且 seen 上和 `sft_s` 没有明显差别，或者差距比 `sft_s` 小 0.05 以上。

## 7. 报告

- **A**：`$VA/outputs/report/REPORT_A.md` 和图片内嵌的 `REPORT_A_inline.md`，脚本生成。内容：
  - 新回合：格子表，复现核对，每个集合的成败数，抓错物体的数量，抓取规则的核对；
  - 画面统一的做法，几张同一时刻不同来源的样例图；子任务名字的对照表，子任务顺序不一致的 8 个任务；
  - 基线和零样本方法的指标表（每个集合 × seen / unseen），每个留出任务单列；推理模式格式出错的比例；
  - 奖励模型的训练数据里有没有 LIBERO。
- **B**：`$VB/outputs/report/REPORT_B.md`：环境和版本，5 个模型的训练曲线、选出的检查点和指标表。
- **合并报告**（B 在 `DONE_A.json` 出来以后做）：脚本 `$VB/code/scripts/make_report.py` 生成 `$VC/report/REPORT.md`，数字写进 `$VC/report/numbers.json`，图放 `$VC/report/figures/`（PNG，`REPORT.md` 里用相对路径引用）。另生成一份图片内嵌成 base64 的 `REPORT_inline.md`：我只能看 md 文件。内容：
  - 总表：全部方法 × 三个集合的 unseen AUC_end、AUC_first、F1@10、ρ、分叉排序、FPR_wrong，带区间；seen 另一张表；
  - 第 6 节的每个比较：差、区间、结论；
  - 图：每个方法在 `rollout` unseen 上的 ROC；几条回合的 `done` 和 `sub` 分数曲线（成功、普通失败、抓错物体各一条）；RL 的奖励和 val 曲线；
  - 逐条回答第 0 节的 6 个问题；
  - 局限：每个模型只训一次；新回合只来自 B 侧三个策略和 36 个训练任务；`rl_*` 用推理模式而 `sft_*` 用只答模式，RL 的作用和推理提示的作用只能用 `zs_qwen3vl8b_cot` 部分分开；Minhao 的渲染器不同。

## 8. 里程碑和验收

### A（p5wsv）

- **M0 环境检查**（约 1 小时）：
  - 记下 `hostname`；8 张卡空闲（每张显存占用低于 4 GB，没有计算进程；容器自带的保活进程 `keep_gpu_alive` 不算）；
  - 渲染自检：用克隆里的 `contextflow/render_check.py`，8 张卡都应是 `top_sum` 17989059、`wrist_sum` 18617173（`$ZW/cappro/offload/p5wsv/logs/render_check.log`）；
  - 三个克隆在要求的版本；第 1.3 节的 48 个结果文件和全部检查点都在；
  - hf-mirror 和 PyPI 能访问；记下 `$VA` 所在盘的剩余空间。
- **M1 开跑新回合，转好已有来源**（4–6 小时）：
  - 录制模块写好，冒烟（1 个格子跑 2 次，帧号和 `steps` 对得上）后，在后台启动第 3.2 节的全部格子；
  - 零样本环境建好，Qwen3-VL-8B 下载好，用 val 查询测过两种模式的吞吐；
  - `vc` 读 HDF5、gxllll、Minhao，画面统一，划分，标签，查询生成，提示词，打分；`demo_gx`、`branch` 的查询文件定好；
  - 单元测试：留出任务和 test 角色的回合不在 train 里；子任务结束帧落在回合以内；`done` 标签和成功帧一致；查询里的指令是任务自己的指令；critic 的逐回合输出重算出 `metrics.json` 的数；`vc.score` 在合成数据上的 AUC、F1 和手算相同；
  - 打 tag `vc_a_m1`，写 `DONE_STAGE1.json`。
- **M2 新回合和查询文件**（回合跑完以后 2–3 小时）：复现核对做完；回合的子任务标签算好，抓取规则的核对通过；`rollout` 的查询文件定好；打 tag `vc_a_m2`，写 `DONE_DATA.json`。
- **M3 基线和零样本**（6–10 小时）：第 4.3、4.4 节的方法先跑 val，再把测试查询各跑一次；`metrics/` 齐全。
- **M4 报告**：`REPORT_A.md`、`REPORT_A_inline.md`、`DONE_A.json`。

### B（7qgg5）

- **M0 环境**（2–4 小时）：
  - 记下 `hostname`、GPU 型号、张数、显存、驱动；8 张卡空闲；
  - 训练环境装好，版本写进 PROGRESS.md；
  - Qwen3-VL-8B-Instruct 下载好，记下 sha256；
  - 第 5.2 节的冒烟测试通过。
- **M1 训练代码和两个先导模型**（`DONE_STAGE1.json` 出来以后，4–6 小时）：
  - 克隆 `vc` 并切到 `vc_a_m1`，第 5.3 节的测试通过；
  - `sft_demo`、`sft_x` 训完，在 `demo_gx`、`branch` 的 val 上测完；LoRA 还是全量微调定下来；
  - `$VB/code` 打 tag `vc_b_m1`。
- **M2 SFT 主模型**（`DONE_DATA.json` 出来以后，3–4 小时）：`sft_s` 训完；三个 SFT 模型在 `rollout` val 上测完。
- **M3 RL**（最多 24 小时）：`rl_base`、`rl_sft` 训完，选好检查点，曲线记进 PROGRESS.md。
- **M4 评测**：5 个模型在全部测试查询上各跑一次，写 `REPORT_B.md`。
- **M5 合并报告**：`DONE_A.json` 出来以后，写 `$VC/report/`。A 比 B 晚时，每 30 分钟查一次。

## 9. 什么时候停下来问我

- GPU 被别的任务占着；p5wsv 的渲染和预期值不同；7qgg5 少于 8 张卡，或者每张卡显存少于 75 GB。
- hf-mirror 或 PyPI 访问不了；Qwen3-VL-8B 在这台机器的驱动上跑不起来，换过 CUDA 12 的 torch 也不行。
- 要完成任务就必须往第 2 节列出的只读目录里写文件。
- 复现核对：2,400 次里不一致的超过 24 次，或者某个格子差 2 次以上，而且查不出原因。
- 抓取规则的核对不到 95%。
- 新回合的 train 角色里失败少于 1,000 次。
- 任何单元测试发现测试数据进了训练。
- B 发现 `vc` 的 bug；训练 loss 变成 NaN 或者发散。
- `$VC` 下的文件总量超过 1.5 TB。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- 训练或微调任何 VLA；改 critic。
- 把 VLM critic 接进策略、接进 B 的历史或重试；用它当奖励训练策略。
- 官方 π0（A32、A40）和别的策略的回合；LIBERO-90 上的回合；LIBERO-Gen；人手视频（E1.2）。
- 训练大于 9B 的模型；同一配置的第二个 seed。

## 附：goal 文本

### A：在 p5wsv 上新开一个 kiro-cli 会话，贴下面这段

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/vlm_critic/GOAL.md 的 A 部分（第 3、4 节）在本机（p5wsv）做 VLM critic 的数据和评测：M0 环境检查（8 卡空闲、渲染自检，克隆 pi0_check/B/code 的 pc_b_m1、layout_test 的 layout_m1、critic 的 92526ba）；M1 写录制模块（俯视和腕部每帧画面、动作、仿真状态、StepLabeler 输出），后台重跑 pi0_check 留出任务的 48 个格子，并在 36 个训练任务上跑 b32、b36、b0 的新回合；同时建零样本环境，写 vc 包（读 HDF5、gxllll、Minhao，统一画面，划分，标签，done 和 sub 查询，提示词，打分），定好 demo_gx 和 branch 的查询文件，打 tag vc_a_m1，写 DONE_STAGE1.json；M2 复现核对（和已有结果逐次比）、回合的子任务标签、rollout 的查询文件，打 tag vc_a_m2，写 DONE_DATA.json；M3 先在 val 上、再在测试查询上各跑一次 critic、DGAC、进度回归、SigLIP 余弦、t/T 和零样本 VLM（Qwen3-VL-8B 只答和推理、GVL 式进度、RoboReward-8B、SOLE-R1-8B、Robometer-4B）；M4 写 vlm_critic/A/outputs/report/REPORT_A.md、REPORT_A_inline.md 和 DONE_A.json。完成标准：第 8 节 A 的里程碑全部通过验收，每个数字都能追溯到 vlm_critic/A 下的文件或第 1 节列出的已有结果文件。执行记录写 vlm_critic/A/PROGRESS.md。只写 vlm_critic/A；不调用、不 source pi0_check 下的脚本；critic、pi0_check、contextflow_pi05、relayout、layout_test、embodied_icl、latent_e51、libero_latent、cappro、icl、reports、paper_icml2027、junjie_data 和 shared 都只读；不往 conda_envs 装包；留出任务的任何数据都不能进训练；查询、提示词和判定规则在跑测试之前定好，不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```

### B：在 7qgg5 上新开一个 kiro-cli 会话，贴下面这段

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/vlm_critic/GOAL.md 的 B 部分（第 5 节）在本机（7qgg5）训练 VLM critic：M0 记下机器配置，建训练环境（torch 的 CUDA 版本要配本机驱动；默认 TRL + PEFT + vLLM），从 hf-mirror 下载 Qwen3-VL-8B-Instruct，做冒烟测试；M1 等 vlm_critic/A/DONE_STAGE1.json，克隆 vlm_critic/A/code 并切到 vc_a_m1，用 vc 生成训练查询，训 sft_demo（只用 HDF5 示范）和 sft_x（再加 gxllll 失败），在 val 上测，定下 LoRA 还是全量微调，打 tag vc_b_m1；M2 等 DONE_DATA.json，切到 vc_a_m2，训 sft_s（示范加同来源的新回合和 Minhao 续写）；M3 用 GRPO（可验证奖励：仿真器的成败和子任务标签）先训 rl_base（从底座）再训 rl_sft（从 sft_s），按 val 选检查点；M4 5 个模型都定下来以后，在 A 的全部测试查询上各跑一次，用 vc 打分，写 vlm_critic/B/outputs/report/REPORT_B.md；M5 等 vlm_critic/A/DONE_A.json，用脚本写合并报告 vlm_critic/report/REPORT.md 和 REPORT_inline.md，按第 6 节事先定好的规则逐条回答第 0 节的 6 个问题。完成标准：第 8 节 B 的里程碑全部通过验收，每个数字都能追溯到 vlm_critic/A、vlm_critic/B 下的文件或第 1 节列出的已有结果文件。执行记录写 vlm_critic/B/PROGRESS.md。只写 vlm_critic/B 和 vlm_critic/report；vlm_critic/A、critic、pi0_check、embodied_icl、junjie_data 和 shared 都只读，vc 只用不改；M5 以前不看 A 的测试结果；不往 conda_envs 装包；只用 train 角色的数据训练，选检查点只看 val，不按测试结果调参。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
