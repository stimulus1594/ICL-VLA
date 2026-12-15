# 任务书：用官方的 32 个训练任务训只给指令的 π0.5（B0-32），看换了训练任务以后它在留出任务上能到多少（r5hcz）

写于 2026-12-07。路径记法：`$ZW` = `/high_perf_store3/users/fuhu/zero-wam`，`$PC` = `$ZW/pi0_check`，`$PA` = `$PC/A`，`$PB` = `$PC/B`，**`$PCC` = `$PC/C`（本任务只写这里）**，`$CF` = `$ZW/contextflow_pi05`，`$RL` = `$ZW/relayout`，`$LT` = `$ZW/layout_test`。

## 0. 要回答的问题

pi0_check（`$PC/GOAL.md`，合并报告 `$PC/report/REPORT.md`，数字在 `$PC/report/numbers.json`）训了四个只给指令的 π0。第 29999 步、`true` 指令、颜色修正后的成功率（每个任务 50 次；Object = O1 + O2，/100）：

| 模型 | 底座 | 代码 | 训练任务 | S1 | S2 | O1 | O2 | 4 个任务平均 | Object |
|---|---|---|---|---|---|---|---|---|---|
| 论文 π0 | π0 | 官方 | 论文 | 52% | 0% | 46% | 80% | 44.5% | 63 |
| A32 | π0 | 官方 | 32 | 62% | 12% | 14% | 62% | 37.5% | 38 |
| B32 | π0 | 我们 | 32 | 56% | 16% | 22% | 72% | 41.5% | 47 |
| B36 | π0 | 我们 | 36 | 14% | 2% | 4% | 6% | 6.5% | 5 |
| B0 | π0.5 | 我们 | 36 | 18% | 28% | 0% | 8% | 13.5% | 4 |

pi0_check 的结论：底座不是原因（B36 对 B0，5 对 4，p = 1），代码也不是（A32 对 B32，38 对 47，p = 0.20），训练任务的划分是（B32 对 B36，47 对 5，p = 3.1e-11）。**还缺一格：π0.5 在官方的 32 个任务上训。**

本任务训这一格，叫 **B0-32**：和 B0 完全相同，只把训练任务从 36 个换成官方的 32 个。要回答（判定规则在第 4 节，评测之前定好）：

1. **划分对 π0.5 的作用**：B0-32 比 B0 高吗？
2. **官方划分下底座的作用**：B0-32 和 B32 一样吗？
3. **和论文比**：B0-32 和论文 π0 的 Object 63/100 比。
4. **去向**：B0-32 在 O1、O2 上第一次合夹爪离哪个物体最近？把指令换成"拿黄油"或者不给指令，去向变不变？和 B0、B32 并排写。
5. 中间检查点（第 10000、20000 步）只作补充，不进结论。

## 1. 背景（已核实）

### 1.1 B0 的配方（B0-32 照抄，只换训练任务）

- 配置 `b0`（`$CF/code/contextflow/config.py`；`$PB/code` 里同名）：`ContextFlowConfig(use_demo=False, action_expert_variant="gemma_300m", freeze_siglip=False)`，π0.5 的提示词格式（状态离散成文字放进前缀）；从 `shared/models/pi05_base/params` 出发；30k 步，batch 32；cosine（warmup 1000，峰值 2.5e-5，30k 步降到 2.5e-6）；AdamW（openpi 默认）；无 EMA；seed 42；SigLIP 也训练。
- 数据 `$CF/data/libero4`（LeRobot 示范预先转换成的 224×224），分位数归一化，统计量 `$CF/data/norm_stats.json`（36 个任务的绝对动作，**不重算**；B36、B32 用的也是它），`loss_dims=7`，图像增强用 openpi 的默认做法。
- B0 在 8 张卡上训：`python -m contextflow.train --config b0 --exp_name run --fsdp_devices 8 --resume`，环境 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`（`$CF/code/contextflow/pipeline.py` 第 392–394、495 行）。中位 1.00 s/步，第 0 步 loss 0.3163，共 8.9 小时（`$CF/PROGRESS.md` 第 44 行，`$CF/logs/train_b0.log`）。检查点 `$CF/outputs/checkpoints/b0/run/{10000,20000,29999}`，每个约 31 GB。
- 所以 **B0-32 对 B0 只差训练任务**；**B0-32 对 B32 只差底座**，以及底座带来的状态、时间编码和提示词格式的差别（`$PC/GOAL.md` 第 1.4、4.2 节）。

### 1.2 官方的 32 个任务

- 官方 `LIBERO_UNSEEN_TASKS`（`$ZW/cf_official/code_official/src/openpi/training/config_libero.py` 第 6 行起）每个套件去掉 2 个。和 B0 的 36 个比，多去掉的是这 4 个（LeRobot `task_index` 1、5、10、17）：
  - LIBERO-10：`put the white mug on the plate and put the chocolate pudding to the right of the plate`；`put both the alphabet soup and the tomato sauce in the basket`
  - LIBERO-Goal：`put the bowl on the plate`；`put the bowl on the stove`
- 划分已经写在 `$PB/data/splits.json` 的 `official32_train_task_indices`（32 项）。B 核对过：这 32 个任务的指令和官方去掉 8 个后剩下的逐字相同，共 1350 条示范、223,060 帧（B0 的 36 个是 1,516 条、251,068 帧）。
- 训练门槛任务 TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4，在 32 个任务里都是训练任务。

### 1.3 可以直接用的代码（B 的）

- `$PB/code`：`contextflow_pi05/code` 的克隆，`pi0_check` 分支，tag `pc_b_m1` 指向提交 c000691。里面已有：
  - `--instruction true|butter|empty`（提交 6934a19），结果文件记下实际发给模型的指令；
  - 输出根目录 `PB_ROOT`（提交 1e7f339），`TrainConfig.splits_path` 和 `split="official32"`（c000691，`pc_b32` 就这样读划分）；
  - 测试 `contextflow/tests/test_pi0_check.py`，其中 `test_b0_unchanged`（b0 的模型、输入和 loss 和 ce84a63 逐位相同）、`test_policy_inputs_equal_training_inputs`；
  - 渲染自检 `contextflow/render_check.py`。
- B 核对过：B0 的训练提交 06bbdbc 到 ce84a63，b0 的训练和推理路径没有变（`$PB/PROGRESS.md` 第 4.1 节）。
- `$PB/scripts/`：`eval_cell.sh`、`run_cells.sh`、`cells.py`、`check_cells.py`、`recheck.py`、`train.sh`、`train_monitor.py`、`progress_loss.py`、`step0_check.py`、`make_report_b.py`。`$PB/env.sh` 是环境脚本。

### 1.4 评测协议（和 pi0_check 相同）

- `python -m layout_eval --perturb none --policy contextflow --config <配置> --checkpoint <ckpt> --suite <suite> --task_ids <id> --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --instruction <条件> --out_dir <dir>`（照 `$PB/scripts/eval_cell.sh`）。
- `layout_eval` 来自 `$LT` 的 tag `layout_m1`，自带纹理颜色修正。`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID` 和 `CUDA_VISIBLE_DEVICES` 相同；每张卡最多 3 个评测进程。
- 指令条件：`true` 是任务自己的指令；`butter` 是 `pick up the butter and place it in the basket`（libero_object 6，所有划分里都是训练任务）；`empty` 是空指令。"成功"一律按原任务判定（O1：牛奶进篮子；O2：番茄酱罐进篮子）。

### 1.5 用来比较的已有结果（只读）

- B0 第 29999 步 `true`：`$RL/outputs/eval/b0h/none/<suite>/task_XX.json` 和 `.layout.json`。B0 第 10000、20000 步 `true` 和第 29999 步 `butter`、`empty`：`$PB/outputs/eval/b0/<步数>/<指令>/<suite>/`。B0 的训练门槛：`$CF/outputs/report/REPORT.md` 第 6 节（191/200，没开颜色修正）。
- B32、B36：`$PB/outputs/eval/{b32,b36}/<步数>/<指令>/<suite>/`。A32：`$PA/outputs/eval/a32/...`。合并后的数：`$PC/report/numbers.json`。
- 论文 π0：`$CF/GOAL.md` 第 49 行（S1 52、S2 0、O1 46、O2 80，Object 63%）。

## 2. 规则

- **只写 `$PCC`**。`$PA`、`$PB`（包括 `$PB/code`）、`$PC/report`、`$PC/GOAL.md`、`$CF`（代码、数据、检查点）、`$RL`、`$LT`、`$ZW/cf_official`、`$ZW/embodied_icl`、`$ZW/icl`、`$ZW/reports`、`$ZW/paper_icml2027`、`/high_perf_store3/users/fuhu/shared`、`/high_perf_store3/users/fuhu/.cache` 都只读。
  - 不往这些地方写任何文件，包括 `__pycache__`、锁文件、数据集缓存和 git 元数据。只读的仓库用 `git --no-optional-locks` 查。
  - 要用别人的代码，就 `git clone` 到 `$PCC`；要用别人的脚本，就复制到 `$PCC/scripts` 再改。
- **不装包**到 `$ZW/conda_envs`。缺包时在 `$PCC/envs/` 下建 `--system-site-packages` 的 overlay venv，版本写进 PROGRESS.md。
- **缓存和临时文件**放在 `$PCC/.cache/` 下：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、JAX 编译缓存（按主机分目录）。根目录的 `/tmp` 很小。
- **不按测试结果调参**：配方、检查点（第 10000、20000、29999 步）、评测格子、判定规则都在本文件里定好。留出任务只用来评测。看到结果以后只修 bug，修过的写进报告。
- 工程约定：git 命令用绝对路径；后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；运行时设 `PYTHONDONTWRITEBYTECODE=1`；凭据不写进文件和日志。
- 执行记录写 `$PCC/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 做法

### 3.1 目录和代码（M1）

- `$PCC` 用 `git init` 建成仓库，跟踪 `scripts/`、`tests/`、`lib/`、`data/splits.json`、`env.sh`。`.gitignore` 排除 `code/`、`layout_lib/`、`outputs/`、`logs/`、`.cache/`、`envs/`、`PROGRESS.md`。
- 模型代码：`git clone $PB/code $PCC/code`；`git -C $PCC/code remote set-url --push origin DISABLED_no_push`；`git -C $PCC/code checkout -b pi0_check_c pc_b_m1`。所有改动只在这个分支上。
- `git clone $LT $PCC/layout_lib`，切到 `layout_m1`，只读使用。
- 环境 `$PCC/env.sh` 照 `$PB/env.sh` 抄，改动：`PB_ROOT`、`ICL_ROOT` 和 `PYTHONPATH` 里的代码、`layout_lib`、`pb_site` 都指向 `$PCC`（`lib/pb_site` 从 `$PB/lib/pb_site` 复制）；缓存在 `$PCC/.cache/`；`CF_ROOT` 仍指 `$CF`，只用来读数据、统计量和 B0 检查点。改完用 `grep` 确认，代码里所有写文件的默认路径（检查点、日志、评测结果、报告）都在 `$PCC` 下，没有一处会写进 `$CF` 或 `$PB`。
- `$PCC/data/splits.json` 复制 `$PB/data/splits.json`，和原文件逐字节相同（sha256 写进 PROGRESS.md）。
- 脚本从 `$PB/scripts/` 复制需要的那些到 `$PCC/scripts/`，把路径改成 `$PCC`，在 PROGRESS.md 记下复制时 `$PB` 仓库的提交号。

### 3.2 配置

在 `$PCC/code/contextflow/config.py` 加一项，其余不动：

```python
"pc_b0_32": TrainConfig("pc_b0_32", _B0_MODEL, PI05_BASE, num_train_steps=30_000, lr_schedule=_B0_SCHEDULE,
                        split="official32", splits_path=f"{PB_ROOT}/data/splits.json"),
```

- `PB_ROOT` 在本任务的环境里是 `$PCC`，所以划分读 `$PCC/data/splits.json`。
- 检查点写 `$PCC/outputs/checkpoints/pc_b0_32/run/`，保留第 10000、20000、29999 步（B0 的 `save_interval=2000`、`keep_period=10000` 就是这样）。
- 评测脚本加模型名 `b0_32` → `--config pc_b0_32 --checkpoint $PCC/outputs/checkpoints/pc_b0_32/run/<步数>`；保留 `b0h_recheck` → `--config b0 --checkpoint $CF/outputs/checkpoints/b0/run/29999`。

### 3.3 测试（M1，CPU）

写在 `$PCC/code/contextflow/tests/test_pi0_check_c.py`：

- **配置只差训练任务**：`pc_b0_32` 和 `b0` 的 `TrainConfig`、`ContextFlowConfig` 逐字段比较，不同的字段只能是 `name`、`split`、`splits_path`。把比较结果写进 PROGRESS.md。
- **数据正好是 32 个任务**：`pc_b0_32` 的训练数据集里的任务集合等于 `official32_train_task_indices`，指令和 `pc_b32` 的训练数据集逐字相同，共 1350 条示范、223,060 帧；归一化统计量文件和 `b0` 是同一个。
- **B0 不变**：在克隆里跑 `pytest contextflow/tests/test_pi0_check.py -k b0_unchanged`，通过。
- **同一批数据第 0 步一样**：`b0` 和 `pc_b0_32` 的模型都从同一份参数出发（CPU 上可以用 `dummy` 变体和固定的随机参数），同一批输入、噪声和时间下 loss 逐位相同。
- **推理**：照 `test_policy_inputs_equal_training_inputs` 写一条 `pc_b0_32` 的：`--policy contextflow --config pc_b0_32` 能加载检查点，推理时构造的输入和训练时相同。

### 3.4 训练（M2）

- 8 张卡一起训，启动方式和 B0 相同（第 1.1 节）：`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python -m contextflow.train --config pc_b0_32 --exp_name run --fsdp_devices 8 --resume`。
- 先跑 200 步测速，记下 s/步、启动时间和第 0 步 loss，测速的检查点用完删掉。按 B0 的 1.00 s/步估计，30k 步约 9 小时。
- 同时启动 `train_monitor.py --loop 300 --stop_on_nan`：每 5 分钟解析训练日志，loss 或梯度范数出现 NaN/inf 就停掉训练。每 1000 步的平均 loss 写进 PROGRESS.md，并和 B0 的训练曲线（`$CF/logs/train_b0.log`）并排列出。

### 3.5 评测格子（M1 的协议复核，M3 的其余）

协议照第 1.4 节：每格 50 次，初始状态 0–49，seed 7，每 5 步重新规划，颜色修正，逐次记录。

| 模型 | 检查点 | `true`：S1 S2 O1 O2 | `true`：TS1 TS2 TO1 TO2 | `butter`、`empty`：O1 O2 | 次数 |
|---|---|---|---|---|---|
| B0-32 | 29999 | 200 | 200 | 200 | 600 |
| B0-32 | 10000、20000 | 各 200 | — | — | 400 |
| B0（协议复核，M1） | 29999 | S2、O2 | — | — | 100 |

- 合计 1100 次。结果放在 `$PCC/outputs/eval/b0_32/<步数>/<指令>/<suite>/task_XX.json`（加 `.layout.json`），复核放在 `$PCC/outputs/eval/b0h_recheck/29999/true/<suite>/`。
- **协议复核**：用本任务的克隆和 B0 第 29999 步重跑 b0h 的 S2、O2，和 `$RL/outputs/eval/b0h/none/` 的同一格逐次比较成败、步数和 `first_close`。B 在 p5wsv 上做过同样的复核，50/50 + 50/50 逐次相同；这里也应该逐次相同。
- 驱动脚本：一个队列，按卡分配；已有结果的格子跳过；失败的格子最多重跑 2 次。
- 核对（`check_cells.py`）：每个结果文件都是 50 次、初始状态 0–49、seed 7、replan 5；模型、配置、步数、检查点路径、指令和实际发给模型的指令、颜色修正、代码版本都对。

## 4. 判定规则（评测前定好，和 `$PC/GOAL.md` 第 6 节相同）

主指标：第 29999 步 Object（O1 + O2，100 次）的成功次数。Spatial（S1 + S2）、4 个任务合计和中间检查点只作补充，不进结论。

- **两个模型比**：按（任务，初始状态）配对，100 对，双侧精确 McNemar。
  - "高于"或"低于"：差 ≥ 20 次，并且 p < 0.01；
  - "没有明显差别"：差 < 10 次，并且 p ≥ 0.05；
  - 其他：不确定。
- **和论文比**：论文没有逐次结果，不能配对。论文的 Object 63/100 落在 B0-32 的 Wilson 95% 区间里，就算"和论文一致"；否则按区间在论文值的哪一侧，写"低于论文"或"高于论文"。逐个任务也这样写出来。
- **训练门槛**：B0-32 的 TS1 + TS2 + TO1 + TO2 ≥ 140/200（70%）。达不到就不进结论，停下来问我。

| 问题 | 比较 |
|---|---|
| 1 划分（π0.5） | B0-32 对 B0（b0h） |
| 2 底座（官方划分） | B0-32 对 B32 |
| 3 论文 | B0-32 对论文 π0 |

问题 1、2 合起来按下表读；都不符合就照实写"不确定"，不硬套：

| 问题 1 | 问题 2 | 结论 |
|---|---|---|
| 高于 | 没有明显差别 | π0.5 也一样：B0 和论文的差距来自训练任务的划分；官方划分下 π0.5 和 π0 差不多 |
| 高于 | 低于 | 划分有影响；官方划分下 π0.5 不如 π0 |
| 高于 | 高于 | 划分有影响；官方划分下 π0.5 比 π0 好 |
| 没有明显差别 | 低于 | 换成官方划分对 π0.5 不起作用，和 π0 不同 |

问题 4（去向）：每个 O 任务、每种指令，统计第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类）、抓起了什么（`lifted`）、什么进了篮子（`goal_predicates`）。
- "按物体名找目标"：`true` 时离目标最近的 ≥ 50%，并且 `butter` 时离黄油最近的 ≥ 50%；
- "不看物体名"：三种指令下最常去的是同一个物体，而且它的比例两两相差都不到 20 个百分点；
- 其他：照实写。

## 5. 报告

- 脚本生成 `$PCC/outputs/report/REPORT_C.md`，数字写进 `$PCC/outputs/report/numbers_c.json`，图放 `$PCC/outputs/report/figures/`（png，`REPORT_C.md` 里用相对路径引用）。另生成一份图片内嵌成 base64 的 `REPORT_C_inline.md`：我只能看 md 文件。每个数字都由脚本从结果文件算出。
- 内容：
  - 设置：版本，`pc_b0_32` 和 `b0` 的字段差别，划分文件的 sha256，第 3.3 节的测试结果，协议复核，训练曲线（和 B0 并排）和速度；
  - 总表：论文 π0、A32、B32、B36、B0、B0-32 的 S1、S2、O1、O2、Spatial、Object、4 个任务合计和训练门槛，带 Wilson 95% 区间；
  - 第 4 节的每个比较：差、不一致的对数、p 值、结论；问题 1、2 合起来的读法；
  - 图：成功率随检查点的变化（B0、B36、B32、B0-32 的 Object 和 Spatial）；O1、O2 在三种指令下第一次合夹爪离谁最近的堆叠条形图（B0、B32、B0-32）；
  - 逐条回答第 0 节的 5 个问题；
  - 局限：每个模型只训了一次（同配置的两次训练在留出任务上差过 17 对 31/200，`$ZW/embodied_icl/outputs/cf_check/REPORT.md` 结论第 6 条）；统计量用的是 36 个任务的；评测用 MuJoCo 3.8.1 加颜色修正；B0 的训练门槛没开颜色修正。
- 做完写 `$PCC/outputs/DONE_C.json`：每个格子的路径、模型、检查点路径和步数、代码版本、完成时间、核对结果。
- 不改 `$PC/report/` 下的合并报告。

## 6. 里程碑和验收

- **M0 环境检查**（约 1 小时）：
  - 记下 `hostname`（应为 t-20261202200040-r5hcz-worker-0）；8 张卡空闲（每张显存占用低于 4 GB，没有计算进程）；
  - 渲染自检：用克隆里的 `contextflow/render_check.py`，8 张卡都应是 `top_sum` 17989059、`wrist_sum` 18617173（r5hcz 以前的值，`$ZW/cappro/PROGRESS.md` M0）；
  - `$PB/code` 的 `pc_b_m1` 是 c000691；`shared/models/pi05_base/params` 存在，记下文件数和总大小；`$CF/data/libero4`、`$CF/data/norm_stats.json` 存在；
  - `du -sh $PC`，记下来（2026-12-07 是 418 GB）。
- **M1 代码和复核**（3–5 小时）：第 3.1–3.3 节做完，测试全部通过；协议复核做完；测速做完；`$PCC/code` 打 tag `pc_c_m1`。
- **M2 训练**（约 9 小时）：B0-32 跑完 30k 步，留下第 10000、20000、29999 步，没有 NaN。
- **M3 评测**（约 1 小时）：第 3.5 节的格子全部齐全，通过核对。
- **M4 报告**：REPORT_C.md、REPORT_C_inline.md、numbers_c.json、DONE_C.json。

## 7. 什么时候停下来问我

- GPU 被别的任务占着，或者所有卡的渲染都和预期值不同。
- 要完成任务就必须往第 2 节列出的只读目录里写文件，或者改 `$PB`、`$CF` 的仓库。
- 第 3.3 节的测试过不了：配置差了别的字段，数据不是正好那 32 个任务、1350 条示范、223,060 帧，或者 `test_b0_unchanged` 失败。
- 协议复核成功次数差超过 8 次，查不出原因（差得更少但不是逐次相同，查原因并写进 PROGRESS.md，不用停）。
- 训练 loss 变成 NaN 或者发散；测速后预计训练要超过 16 小时。
- B0-32 的训练门槛低于 140/200。
- `$PC` 下的文件总量超过 900 GB。

其他决定自己做，写进 PROGRESS.md。

## 8. 不在本任务范围内

- 第二个 seed；用官方代码训 π0.5；按 32 个任务重算归一化统计量。
- 把多去掉的 4 个任务拆开（只去掉 2 个 Goal 任务或只去掉 2 个 LIBERO-10 任务）的消融。
- 挪动、交换物体，替换示范；libero_goal 和 libero_10 的留出任务。
- 改 B0、A、B 已有的结果和报告；改任何论文稿。

## 附：goal 文本（在 r5hcz 上新开一个 kiro-cli 会话，贴下面这段）

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/pi0_check/GOAL_C.md 在本机（r5hcz）训一个只给指令的 π0.5：B0-32，和 B0 完全相同（我们的 contextflow_pi05 代码，pi05_base 出发，30k 步，batch 32，B0 的学习率、数据、36 个任务的分位数归一化统计量和 loss），只把训练任务换成官方的 32 个（pi0_check/B/data/splits.json 的 official32_train_task_indices），然后评测并回答第 0 节的问题。M0 环境检查（8 卡空闲、渲染自检、版本和磁盘）；M1 把 pi0_check/B/code 克隆到 pi0_check/C/code，从 tag pc_b_m1 开 pi0_check_c 分支，加配置 pc_b0_32，写 pi0_check/C/env.sh、复制划分和脚本，第 3.3 节的 CPU 测试全部通过（配置只差训练任务、数据正好 32 个任务 1350 条示范、b0 不变、推理输入和训练相同），用 B0 第 29999 步重跑 b0h 的 S2、O2 做协议复核，测速，打 tag pc_c_m1；M2 用 8 张卡训练 30k 步，保存第 10000、20000、29999 步；M3 跑第 3.5 节的格子（留出任务 3 个检查点、训练门槛 4 个任务、O1/O2 换指令）；M4 按第 4 节事先定好的规则写 pi0_check/C/outputs/report/REPORT_C.md、REPORT_C_inline.md、numbers_c.json 和 DONE_C.json。完成标准：第 6 节的里程碑全部通过验收，每个数字都能追溯到 pi0_check/C/outputs/ 或第 1.5 节列出的已有结果文件。执行记录写 pi0_check/C/PROGRESS.md。只写 pi0_check/C；pi0_check/A、pi0_check/B、pi0_check/report、contextflow_pi05（代码、数据、检查点）、relayout、layout_test、cf_official、embodied_icl、icl、reports、paper_icml2027、shared，以及 ~/.cache 都只读；不往 conda_envs 装包；不按测试结果调参。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
