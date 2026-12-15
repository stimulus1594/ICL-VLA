# 任务书：上下文必要性估计 E0.1/E0.2——已有模型对示范的依赖有多大，能不能预测新任务上的收益

给 t-20261129233922-d9r42 上的 goal 会话使用，写于 2026-12-02。只做离线计算，不训练、不跑仿真评测。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$NE=$ZW/necessity`（本任务的目录）。

## 0. 目标

论文第 2 节的命题 1 说：训练数据里上下文不是必需的时候，flow matching 的最优解不依赖上下文。为此定义了两个估计量（`$ZW/embodied_icl/ICML2027_PLAN.md` 第 5.2 节、第 7.2 节的 E0.1 和 E0.2；论文 `$ZW/paper_icml2027/sections/problem.tex`）：
- **N̂_swap**：同一个模型，用正确示范和用换掉的示范时 flow matching 损失之差，衡量模型学到的依赖；
- **N̂_pair**：同样数据、有示范和没示范的两个模型的损失之差，衡量数据本身的必要性。

本任务对已有的全部示范条件模型算 N̂_swap，回答：
1. 各模型在训练任务和留出任务上，正确示范、换掉的示范、去掉示范三种情况的损失各是多少？N̂_swap 和"去掉示范"的差有多大？
2. 依赖在训练中怎么变：第 10k 步和第 20k 步比较。
3. N̂_swap 能不能预测新任务上的收益，也就是留出任务上"正确示范减错配示范"的成功次数差（c1 − c3）？
4. 不看示范的 B0 在同样样本上的损失是多少？它和示范模型的差，可以作为 N̂_pair 的参考，但两者结构不同，要注明。

**完成标准**：
- 第 6 节的里程碑全部通过验收。
- `$NE/outputs/report/REPORT.md` 逐条回答上面 4 个问题。
- 每个数字都能追溯到 `$NE/outputs/` 下的文件。

## 1. 模型、代码和已有的闭环结果（全部只读）

| 论文名 | 配置 | 代码（`contextflow_pi05/code` 的 tag） | checkpoint | 留出任务 c1 / c3（/200） | c1、c3 的来源 |
| --- | --- | --- | --- | --- | --- |
| CF-R | `cf_a` | `demo_swap_m1` | `contextflow_pi05/outputs/checkpoints/cf_a/run/{10000,19999}` | 34 / 0 | `contextflow_pi05/outputs/eval/cf_a/{c1,c3}` |
| CF-P | `cf_b` | `demo_swap_m1` | `…/cf_b/run/…` | 31 / 27 | `…/eval/cf_b/{c1,c3}` |
| CF\* | `cf_a2` | `demo_swap_m1` | `…/cf_a2/run/…` | 138 / 0 | `demo_swap/outputs/eval/cf_a2/{all_task,all_mm}` |
| CF\*+DS | `cf_a2_demo_siglip` | `demo_swap_m1` | `…/cf_a2_demo_siglip/run/…` | 145 / 0 | `contextflow_pi05/outputs/eval/cf_a2_demo_siglip_19999/{task,mismatch}` |
| CF\*（动作专家全训） | `cf_a2_full` | `demo_swap_m1` | `…/cf_a2_full/run/…` | 91 / 没测 | `…/eval/cf_a2_full_19999/task` |
| V-R，人手视频 | `vid_a` s42、s43 | `video_icl_m2` | `video_icl/outputs/checkpoints/vid_a/<种子>/{10000,19999}` | s42：2 / 9；s43：5 / 9 | `video_icl/outputs/eval/vid_a/<种子>/held/` |
| V-R+DS | `vid_a_ds` s42 | `video_icl_D_m2` | `…/vid_a_ds/s42/…` | 16 / 5 | 同上 |
| V-R，机器人视频 | `vid_a_robot` s42 | `video_icl_m2` | `…/vid_a_robot/s42/…` | 83 / 2 | 同上 |
| V-P，人手视频 | `vid_b` s42、s43 | `video_icl_m2` | `…/vid_b/<种子>/…` | s42：22 / 26；s43：42 / 39 | 同上 |
| V-P+DS | `vid_b_ds` s42 | `video_icl_D_m2` | `…/vid_b_ds/s42/…` | 9 / 36 | 同上 |
| V-P，机器人视频 | `vid_b_robot` s42 | `video_icl_m2` | `…/vid_b_robot/s42/…` | 5 / 4 | 同上 |
| B0（不看示范） | `b0` | `demo_swap_m1` | `…/b0/run/{10000,20000,29999}` | — | — |

- CF 模型的 c1、c3 都给了指令。像素示范模型（V-R、V-P）的 c1、c3 都不给指令，对应 `held/` 下的 `h4`（本任务视频）和 `h5`（配对任务视频）；机器人视频是 `r4`、`r5`。
- 各结果目录里的 `table.md` 和 `$ZW/paper_icml2027/sections/appendix.tex` 的 tab:video 可以用来核对上表。
- 上表的数字全部要从结果文件重新数一遍，不要照抄。CF\* 的 c1/c3 来自 demo_swap，那里 S1、S2 是原始渲染，在报告里注明。
- **已有的相关离线探针**（报告里并排引用，不重算）：
  - demo_swap 的动作探针：`$ZW/demo_swap/outputs/probe/{cf_a2,cf_a2_demo_siglip}.json`；
  - video_icl 的探针：`video_icl/outputs/eval/<模型>/<种子>/probe.json`；
  - icl 项目里 RICL-π0.5 v2 的"依赖随训练衰减"：`$ZW/outputs/icl_exploration_20261126/numbers.json` 的 `gap_training/*`。

## 2. 规则

- 不训练、不微调任何模型，不跑仿真评测。
- **只读**：`$ZW/contextflow_pi05`、`$ZW/video_icl`、`$ZW/demo_swap`、`$ZW/layout_test`、`$ZW/relayout`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/cf_official`、`$ZW/libero_latent`、`$ZW/critic`、`$ZW/outputs`、`$ZW/paper_icml2027`、`/high_perf_store3/users/fuhu/shared`、`/high_perf_store3/users/fuhu/.cache/huggingface`。需要代码时 `git clone` 到 `$NE` 下，不用 `git worktree`。
- 不改模型代码。计算损失的代码写在 `$NE/lib/`，调用模型原有的 `compute_loss` 和数据处理函数。`$NE` 本身 `git init` 成仓库。
- git 命令一律用绝对路径。后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。运行时设 `PYTHONDONTWRITEBYTECODE=1`。缓存和临时文件放 `$NE/.cache/`。
- 执行记录只写 `$NE/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：t-20261129233922-d9r42，8×H20。M0 记下 `hostname`，检查 8 张卡空闲（每张显存占用低于 4 GB，没有别的计算进程）。
- **代码**：从 `$ZW/contextflow_pi05/code` 克隆三份，分别 detached 到 `demo_swap_m1`、`video_icl_m2`、`video_icl_D_m2`：
  ```bash
  for t in demo_swap_m1 video_icl_m2 video_icl_D_m2; do
    git clone /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code /high_perf_store3/users/fuhu/zero-wam/necessity/code_$t
    git -C /high_perf_store3/users/fuhu/zero-wam/necessity/code_$t checkout --detach $t
  done
  ```
  每个模型用它训练时的那份代码，配置名以第 1 节的表为准。如果某个配置在对应的 tag 里找不到，先查 `video_icl/PROGRESS*.md` 里记的版本，再决定。
- **环境**：`$ZW/conda_envs/openpi`。环境脚本照 `$ZW/contextflow_pi05/env.sh` 和 `$ZW/video_icl/env.sh` 抄，PYTHONPATH 第一项换成对应的 `$NE/code_<tag>`，末尾加 `$NE/lib`。
- **数据**：
  - CF 模型的训练数据：`$ZW/contextflow_pi05/data/libero4`，划分 `$ZW/contextflow_pi05/data/splits.json`，归一化统计量和训练时相同；
  - 像素示范模型的人手视频：`$ZW/embodied_icl/data/LIBERO-Ego`，取帧方法和训练时相同。
- **目录**：`$NE/GOAL.md`（本文件）、`$NE/PROGRESS.md`、`$NE/lib/`、`$NE/scripts/`、`$NE/tests/`、`$NE/logs/`、`$NE/outputs/{loss,report}/`。

## 4. 计算方法（M1、M2）

- **样本**：
  - **训练分布**：36 个训练任务，每个任务取 10 条 episode、每条均匀取 8 帧，共 2,880 个查询帧。目标是这一帧之后的动作块，和训练时一样。
  - **留出任务**：S1、S2、O1、O2，每个任务 80 个查询帧。先放 `$ZW/demo_swap/outputs/probe/cf_a2.json` 里列的 24 帧，再从另外 7 条 episode 各均匀取 8 帧；都不用测试示范本身那条 episode。
  - 查询帧列表写进 `$NE/outputs/loss/queries.json`，所有模型共用。
- **示范的三种情况**（每个查询帧都算）：
  - **正确**：同一任务的另一条示范。训练分布上按固定的随机数选，所有模型相同；留出任务用 A8 测试示范：S1 1278、S2 1280、O1 814、O2 821。像素示范模型用对应的视频：人手模型是 LIBERO-Ego 里这个任务的第一个视频，机器人模型是同一 episode 的俯视视频，和闭环评测时一样。
  - **换掉**：
    - 训练分布上算两种：随机的另一个训练任务的示范；如果这个任务和别的任务共用场景（LIBERO-Goal 的 10 个任务，LIBERO-10 里共用场景的两个），再算一种同场景另一任务的示范，这一种最接近"反事实对"，单独报告。
    - 留出任务用配对任务的示范：S1↔S2，O1↔O2。
  - **去掉**：把示范的 token 全部屏蔽。CF 模型用 `demo_mask`；像素示范模型用它们评测"无视频"条件时的同一种做法。
- **指令**：
  - CF 模型和 B0 都给真实指令。
  - 像素示范模型训练时一半样本去掉了指令，所以"给指令"和"不给指令"各算一遍。和闭环 c1 − c3 比较时，用"不给指令"那一遍。
- **噪声**：每个查询帧固定 8 组（ε, τ），按 τ 的训练分布抽，种子固定。所有模型、所有情况共用同一组，这样差值的方差最小。
- **损失**：调用模型自己的 `compute_loss`，前 7 维的速度 MSE，在 8 组噪声上取平均。
  - 每个（模型，checkpoint，样本，示范情况，指令）存一个数，放 `$NE/outputs/loss/<模型>_<种子>_<步数>.npz`。
  - 正式计算前先核对：用训练时的数据管线随机取一个 batch，算出的损失要和训练日志里同一步附近的 loss 同一量级。
- **汇总**：
  - N̂_swap = 平均[L(换掉) − L(正确)]，N̂_none = 平均[L(去掉) − L(正确)]，按样本 bootstrap 给 95% 区间；训练分布和留出任务分开报，再按任务细分。
  - B0 在同样样本上的 L，以及 L_B0 − L_模型(正确)，作为 N̂_pair 的参考。

## 5. 分析和报告（M3）

写 `$NE/outputs/report/REPORT.md`：
- 每个模型 × checkpoint 的 L(正确)、L(换掉)、L(去掉)、N̂_swap、N̂_none，训练分布和留出任务分开；
- 第 10k 步和第 20k 步的变化，和 icl 项目 v2 的衰减曲线并排；
- **散点**：横轴是 N̂_swap（训练分布和留出任务各一张），纵轴是留出任务的 c1 − c3。给 Spearman ρ 和 bootstrap 区间。图存成 PNG，数存成 JSON。
- 同场景换掉和随机换掉的比较：模型对"做哪个任务"的依赖，和对"示范里的具体内容"的依赖，是不是不一样？
- B0 的参考；
- 结论：逐条回答第 0 节的 4 个问题。

## 6. 里程碑和验收

- **M0 环境**：hostname、GPU 空闲、三份代码克隆和环境脚本、每个模型的 checkpoint 都能加载。
- **M1 代码**：
  - 查询帧列表写好；
  - 损失和训练日志的量级核对通过；
  - 单元测试：同一模型、同一示范算两遍，结果逐位相同；屏蔽示范以后，换掉示范内容，损失不变。
- **M2 计算**：全部模型 × checkpoint × 情况的损失文件齐全。
- **M3 报告**：REPORT.md 按第 5 节写完，第 1 节表里的 c1、c3 全部从结果文件重新数过。

预计用时：M0 约 30 分钟，M1 2–3 小时，M2 1–2 小时，M3 约 1 小时。

## 7. 什么时候停下来问我

- 某个模型的配置或 checkpoint 找不到，或者加载不了。
- 损失和训练日志对不上，差一个数量级以上，而且查不出原因。
- 屏蔽示范以后损失仍随示范内容变化。
- 要完成任务就必须改模型代码或只读目录里的文件。
- GPU 被别的任务占着。

其他决定自己做，写进 PROGRESS.md。

## 8. 不在本任务范围内

- 训练配对的"有示范 / 没示范"模型来算真正的 N̂_pair（以后在 A 的消融里做）。
- 闭环评测、官方 ContextFlow 权重、RICL 系列模型重算。
- 修改论文。

## 附：goal 文本

在 d9r42 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/necessity/GOAL.md 在本机做上下文必要性估计：M0 环境检查（8 张卡空闲，从 contextflow_pi05/code 只读克隆 demo_swap_m1、video_icl_m2、video_icl_D_m2 三份代码，所有 checkpoint 能加载）；M1 写 necessity/lib/ 的损失计算（调用模型自己的 compute_loss，固定噪声，正确/换掉/去掉三种示范，像素示范模型另算给不给指令），定好共用的查询帧，和训练日志核对量级；M2 对第 1 节表里的全部模型、10k 和 20k 两个 checkpoint 算完；M3 写 necessity/outputs/report/REPORT.md，包括 N̂_swap 和留出任务 c1−c3 的散点和 Spearman 相关。完成标准：第 6 节的里程碑全部通过验收，REPORT.md 逐条回答第 0 节的 4 个问题，每个数字都能追溯到 necessity/outputs/ 下的文件，c1、c3 从结果文件重新数过。执行记录只写 necessity/PROGRESS.md。不训练模型，不跑仿真评测，不改模型代码，不往 contextflow_pi05、video_icl、demo_swap、layout_test、relayout、icl、embodied_icl、cf_official、libero_latent、critic、outputs、paper_icml2027、shared 和 huggingface 缓存里写任何文件。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
