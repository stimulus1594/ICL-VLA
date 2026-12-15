# 任务书：示范子目标对比 critic 第一版（只用机器人数据）

给 t-20261129233914-d5f44 上的 goal 会话使用，写于 2026-12-02。训练的只是小网络（φ、ψ 和几个头），不训练、不微调任何 VLA。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$CR=$ZW/critic`（本任务的目录），`$JD=/high_perf_store3/evad-autolabeling/junjie_data`。

## 0. 目标

论文的 A 和 B 共用一个 critic（`$ZW/embodied_icl/ICML2027_PLAN.md` 第 5.5、6.2 节，实验 E1 在第 7.3 节）：
- 形式是 f(o_t, a_{t:t+H}, g) = φ(o_t, a)ᵀψ(g)，用示范的子目标帧当目标 g；
- 用来切分示范的子目标、跟踪一次尝试的进度、发现卡住、给动作候选打分。

本任务做第一版：只用机器人数据，不含人手，不做执行者遮挡。要回答的问题：
1. 在训练任务留出的示范上，critic 能不能准确切出子目标边界？用最终进度预测成败准不准？能不能分出好的和坏的动作续写？
2. 在没见过的任务（S1、S2、O1、O2）上，用这个任务示范里的子目标帧当目标，上面三项还剩多少？
3. 和简单基线比怎样：时间进度 t/T、同样特征上的监督进度回归、和子目标帧的 SigLIP 余弦相似度、DGAC 式价值回归？
4. 哪些损失项有用：去掉动作对比项、子目标正样本、成功概率头，各掉多少？

**验收标准**（计划的 G1）：
- 训练任务的留出示范：子目标边界 F1 ≥ 0.8，AUC ≥ 0.85，分叉排序 ≥ 0.8；
- 没见过的任务：F1 ≥ 0.7，AUC ≥ 0.8。

达不到也照实报告，并分析原因。

**完成标准**：
- 第 6 节的里程碑全部通过验收。
- `$CR/outputs/report/REPORT.md` 逐条回答上面 4 个问题。
- 每个数字都能追溯到 `$CR/outputs/` 下的文件。

## 1. 数据（全部只读）

| 数据 | 位置 | 内容 | 用途 |
| --- | --- | --- | --- |
| LIBERO 原始示范 | `/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5/<suite>/*.hdf5` | 130 个任务 × 50 条，20 Hz。`obs/agentview_rgb`、`obs/eye_in_hand_rgb` 是 128×128；另有 `ee_states`（6 维）、`gripper_states`（2 维）、`actions`（7 维）、`states`（仿真状态） | 成功轨迹，也是子目标的来源 |
| 子任务标签 | `$ZW/embodied_icl/outputs/subtasks/libero_raw/<suite>/<任务>.json` | 每条示范的 `subtasks`：[{name, start, end}]，帧号就是上面 HDF5 的步号；另有 `T`、`success`。汇总在 `libero_raw_summary.json`（6,500 条，每个任务 1–4 个子任务） | 子目标边界和进度的真值 |
| 失败回合 | `$JD/gxllll/libero_failure/<suite>/`（LeRobot v2.0） | 每个套件 300 条，共 1,200 条，20 fps。`image`、`wrist_image` 是 256×256；`state` 8 维，`actions` 7 维，`task_index` 对应 `meta/tasks.jsonl`。都是失败的，没有子任务标签，也没有初始状态编号 | 失败样本：成功概率头、AUC 的负类 |
| 分叉续写 | `$JD/Minhao-VWM-metrics/libero-branch-rollouts/c2_branches/<任务>_demo/demo_<k>/` | LIBERO-Spatial 10 个任务 × 50 条示范，在示范的 25%、50%、75% 处分叉，每处 6 条续写：`anchor` 是原动作，另有 `cross_demo`、`single_dim_freeze`、`noise_sigma_{0.05,0.15,0.35}`。每个 npz 有 `continuation_agentview`、`continuation_eye_in_hand`（128×128）、`actions`、`final_state`；`history_<t>.npz` 是分叉前的帧；`_result.json` 里有每条续写是否成功（`success_any`） | 动作对比项；分叉排序指标 |

**注意事项**
- **留出任务**：S1 = libero_spatial 3（碗在饼干盒上），S2 = libero_spatial 8（碗在盘子旁边），O1 = libero_object 7（牛奶），O2 = libero_object 5（番茄酱罐）。这 4 个任务的任何数据都不能进训练，包括 HDF5 示范、gxllll 失败回合、Minhao 分叉；只用来测试。Minhao 的 10 个任务里包括 S1 和 S2。
- **训练任务的留出示范**：其余 126 个任务，每个任务的 demo 45–49 不进训练，用来测"见过的任务"。Minhao 也一样：demo 45–49 的分叉不进训练。
- **Minhao 只能比"动作之间"**。它的 README 写明：只有同一历史、同一时刻、只有动作不同的比较有意义；"有条件 vs 无条件"的比较（`vs_null`）是陷阱，不要报告。
- **图像要统一。** 三种来源的分辨率、上下方向、颜色可能不同：HDF5 和 Minhao 是 128×128 的 LIBERO 原始渲染，gxllll 是 256×256，来自 openpi 环境里 π0 的回合，可能已经旋转 180°。
  - M1 先定一个统一格式（例如 128×128、和 HDF5 同方向），其余来源都转换过去。
  - 核对方法：同一任务的首帧逐个比较。另外用 Minhao 某条示范的 `history` 帧和同一条 HDF5 示范的同一步比平均像素差。
  - 统一的做法和核对结果写进 PROGRESS.md。
- **LIBERO 重放动作是不确定的。** 不要靠重放动作复现过程，只用记录下来的帧。

## 2. 规则

- 不训练、不微调任何 VLA。只训练本任务的小网络。
- **只读**：上表的数据目录、`$ZW/contextflow_pi05`、`$ZW/embodied_icl`、`$ZW/layout_test`、`$ZW/demo_swap`、`$ZW/relayout`、`$ZW/video_icl`、`$ZW/icl`、`$ZW/cf_official`、`$ZW/libero_latent`、`$ZW/paper_icml2027`、`/high_perf_store3/users/fuhu/shared`。需要代码时 `git clone` 到 `$CR` 下，不用 `git worktree`。
- `$CR` 本身 `git init` 成仓库，跟踪 `lib/`、`scripts/`、`tests/` 和环境脚本。
- git 命令一律用绝对路径。后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。运行时设 `PYTHONDONTWRITEBYTECODE=1`。缓存和临时文件放 `$CR/.cache/`。
- 执行记录只写 `$CR/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：t-20261129233914-d5f44，8×H20。M0 记下 `hostname`，检查 8 张卡空闲（每张显存占用低于 4 GB，没有别的计算进程）。
- **环境**：`$ZW/conda_envs/openpi`（Python 3.11、jax 0.5.3、flax 0.10.2、torch 2.7.1）。环境脚本 `$CR/env.sh` 照 `$ZW/contextflow_pi05/env.sh` 抄，PYTHONPATH 第一项换成 `$CR/code_cf`，末尾加 `$CR/lib`。
- **代码**：
  ```bash
  git clone /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code /high_perf_store3/users/fuhu/zero-wam/critic/code_cf
  git -C /high_perf_store3/users/fuhu/zero-wam/critic/code_cf checkout --detach demo_swap_m1
  ```
  只用它加载 π0.5 的 SigLIP（`contextflow/model.py` 里的 `PaliGemma.img`）。
- **图像编码器**：冻结的 SigLIP So400m/14，权重取自 `/high_perf_store3/users/fuhu/shared/models/pi05_base/params`，和我们的策略用同一个，输入 224。每帧存池化后的向量（fp16）；可以另存一个 4×4 的空间网格，供以后试。
- **目录**：`$CR/GOAL.md`（本文件）、`$CR/PROGRESS.md`、`$CR/lib/`、`$CR/scripts/`、`$CR/tests/`、`$CR/logs/`、`$CR/outputs/{features,models,eval,report}/`。

## 4. 方法（M1、M2）

### 4.1 特征缓存（M1）

- 三种数据的每一帧（俯视和腕部两路）过一遍 SigLIP，存成按 episode 组织的数组：`$CR/outputs/features/<来源>/<suite>/<任务>/<episode>.npz`。同时存这一帧对应的动作、状态（有的话）、子任务标签（有的话）和成败。
- 写一个清单，按来源列出 episode 数、帧数、留出与否，核对：
  - HDF5 6,500 条；
  - gxllll 1,200 条；
  - Minhao 9,000 条续写，加上 1,500 段历史。

### 4.2 critic（M2）

- **φ(o_t, a_{t:t+H})**：输入两路图像特征和动作块。动作块长 H，默认 16 步（20 Hz 下 0.8 秒），可以调。本体状态可以作为可选输入，没有状态的样本（Minhao 的续写）要能用掩码处理。
- **ψ(g)**：一帧目标图像的特征（俯视加腕部）。
- **损失**：
  1. **CRL 的 InfoNCE**：正样本是同一轨迹 Δ ~ Geom(1 − γ) 步之后的帧，γ 让平均间隔约 10 秒（20 Hz 下 γ ≈ 0.995）；负样本是 batch 里别的轨迹的帧。
  2. **子目标正样本**：t 之后的下一个子目标边界帧，也算正样本。
  3. **动作对比项**：Minhao 同一分叉点的 6 条续写放一组，按 `success_any` 学"哪条能成功"，只比较动作之间。
  4. **成功概率头**：价值目标 γ^{T−t}·r_T，成功的 HDF5 示范 r_T = +1，gxllll 失败回合和失败的续写 r_T = −1（DGAC，arXiv:2606.21406）。
- **读出**：
  - 对一条示范的每个子目标边界帧 g_k 算 f；分数超过阈值就算到达。阈值在训练任务上标定。
  - 进度 p_t = (已到达的子目标数 + 当前子目标内的相位) / M。
  - W 步内最高进度不升，就判为卡住；W 默认 2 秒，可以调。
- **规模**：小网络（几层 MLP 或小 transformer），特征提前算好，1–2 张卡几个小时。另外几张卡跑基线和消融。

### 4.3 基线和消融

- **基线**：
  - 时间进度 t/T；
  - 同样特征上的监督进度回归（直接回归子任务进度）；
  - 当前帧和每个子目标帧的 SigLIP 余弦相似度；
  - 只有成功概率头的价值回归，相当于 DGAC 的价值模型。
- **消融**：去掉动作对比项；去掉子目标正样本；去掉成功概率头。

### 4.4 评测（M3）

在"训练任务的留出示范"和"没见过的 4 个任务"上分别报告：
- **子目标边界 F1**：容差 ±10 步（20 Hz 下 ±0.5 秒），另报 ±5 步。目标帧取同一任务另一条示范（编号最小的那条）的子目标边界帧，模拟测试时只有一条示范的情况。
- **成败 AUC**：用最终进度（以及成功概率头）区分成功和失败的回合。成功的是这个任务的 HDF5 示范，失败的是同一任务的 gxllll 回合。
- **分叉排序**：同一分叉点里，成功的续写得分高于失败续写的比例，按（成功，失败）对计。没见过的任务用 Minhao 的 S1、S2；见过的任务用 demo 45–49 的分叉。
- **进度相关**：逐帧进度和子任务标签算出的进度的 Spearman 相关。
- 每个指标都给 bootstrap 95% 区间（按 episode 或分叉点重采样）。

## 5. 输出

- `$CR/outputs/models/`：critic 和基线的权重和训练配置。
- `$CR/outputs/eval/metrics.json`：所有指标。
- `$CR/outputs/report/REPORT.md`：
  - 数据统计和图像统一的核对；
  - 训练曲线；
  - 指标表（critic、基线、消融 × 见过和没见过的任务）；
  - 几条示范和失败回合的进度曲线示例图（PNG，放 `outputs/report/figures/`）；
  - 结论，逐条回答第 0 节的 4 个问题，对照验收标准。

## 6. 里程碑和验收

- **M0 环境**：hostname、GPU 空闲、环境脚本、代码克隆；三种数据都能读，清单的条数对。
- **M1 特征**：图像统一的核对写进 PROGRESS.md；特征缓存完整，清单和第 4.1 节的数一致；单元测试覆盖留出划分（留出任务和 demo 45–49 不出现在训练集里）和标签对齐（子任务边界帧号落在 episode 长度内）。
- **M2 训练**：critic、基线、消融都训完，训练日志和配置保存。
- **M3 评测**：第 4.4 节的指标全部算完，写进 `metrics.json`。
- **M4 报告**：REPORT.md 按第 5 节写完。

预计用时：M0 约 15 分钟，M1 2–4 小时，M2 3–5 小时，M3 约 1 小时，M4 约 1 小时。

## 7. 什么时候停下来问我

- 三种来源的图像统一不起来，比如颜色或视角差得多、找不到对应关系。
- gxllll 里某个留出任务的失败回合少于 10 条，AUC 没法算。
- 训练任务的留出示范上，所有变体都远低于验收标准（F1 < 0.5 或 AUC < 0.6），而且查不出原因。
- 要完成任务就必须改只读目录里的文件。
- GPU 被别的任务占着。

其他决定自己做，写进 PROGRESS.md。

## 8. 不在本任务范围内

- 人手示范（LIBERO-Ego）和跨形态对齐（E1.2）；执行者遮挡；头戴相机的重新渲染。
- VLM 零样本进度（GVL 式）。
- 把 critic 接进策略或 B 的历史摘要。
- 训练或微调任何 VLA。

## 附：goal 文本

在 d5f44 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/critic/GOAL.md 在本机做示范子目标对比 critic 第一版：M0 环境检查（8 张卡空闲；只读克隆 contextflow_pi05/code 到 critic/code_cf 并切到 demo_swap_m1；LIBERO 原始示范、子任务标签、gxllll 失败回合、Minhao 分叉续写都能读）；M1 统一三种来源的图像并核对，用 pi05_base 的 SigLIP 算特征缓存；M2 训练 critic（InfoNCE、子目标正样本、动作对比、成功概率头）、4 个基线和 3 个消融；M3 在训练任务的留出示范和没见过的 S1 S2 O1 O2 上算子目标边界 F1、成败 AUC、分叉排序、进度相关；M4 写 critic/outputs/report/REPORT.md。留出任务的任何数据都不能进训练。完成标准：第 6 节的里程碑全部通过验收，REPORT.md 逐条回答第 0 节的 4 个问题并对照验收标准，每个数字都能追溯到 critic/outputs/ 下的文件。执行记录只写 critic/PROGRESS.md。不训练或微调任何 VLA，不往数据目录、contextflow_pi05、embodied_icl、layout_test、demo_swap、relayout、video_icl、icl、cf_official、libero_latent、paper_icml2027 和 shared 里写任何文件。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
