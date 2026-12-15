# openpi 上的 In-Context Learning：RICL 复现与 π0.5-RICL

本报告由 `python -m libero_icl.report` 生成（`source icl/env.sh openpi`），网页版是同目录的 `index.html`（视频可直接播放）。所有数字都来自 `icl/outputs/eval/<run>/task_XX.json`。

## 1. 做了什么

1. 复现 openpi 上的 in-context learning 工作 **RICL**（Sridhar et al., CoRL 2025, arXiv:2508.02062，代码 ricl-vla/ricl_openpi，基于 π0-FAST）。原文在真实 Franka DROID 上评测，这里按 arXiv:2610.05492（When Does Retrieval Help?，在 LIBERO 上重做了 RICL）的协议在 LIBERO-90 仿真中复现。
2. 在上游 openpi 的 π0.5 上实现 RICL 式的 in-context learning（**π0.5-RICL**），用同一套数据、检索和评测协议，与 π0.5 基线和 RICL-π0-FAST 对比。

## 2. RICL 方法（复现对象）

- 检索：DINOv2 ViT-B/14 的 patch 特征（16×16 patch 平均成 8×8 块，64×768 维），对俯视相机图像做 L2 kNN，取 K=4 个最近的 (观测, 动作块)。
- 上下文：4 个检索块 + 当前观测块，每块 = 图像 token + `Task: ..., State: ...;\n` + `Action: <FAST tokens>|`（检索块不算 loss）。块与块之间因果。
- 动作插值（REGENT 式）：输出分布 = w·onehot(第 1 个检索样本的动作 token) + (1−w)·softmax(logits)，w = exp(−λ·d/d_max)，λ=10。
- 训练（priming）：只在同一任务的其他示范里检索。冻结 SigLIP，batch 16，10k 步，cosine（warmup 300，峰值 2.5e-5，3000 步降到 2.5e-6），无 EMA。

## 3. 实验协议（LIBERO-90）

| 项目 | 设置 |
| --- | --- |
| 初始化 | RICL：`pi0_fast_libero`；π0.5-RICL：`pi05_libero`（两者都只在 LIBERO spatial/object/goal/10 上微调过，没见过 LIBERO-90） |
| priming 数据 | LIBERO-90 任务 0–19，每任务 20 条示范（56112 帧）；π0.5-RICL-mix 另加 pi05_libero 自己训练过的 40 个 LIBERO 任务（任务号 100–139，共 189581 帧） |
| 评测任务 | LIBERO-90 任务 20–69，去掉 51（50 条示范全部重放失败），共 49 个任务 |
| 每任务次数 | 10 次，benchmark 初始状态 0–9（openpi LIBERO 客户端的流程：seed 7，等待 10 步，每 5 步重新规划，最长 400 步） |
| 检索库 | “任务库”= 当前任务的 20 条示范（RICL 原设定）；“共享库”= 49 个评测任务的全部示范（2610.05492 的设定）；“随机检索”= 从任务库里均匀随机取 4 帧 |
| 示范数据 | 按 OpenVLA 的协议重放原始 HDF5：256×256 渲染，去 no-op，只保留成功的；图像转 180°，state = [eef_pos, axis-angle, gripper_qpos]，和 openpi 的 LIBERO 客户端一致 |

移植时的关键决定（细节见 `icl/README.md`）：

- **pi0_fast_libero 的输入输出变换**：上游 openpi 现在的配置用 quantile 归一化，但在 checkpoint 自己的训练数据上，quantile 的动作 MAE 是 0.27，z-score 是 0.015；去掉 extra delta transform 后 MAE 是 0.84。所以用 z-score + extra delta（RICL 的 DROID 配置本来也是 z-score）。
- RICL 的 checkpoint 保存在 orbax 0.11.13 下会报错，换成上游 openpi 的 CallbackHandler；kNN 用 GPU 精确检索代替 autofaiss；解码时生成 `|` 就停止（只省时间，不改变输出）。

## 4. π0.5-RICL 设计

π0.5 的提示格式本来就是 `Task: {prompt}, State: {state};\nAction: `，和 RICL 的块格式一样，所以：

- 上下文：4 个检索块 + 当前块，每块 2 张图（俯视、腕部）+ 文本。检索块文本是 `Task: ..., State: ...;\n` + `Action: {检索动作块的 FAST tokens}|`；当前块文本是 `Task: ..., State: ...;\n` + `Action: `。前缀、后缀各补齐到 64 个 token，padding 被 mask 掉。
- 注意力：和 RICL 一样块间因果；块内图像和文本前缀双向，检索动作 token 因果。
- 输出：当前块的动作块仍由 π0.5 的 action expert 用 flow matching 生成，它能看到整个上下文。参数树和 π0.5 完全相同，`pi05_libero` 直接加载，不加新参数。
- RICL 的 token 级插值在 flow matching 里没有对应，改成可选的推理时插值 a = w·a_ret0 + (1−w)·a_model（默认关，单独评测）。
- 训练配方和 RICL 相同（冻结 SigLIP、batch 16、10k 步、同一 LR、无 EMA），quantile 归一化、pi05_libero 自带统计量、不加 extra delta。
- priming 数据（`pi05_libero_ricl_mix`）：RICL 复现显示只用 20 个任务做 priming 会损害原模型在新任务上的能力（见下文），所以 π0.5-RICL 的主配置把 pi05_libero 自己训练过的 40 个 LIBERO 任务也放进 priming 数据。和 RICL 同数据的 20 任务配置 `pi05_libero_ricl` 也写好了（`scripts/remote_jobs.sh` 会在第二台机器上训练它）。

### v2：检索到的动作直接给 action expert（`pi05_libero_ricl_mix_ac`）

v1 里检索到的动作只以 FAST token 的形式出现在 VLM 前缀里。v2 把检索块的动作块（归一化后的连续值）用 action expert 自己的 `action_in_proj` 编码成 4×10 个干净的动作 token，放在带噪的当前动作块前面。上下文动作 token 看得到前缀和彼此，看不到当前动作 token。不加新参数，其余和 v1 完全相同。

### v3：v2 + 指令 dropout（`pi05_libero_ricl_mix_ac_pd`）

训练时以 0.5 的概率去掉一个样本所有块的任务指令。LIBERO-90 的一个场景里有多个任务，只看画面分不出要做哪个，这时示范是唯一的任务信息。评测时分别测带指令和只给示范（不带指令）。

### v3 + EMA（`pi05_libero_ricl_mix_ac_pd_ema`）和 RICL + EMA（`pi0_fast_libero_ricl_ema`）

两个初始化都是带 EMA 训出来的（pi05_libero 0.999，pi0_fast_libero 0.99），RICL 的配方和上面的 ICL 训练都没有 EMA。这两个配置在训练时维护可训练权重的 EMA（decay 0.999），checkpoint 的 params 是 EMA 权重，其余和 v3、RICL 完全相同。

- 冻结的 SigLIP 权重是 bfloat16，上游 openpi 的写法（对所有权重做 EMA）会让它们漂移（decay 0.99 时一个常数张量 100 步最多变 14%），所以 EMA 只对可训练权重做。
- 同一次训练的原始权重用 `python -m openpi_icl.raw_params` 导出后单独评测，表里标“原始权重”。同种子、同数据顺序的两次训练因为 GPU 的非确定性也会分开（最终权重相距 23.7，EMA 只改变 2.4），所以有无 EMA 的比较用同一次训练的两组权重。
- 上面的配方在第 3000 步把学习率降到 2.5e-6，EMA 平均的最后约 1000 步里权重几乎不动。`pi05_libero_ricl_mix_ac_pd_ema_constlr`（表里“恒定LR”）只改一处：学习率在 warmup 之后一直是 2.5e-5，和 pi05_libero 自己的配方一样（`decay_lr` 等于 `peak_lr`，EMA 0.999）。这时 EMA 和原始权重相距 22.4，它的原始权重就是“学习率不衰减、无 EMA”的模型。

### 对照和探针

- kNN 动作复制：没有模型，执行最近示范帧之后的动作块（RICL 插值权重取 1 的极端情况，VINN 式）。
- 离线上下文探针：49 个评测任务，示范 0 每 20 步一帧当查询，在 kNN（本任务其余示范）、本任务随机帧、相邻任务号的示范三种上下文下，比较前 5 步动作的平均绝对误差。不读上下文的模型三者一样。

## 5. 代码

| 路径 | 内容 |
| --- | --- |
| `icl/libero_icl/` | 示范重放、DINOv2 特征和 kNN、检索库、LIBERO 评测循环、离线评测、汇总、本报告 |
| `icl/ricl_openpi`（分支 `libero`） | RICL 的 LIBERO 移植：数据集、变换、`pi0_fast_libero_ricl` 配置、检索策略 |
| `icl/openpi_icl/` | π0.5-RICL：模型（`model.py`，v2 的 `action_context`）、数据（`data.py`，v3 的指令 dropout）、训练（`train.py`，可选 EMA）、推理（`policy.py`）、配置（`config.py`）、EMA checkpoint 的原始权重导出（`raw_params.py`） |
| `icl/scripts/` | 下载、RICL 训练、分片评测、两台机器的流水线、第 4/5 轮任务（`v2_jobs.sh`、`v3_jobs.sh`、`round4_extra.sh`）、第 6 轮 EMA（`ema_jobs.sh`、`ema_followup.sh`）、第 7 轮学习率不衰减的 EMA（`ema_constlr_jobs.sh`） |

## 结果总表

LIBERO-90 任务 20–69（训练时没见过，任务 51 没有可重放的示范，去掉），每任务 benchmark 初始状态 0–9 各 1 次。“RICL 子集”= `ricl_run1_shared` 至少成功一次的任务（arXiv:2610.05492 的筛选方式：RICL-Image、共享检索库、不插值）。McNemar 是和同系列基线在同一批 (任务, 初始状态) 上的配对精确检验。

| 方法 | 任务数 | 成功/次数 | 成功率 (95% CI) | RICL 子集 | 对基线 McNemar（只 ICL 成功 / 只基线成功 / p） |
| --- | --- | --- | --- | --- | --- |
| π0-FAST 基线 (pi0_fast_libero) | 49 | 122/490 | 24.9% (21.3–28.9) | 60.5% (19 个任务) |  |
| RICL-π0-FAST (任务库, 插值) | 49 | 80/490 | 16.3% (13.3–19.9) | 38.4% (19 个任务) | 17 / 59 / 1.4e-06 |
| RICL-π0-FAST (任务库, 不插值) | 49 | 79/490 | 16.1% (13.1–19.6) | 38.4% (19 个任务) | 16 / 59 / 6.1e-07 |
| RICL-π0-FAST (共享库, 不插值) | 49 | 76/490 | 15.5% (12.6–19.0) | 40.0% (19 个任务) | 12 / 58 / 2.2e-08 |
| RICL-π0-FAST (随机检索) | 49 | 70/490 | 14.3% (11.5–17.7) | 33.2% (19 个任务) | 12 / 64 / 1e-09 |
| RICL-π0-FAST (共享库, 随机检索) | 49 | 73/490 | 14.9% (12.0–18.3) | 35.3% (19 个任务) | 12 / 61 / 4.8e-09 |
| RICL-π0-FAST (5000 步) | 49 | 84/490 | 17.1% (14.1–20.7) | 40.0% (19 个任务) | 14 / 52 / 2.8e-06 |
| RICL-π0-FAST+EMA (任务库, 插值) | 49 | 78/490 | 15.9% (12.9–19.4) | 37.4% (19 个任务) | 15 / 59 / 2.6e-07 |
| RICL-π0-FAST+EMA (共享库, 不插值) | 49 | 75/490 | 15.3% (12.4–18.8) | 36.3% (19 个任务) | 10 / 57 / 4e-09 |
| RICL-π0-FAST+EMA 的原始权重 (任务库, 插值) | 49 | 82/490 | 16.7% (13.7–20.3) | 40.0% (19 个任务) | 12 / 52 / 4.6e-07 |
| π0.5 基线 (pi05_libero) | 49 | 177/490 | 36.1% (32.0–40.5) | 67.4% (19 个任务) |  |
| π0.5-RICL (任务库) | 49 | 178/490 | 36.3% (32.2–40.7) | 70.0% (19 个任务) | 22 / 21 / 1 |
| π0.5-RICL (共享库) | 49 | 167/490 | 34.1% (30.0–38.4) | 66.8% (19 个任务) | 21 / 31 / 0.21 |
| π0.5-RICL (随机检索) | 49 | 187/490 | 38.2% (34.0–42.5) | 73.2% (19 个任务) | 30 / 20 / 0.2 |
| π0.5-RICL (任务库, 插值) | 49 | 176/490 | 35.9% (31.8–40.3) | 70.0% (19 个任务) | 22 / 23 / 1 |
| π0.5-ICL v2 动作上下文 (任务库) | 49 | 187/490 | 38.2% (34.0–42.5) | 70.0% (19 个任务) | 32 / 22 / 0.22 |
| π0.5-ICL v2 动作上下文 (随机检索) | 49 | 177/490 | 36.1% (32.0–40.5) | 70.0% (19 个任务) | 22 / 22 / 1 |
| π0.5-ICL v3 动作上下文+指令dropout (任务库) | 49 | 193/490 | 39.4% (35.2–43.8) | 74.2% (19 个任务) | 38 / 22 / 0.052 |
| π0.5-ICL v3 (任务库, 不给指令) | 49 | 140/490 | 28.6% (24.8–32.7) | 52.1% (19 个任务) | 19 / 56 / 2.2e-05 |
| π0.5-ICL v3 (随机检索) | 49 | 186/490 | 38.0% (33.8–42.3) | 73.2% (19 个任务) | 30 / 21 / 0.26 |
| π0.5-ICL v3+EMA (任务库) | 49 | 186/490 | 38.0% (33.8–42.3) | 74.2% (19 个任务) | 28 / 19 / 0.24 |
| π0.5-ICL v3+EMA (任务库, 不给指令) | 49 | 143/490 | 29.2% (25.3–33.4) | 53.2% (19 个任务) | 21 / 55 / 0.00012 |
| π0.5-ICL v3+EMA (随机检索) | 49 | 185/490 | 37.8% (33.6–42.1) | 74.7% (19 个任务) | 26 / 18 / 0.29 |
| π0.5-ICL v3+EMA 的原始权重 (任务库) | 49 | 189/490 | 38.6% (34.4–43.0) | 74.2% (19 个任务) | 30 / 18 / 0.11 |
| π0.5-ICL v3+EMA 的原始权重 (任务库, 不给指令) | 49 | 144/490 | 29.4% (25.5–33.6) | 54.7% (19 个任务) | 21 / 54 / 0.00018 |
| π0.5-ICL v3+EMA 恒定LR (任务库) | 49 | 185/490 | 37.8% (33.6–42.1) | 71.6% (19 个任务) | 38 / 30 / 0.4 |
| π0.5-ICL v3+EMA 恒定LR (任务库, 不给指令) | 49 | 161/490 | 32.9% (28.8–37.1) | 61.1% (19 个任务) | 26 / 42 / 0.068 |
| π0.5-ICL v3+EMA 恒定LR (随机检索) | 49 | 177/490 | 36.1% (32.0–40.5) | 69.5% (19 个任务) | 24 / 24 / 1 |
| π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库) | 49 | 201/490 | 41.0% (36.8–45.4) | 73.2% (19 个任务) | 45 / 21 / 0.0043 |
| π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库, 不给指令) | 49 | 159/490 | 32.4% (28.5–36.7) | 61.6% (19 个任务) | 31 / 49 / 0.057 |
| kNN 动作复制（无模型，任务库） | 49 | 304/490 | 62.0% (57.7–66.2) | 68.4% (19 个任务) |  |
| kNN 动作复制（无模型，共享库） | 49 | 106/490 | 21.6% (18.2–25.5) | 28.9% (19 个任务) |  |

## 在线检索：检索到的示范帧来自本任务的比例

| 方法 | 同任务比例 | 检索帧数 |
| --- | --- | --- |
| RICL-π0-FAST (任务库, 插值) | 100.0% | 142332 |
| RICL-π0-FAST (任务库, 不插值) | 100.0% | 142684 |
| RICL-π0-FAST (共享库, 不插值) | 24.9% | 142996 |
| RICL-π0-FAST (随机检索) | 100.0% | 143388 |
| RICL-π0-FAST (共享库, 随机检索) | 2.1% | 143360 |
| RICL-π0-FAST (5000 步) | 100.0% | 141576 |
| RICL-π0-FAST+EMA (任务库, 插值) | 100.0% | 142496 |
| RICL-π0-FAST+EMA (共享库, 不插值) | 25.8% | 142432 |
| RICL-π0-FAST+EMA 的原始权重 (任务库, 插值) | 100.0% | 141884 |
| π0.5-RICL (任务库) | 100.0% | 126292 |
| π0.5-RICL (共享库) | 28.7% | 128348 |
| π0.5-RICL (随机检索) | 100.0% | 124808 |
| π0.5-RICL (任务库, 插值) | 100.0% | 126992 |
| π0.5-ICL v2 动作上下文 (任务库) | 100.0% | 125676 |
| π0.5-ICL v2 动作上下文 (随机检索) | 100.0% | 126308 |
| π0.5-ICL v3 动作上下文+指令dropout (任务库) | 100.0% | 124396 |
| π0.5-ICL v3 (任务库, 不给指令) | 100.0% | 133368 |
| π0.5-ICL v3 (随机检索) | 100.0% | 125452 |
| π0.5-ICL v3+EMA (任务库) | 100.0% | 124492 |
| π0.5-ICL v3+EMA (任务库, 不给指令) | 100.0% | 133560 |
| π0.5-ICL v3+EMA (随机检索) | 100.0% | 125252 |
| π0.5-ICL v3+EMA 的原始权重 (任务库) | 100.0% | 125252 |
| π0.5-ICL v3+EMA 的原始权重 (任务库, 不给指令) | 100.0% | 133032 |
| π0.5-ICL v3+EMA 恒定LR (任务库) | 100.0% | 122652 |
| π0.5-ICL v3+EMA 恒定LR (任务库, 不给指令) | 100.0% | 128196 |
| π0.5-ICL v3+EMA 恒定LR (随机检索) | 100.0% | 126532 |
| π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库) | 100.0% | 120332 |
| π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库, 不给指令) | 100.0% | 128200 |
| kNN 动作复制（无模型，任务库） | 100.0% | 23919 |
| kNN 动作复制（无模型，共享库） | 19.5% | 33812 |

## 图

### 总成功率

![总成功率](figures/success.png)

### 每个任务的成功次数

![每个任务的成功次数](figures/per_task.png)

### 逐任务配对比较（虚线以上 = ICL 更好）

![逐任务配对比较（虚线以上 = ICL 更好）](figures/paired.png)

### 训练曲线

![训练曲线](figures/loss.png)

### 检索距离分布

![检索距离分布](figures/retrieval_distance.png)

### 训练（priming）任务

![训练（priming）任务](figures/tasks_priming.png)

### 评测任务

![评测任务](figures/tasks_eval.png)

### π0.5-RICL-mix 额外的 priming 任务

![π0.5-RICL-mix 额外的 priming 任务](figures/tasks_mix.png)

### π0.5-RICL 的上下文长什么样

![π0.5-RICL 的上下文长什么样](figures/context_example.png)

### π0.5-RICL 的注意力 mask

![π0.5-RICL 的注意力 mask](figures/attention_mask.png)

## 视频与可视化

对比视频：四种方法在同一初始状态（trial 0）下的执行，2 倍放大，4 倍速。检索视频：左边是当前观测，右边是此刻上下文里的 4 个检索示范帧。

### 任务 56: pick up the butter and put it in the tray

- 对比视频：[videos/compare_task56.mp4](videos/compare_task56.mp4)

![rollouts](figures/rollouts_task56.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task56.mp4](videos/retrieval_ricl_run1_task_task56.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task56.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task56.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task56.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task56.png)


### 任务 61: pick up the chocolate pudding and put it in the tray

- 对比视频：[videos/compare_task61.mp4](videos/compare_task61.mp4)

![rollouts](figures/rollouts_task61.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task61.mp4](videos/retrieval_ricl_run1_task_task61.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task61.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task61.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task61.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task61.png)


### 任务 20: turn on the stove

- 对比视频：[videos/compare_task20.mp4](videos/compare_task20.mp4)

![rollouts](figures/rollouts_task20.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task20.mp4](videos/retrieval_ricl_run1_task_task20.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task20.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task20.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task20.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task20.png)


### 任务 22: close the bottom drawer of the cabinet

- 对比视频：[videos/compare_task22.mp4](videos/compare_task22.mp4)

![rollouts](figures/rollouts_task22.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task22.mp4](videos/retrieval_ricl_run1_task_task22.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task22.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task22.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task22.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task22.png)


### 任务 24: put the black bowl in the bottom drawer of the cabinet

- 对比视频：[videos/compare_task24.mp4](videos/compare_task24.mp4)

![rollouts](figures/rollouts_task24.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task24.mp4](videos/retrieval_ricl_run1_task_task24.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task24.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task24.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task24.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task24.png)


### 任务 44: turn on the stove

- 对比视频：[videos/compare_task44.mp4](videos/compare_task44.mp4)

![rollouts](figures/rollouts_task44.png)

- 检索视频（RICL-π0-FAST (任务库, 插值)）：[videos/retrieval_ricl_run1_task_task44.mp4](videos/retrieval_ricl_run1_task_task44.mp4)

![retrieval](figures/retrieval_ricl_run1_task_task44.png)

- 检索视频（π0.5-RICL (任务库)）：[videos/retrieval_pi05_ricl_mix_run1_task_task44.mp4](videos/retrieval_pi05_ricl_mix_run1_task_task44.mp4)

![retrieval](figures/retrieval_pi05_ricl_mix_run1_task_task44.png)


