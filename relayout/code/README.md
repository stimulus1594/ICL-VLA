# openpi 上的 in-context learning：RICL 复现 + π0.5 ICL

项目目录：`/high_perf_store3/users/fuhu/zero-wam/icl`（`$ICL_ROOT`）。环境：`source icl/env.sh`（RICL 代码）或 `source icl/env.sh openpi`（上游 openpi，π0.5）。

## 0. 已停止的实验（2026-11-23）

本机（t-20261118181804-f7nx7）上唯一在跑的实验是 Zero-WAM 单机 8 卡后训练 `sn8_robotwin_20261119_0933`。
停止时在第 46068/50000 步，最后一个 checkpoint 是 `zero-wam/outputs/train_singlenode/sn8_robotwin_20261119_0933/checkpoints/checkpoint_step_46000`（22 GB，完整）。
代码不保存优化器状态，不能续训。平台入口的 `keep_gpu_alive_8gpu.py`（PID 777）不是实验，没有动。
另一台机器 t-20261118145657-2fbdd 上的 `ckpt_compare_run1` 不是本机实验，没有动。

## 1. 复现的工作：RICL

- 论文：RICL: Adding In-Context Adaptability to Pre-Trained Vision-Language-Action Models（Sridhar et al., CoRL 2025, arXiv:2508.02062）。
- 代码：<https://github.com/ricl-vla/ricl_openpi>（openpi 的 fork，π0-FAST-DROID），克隆在 `icl/ricl_openpi`（上游 `a2d35f9`），LIBERO 移植在分支 `libero`。
- 方法：
  - 检索：DINOv2 ViT-B/14 的 patch 特征（16×16 个 patch 平均成 8×8 块，64×768 维），对俯视相机图像做 L2 kNN，取 K=4 个最近的 (观测, 动作块)。
  - 上下文：4 个检索块 + 当前观测块。每块 = 图像 token + 文本 `Task: ..., State: ...;\n`（补齐到 max_len/2）+ `Action: <FAST tokens>|`（检索块不算 loss）。块之间因果。
  - 动作插值（REGENT 式）：输出分布 = w·onehot(第 1 个检索样本的动作 token) + (1−w)·softmax(logits)，w = exp(−λ·d/d_max)，λ=10，训练和推理都用。
  - 训练（priming）：检索只在同一任务的其他 episode 里做。冻结 SigLIP，全量微调 LLM，batch 16，10k 步，cosine（warmup 300，峰值 2.5e-5，3000 步衰减到 2.5e-6），无 EMA。
- 原文在真实 Franka DROID 上评测，本机没有机器人。按 arXiv:2610.05492（When Does Retrieval Help?，在 LIBERO 上重做了 RICL）的协议在仿真里复现：
  - 初始化 `pi0_fast_libero`（HF `Fisher-Wang/pi0-fast-libero-jax`，官方 checkpoint 的转存）。
  - RICL 后训练：LIBERO-90 任务 0–19，每任务 20 条示范，10k 步（约 2.85 个 epoch，原 README 用的是“3 个 epoch”的 checkpoint）。
  - 评测：LIBERO-90 任务 20–69（训练没见过），每任务 10 个固定初始状态（benchmark 的 init states 0–9），检索库每任务 20 条示范，K=4。
  - 他们的结果（只算有至少一次成功的 25 个任务，共享检索库，不用插值）：RICL-Image 40.0%，RICL-VLAFeat 40.4%，RICL-ImageState 36.8%，RICL-Random 26.0%。

### 移植时的决定（和原代码的差别）

| 项目 | 做法 | 原因 |
| --- | --- | --- |
| 示范数据 | 按 OpenVLA 的 regenerate_libero_dataset 协议重放原始 HDF5：256×256 渲染、去 no-op、只留成功的；图像转 180°、state=[eef_pos, axis-angle, gripper_qpos]，和 openpi LIBERO 客户端一致 | openpi 的 LIBERO checkpoint 就是在这种数据上训的 |
| 任务 51 | 50 条示范全部重放失败，评测排除（49 个任务） | 没有可用的示范 |
| 归一化 | z-score，用 pi0_fast_libero 自带的统计量 | 上游 openpi 现在的 `pi0_fast_libero` 配置用 quantile，但在它自己的训练数据上，quantile 的动作 MAE 是 0.27，z-score 是 0.015（`libero_icl/check_openpi_policy.py`）。RICL 的 DROID 配置也是 z-score |
| 动作表示 | 保留 pi0_fast_libero 的 extra delta transform（前 6 维减 state） | checkpoint 的动作统计量是 (action − state) 的；去掉后 MAE 从 0.26 变成 0.84 |
| 图像 | 每块 3 张：俯视、腕部、全零图（不 mask） | 和 pi0_fast_libero 的训练输入一致 |
| max_token_len | 128（前缀/后缀各 64） | 实测前缀最长 56、后缀最长 44 个 token |
| kNN | GPU 上精确 L2（原代码用 autofaiss 建索引） | 数据量小，精确检索更简单 |
| 解码 | 生成 `|` 后停止 | 只省时间：`|` 之后的 token 本来就会被丢掉 |
| checkpoint | 修了 orbax 0.11.13 下 async save 的 CallbackHandler（换成上游写法） | 原写法保存时报 FileExistsError |

## 2. 第二步：基于 π0.5 的 ICL（π0.5-RICL，`icl/openpi_icl`）

在上游 openpi（`icl/openpi`，`215abfb`）的 `Pi0`（`pi05=True`）上重新组织输入，参数树和 π0.5 完全一样，`pi05_libero` 直接加载：

- 上下文：K=4 个检索块 + 当前块，每块 2 张图（俯视、腕部；pi05_libero 本来就 mask 掉第三张）+ 文本。
  检索块文本 `Task: {prompt}, State: {state};\n` + `Action: {检索动作块的 FAST tokens}|`；当前块文本 `Task: ..., State: ...;\n` + `Action: `（这正是 π0.5 的离散 state 提示格式）。前缀、后缀各补齐到 64，padding 被 mask。
- 注意力：和 RICL 一样块间因果；块内图像和前缀双向，检索块的动作 token 因果。
- 输出：当前块的动作块由 action expert 用 flow matching 生成，能看到整个上下文（π0.5 原本的方式）。
- RICL 的 token 级插值没有直接对应，改成可选的推理时插值：a = w·a_ret0 + (1−w)·a_model（默认关）。
- 训练配方和 RICL 一样：LIBERO-90 任务 0–19、冻结 SigLIP、batch 16、10k 步、同一 LR schedule、无 EMA；quantile 归一化，用 pi05_libero 的统计量，不加 extra delta。

## 运行

```bash
source icl/env.sh            # RICL 代码
python -m libero_icl.regenerate --suite libero_90 --task_ids 0-69 --num_demos 20 \
  --raw_dir $SHARED_ROOT/datasets/libero_original_hdf5/libero_90 --out_dir $ICL_ROOT/data/libero90 --workers 35
python -m libero_icl.build_retrieval embed --data_dir $ICL_ROOT/data/libero90 --task_ids 0-69
python -m libero_icl.build_retrieval knn   --data_dir $ICL_ROOT/data/libero90 --task_ids 0-19
python -m libero_icl.build_retrieval stats --data_dir $ICL_ROOT/data/libero90 --task_ids 0-19 --num_retrieved 4
bash icl/scripts/train_ricl.sh run1                       # RICL 训练（8 卡，约 11 小时）
nohup bash icl/scripts/pipeline.sh > icl/logs/pipeline.log 2>&1 &   # 之后的评测、π0.5 训练和评测
python -m libero_icl.summarize icl/outputs/eval/<run1> icl/outputs/eval/<run2> ...
```

`scripts/pipeline.sh` 的阶段（默认顺序）：等 RICL 训练结束 → RICL（任务内检索库，带插值）+ pi0_fast_libero 基线 → π0.5-RICL 训练（`PI05_CONFIG`，默认 `pi05_libero_ricl_mix`；另一台机器正在训同一配置时跳过）→ π0.5-RICL + RICL 不插值 + pi05_libero 基线 → 两个模型的共享检索库 + RICL 随机检索。每个阶段都能断点续跑。
评测按任务写 `icl/outputs/eval/<name>/task_XX.json`，并用 `task_XX.claim` 认领任务，所以两台机器可以写同一个目录；π0.5-RICL 训练用 vePFS 上的锁文件（`outputs/checkpoints/pi05_libero_ricl_run1.lock`，每分钟更新，15 分钟不更新视为失效）避免两台机器重复训练。
在 t-20261118145657-2fbdd 上执行 `nohup bash /high_perf_store3/users/fuhu/zero-wam/icl/scripts/remote_jobs.sh > /high_perf_store3/users/fuhu/zero-wam/icl/logs/pipeline_remote.log 2>&1 &`，那台机器会先训练 π0.5-RICL，再帮忙跑所有评测。

## 已验证

| 项目 | 结果 |
| --- | --- |
| 示范重放 | 69 个任务 × 20 条 = 1380 条，任务 51 失败 |
| DINOv2 特征 | 和 RICL 原函数输出完全一致（max abs diff 0） |
| 训练检索 | 任务 0–19 共 56112 帧，d_max = 154.28 |
| pi05_libero 离线 | 在自己的训练数据上动作 MAE 0.016 |
| pi0_fast_libero 离线 | z-score + extra delta：MAE 0.015；quantile：0.27；去掉 delta：0.84 |
| 评测循环 | pi0_fast_libero 在 libero_spatial 任务 0、1 上 6/6 成功 |
| RICL 训练 | 8×H20，4.0 s/步；1000 步 checkpoint 在训练任务帧上动作 MAE 0.009，闭环评测跑通 |
| π0.5-RICL | CPU 上 dummy 模型：loss、采样、块因果 mask、3 步训练和保存、评测循环都跑通；真实 pi05_libero 权重在 CPU 上 3 步训练 loss 0.021；GPU 上推理跑通 |

## 结果

### RICL 复现（LIBERO-90 任务 20–69，去掉 51，共 49 个训练没见过的任务，每任务 10 次）

| 方法 | 49 个任务 | RICL 至少成功一次的 22 个任务 |
| --- | --- | --- |
| pi0_fast_libero（不检索，不做 RICL 训练） | 122/490 = 24.9% | 53.2% |
| RICL-π0-FAST（任务内检索库，带插值，10k 步） | 80/490 = 16.3% | 36.4% |
| arXiv:2610.05492 报告的 RICL-Image（共享检索库，不插值，他们的 25 个任务） | – | 40.0% |

- 按 2610.05492 的口径（只算 RICL 至少成功一次的任务），复现的 36.4% 和他们的 40.0% 接近。
- 但同一批任务上，没有做 RICL 训练的 pi0_fast_libero 更好：配对 McNemar 检验中，只有 RICL 成功的 17 次，只有基线成功的 59 次，p = 1.4e-6。2610.05492 没有报告这个基线。
- RICL 更好的任务有 8 个（如 35 open the microwave 2 vs 0），更差的有 14 个（如 20 turn on the stove 1 vs 10，24 put the black bowl in the bottom drawer 2 vs 9），两者都 0/10 的有 23 个。
- RICL 在自己的 priming 任务上没有问题：任务 2、9、10 闭环 15/15。所以问题是迁移：只用 20 个任务做 RICL 训练后，模型丢掉了 pi0_fast_libero 原有的一部分泛化能力，20 条新任务示范的上下文补不回来。
- 检索：在线检索 100% 来自本任务（任务内检索库），但查询离示范帧越来越远（归一化距离中位数 0.97，d_max 按训练集算），插值权重平均只有 0.0009，所以插值基本不起作用。
- 离线指标（任务内留一法，前 5 步动作 MAE，10 个任务）：pi0_fast_libero 0.119，RICL 2000 步 0.121、5000 步 0.117，直接复制最近邻示范的动作 0.111。离线误差分不出差别，闭环成功率才看得出来。

原始结果：`outputs/eval/ricl_run1_task`、`outputs/eval/pi0_fast_libero`，汇总 `outputs/eval/summary_round1.txt`。

### π0.5 ICL 的调整

根据上面的结论，π0.5-RICL 的主配置 `pi05_libero_ricl_mix` 在 priming 数据里加入 pi05_libero 原本训练过的 40 个 LIBERO spatial/object/goal/10 任务（每个 20 条，`libero_icl/convert_lerobot.py`，任务号 100–139），即 60 个任务、189581 帧，其余配方不变。和 RICL 完全同数据的 20 任务配置 `pi05_libero_ricl` 也保留着（`scripts/remote_jobs.sh` 会在第二台机器上训它）。

## 任务清单

| # | 任务 | 状态 |
| --- | --- | --- |
| 0 | 停止本机实验 | 完成 |
| 1.1 | 环境、LIBERO 配置、tokenizer、checkpoint 下载 | 完成 |
| 1.2 | LIBERO-90 任务 0–69 示范重放 | 完成 |
| 1.3 | DINOv2 特征 + 同任务 kNN | 完成 |
| 1.4 | RICL 的 LIBERO 适配 + 核对 pi0_fast_libero 的变换 | 完成 |
| 1.5 | RICL 后训练 10k 步（`outputs/checkpoints/pi0_fast_libero_ricl/run1`，loss 7.64 → 0.87） | 完成 |
| 1.6 | 评测：pi0_fast_libero、RICL（插值开） | 完成 |
| 1.7 | 评测：RICL（插值关、共享检索库、随机检索） | 待做（pipeline 自动） |
| 2.1 | π0.5-RICL 模型、数据、训练、推理代码 | 完成 |
| 2.2 | π0.5-RICL-mix 训练 10k 步（2.4 s/步） | 进行中 |
| 2.3 | 评测：pi05_libero、π0.5-RICL-mix | 待做（pipeline 自动） |
