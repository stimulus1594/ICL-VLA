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
  - 训练（priming）：检索只在同一任务的其他 episode 里做。冻结 SigLIP，全量微调 LLM，batch 16，10k 步，cosine（warmup 300，峰值 2.5e-5，3000 步衰减到 2.5e-6），无 EMA（加 EMA 的对照见“结果”里的“训练时的 EMA”）。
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
- 训练配方和 RICL 一样：LIBERO-90 任务 0–19、冻结 SigLIP、batch 16、10k 步、同一 LR schedule、无 EMA（EMA 的对照见下面的 v3 + EMA）；quantile 归一化，用 pi05_libero 的统计量，不加 extra delta。

### v2：检索到的动作直接给 action expert（`pi05_libero_ricl_mix_ac`）

v1 的闭环结果（见“结果”）显示它基本没用上下文：kNN 检索 36.3%，从同一任务库随机取帧 38.2%，不检索的 pi05_libero 36.1%。
v1 里检索到的动作只以 FAST token 的形式出现在 VLM 前缀里，action expert 要先学会从 FAST token 解码出动作才能借用；priming 任务靠语言就能做对，10k 步里模型没有理由学这一步。

v2 只改一处：把检索块的动作块（归一化后的连续值，补齐到 32 维）用 action expert 自己的 `action_in_proj` 编码成 K×H = 40 个干净的动作 token，放在带噪的当前动作块前面。

- 上下文动作 token 能看到整个前缀和彼此，看不到当前动作 token；当前动作 token 能看到全部（`model.py` 的 `action_context`）。
- 不加新参数，`pi05_libero` 照样直接加载；v1 的前缀（图像 + 文本 + FAST token）不变。
- 数据、检索、训练配方和 `pi05_libero_ricl_mix` 完全相同，所以 v2 和 v1 的差别就是这条通路的作用。
- 可以看成 RICL 动作插值在连续动作上的可学习版本：照抄多少由模型自己决定。

### v3：v2 + 指令 dropout（`pi05_libero_ricl_mix_ac_pd`）

v2 训练中期的检查：

| v2 checkpoint | 离线探针 MAE：kNN / 随机帧 / 别的任务 | kNN 比随机帧低的任务数（符号检验 p） | 闭环（初始状态 0–1，98 次） |
| --- | --- | --- | --- |
| 1000 步 | 0.1128 / 0.1230 / 0.1209 | 39/49（3.9e-5） | – |
| 2000 步 | 0.1157 / 0.1217 / 0.1193 | 35/49（0.004） | 37/98，pi05_libero 同样 98 次 37/98 |
| 5000 步 | 0.1156 / 0.1196 / 0.1184 | 35/49（0.004） | – |
| 10000 步（最终） | 0.1159 / 0.1183 / 0.1167 | 27/49（0.57） | 初始状态 0–1：36/98；全部 490 次：187/490，pi05_libero 177/490 |

v2 用上了上下文，但随着训练依赖在变小（随机帧减 kNN 的误差差：0.010 → 0.006 → 0.004 → 0.002），闭环没有变好。
到最终 checkpoint，kNN 上下文只在 27/49 个任务上比随机帧好，和 v1 一样分不出来。priming 任务只看指令就能做对，所以模型没有必要依赖示范。
v3 在训练时以 0.5 的概率把一个样本所有块的指令都去掉（`Task: , State: ...`）。LIBERO-90 的场景里有多个任务，只看画面分不出要做哪个，这时示范是唯一的任务信息。
评测时分别测带指令和不带指令（只给示范，`--no_prompt 1`）两种。其余和 v2 完全相同。

对照和探针：

- **kNN 动作复制**（`--policy knn_copy`）：没有模型，执行最近示范帧之后的动作块，即 RICL 插值权重取 1 的极端情况（VINN 式）。用来看检索到的示范本身能解决多少。
- **离线上下文探针**（`libero_icl.offline_eval --context knn|random|other_task`）：49 个评测任务，每个任务用示范 0 当查询（每 20 步一帧，留一法检索），比较三种上下文下前 5 步动作的平均绝对误差。`other_task` 从下一个任务号的示范里检索（多数和本任务同场景、指令不同）。三种上下文误差一样，说明模型不看上下文。

### v3 + EMA：训练时对权重做指数滑动平均（`pi05_libero_ricl_mix_ac_pd_ema`）

两个初始化 checkpoint 都是带 EMA 训出来的：pi05_libero 用 0.999，pi0_fast_libero 用 openpi 的默认值 0.99。
RICL 的配方（`pi0_fast_droid_ricl` 里 `ema_decay=None`）和上面所有 ICL 训练都没有 EMA，最终 checkpoint 是最后一步的原始权重。
v3 + EMA 只改一处：训练时维护可训练权重的 EMA，decay 0.999（pi05_libero 自己的值，约等于最后 1000 步的平均）。checkpoint 的 `params` 是 EMA 权重，原始权重留在 `train_state` 里。种子、数据顺序和优化都和 v3 相同。

- EMA 只对可训练权重做。上游 openpi 对所有权重做 EMA，但冻结的 SigLIP 权重存成 bfloat16，decay·w + (1−decay)·w 在 bfloat16 里不一定舍入回 w。一个常数张量做 100 步 EMA 后，decay 0.9 最多漂移 1.6%，0.99 最多漂移 14%，0.999 恰好不变。所以上游代码在冻结视觉编码器、decay 0.99 时，会改坏 EMA 权重里的视觉编码器。RICL 的训练脚本做了同样的修改，配置是 `pi0_fast_libero_ricl_ema`（同样 decay 0.999）。
- `python -m openpi_icl.raw_params <ckpt> <out>` 把原始权重导出成单独的 checkpoint，这样同一次训练可以分别评测有无 EMA。
- 不直接拿 v3 当无 EMA 的对照，是因为同样的种子和数据顺序也会因为 GPU 的非确定性训出不同的权重：日志里前 10 步的 loss 和梯度范数完全一样，之后逐渐分开（第 1800 步梯度范数 0.112 对 0.098）。最终两次训练的原始权重相距 23.7，是 EMA 带来的变化（EMA 和原始权重相距 2.4）的 10 倍（可训练权重的 L2 距离，相对初始化的位移是 38.3）。

### v3 + EMA，学习率不衰减（`pi05_libero_ricl_mix_ac_pd_ema_constlr`）

v3 + EMA 的 EMA 权重和原始权重几乎一样（见“结果”），因为学习率在第 3000 步已经降到 2.5e-6，EMA 平均的最后约 1000 步里权重基本不动。
pi05_libero 自己的配方是 warmup 之后学习率一直保持峰值（`decay_lr` 等于 `peak_lr`），再加 EMA 0.999，这时候后期权重的噪声只靠 EMA 平均掉。这组检验在这种配方下 EMA 有没有用。

- 只改一处：学习率在 300 步 warmup 之后一直是 2.5e-5（v3 + EMA 是到第 3000 步余弦衰减到 2.5e-6）。数据、种子、指令 dropout 0.5、EMA 0.999（只对可训练权重）都和 v3 + EMA 相同，前 300 步的学习率完全一样，日志里第 0、10、20 步的 loss 和梯度范数也和 v3 + EMA 一样。
- EMA 不改变更新，所以同一次训练的原始权重就是“学习率不衰减、无 EMA”的模型。三组比较：EMA 权重对原始权重是这种配方下 EMA 的作用；原始权重对 v3 是学习率衰减的作用（都没有 EMA）；EMA 权重对 v3 是 pi05_libero 式配方（恒定学习率 + EMA）对 RICL 式配方（衰减、无 EMA）。
- 本机只有 8 张卡，RICL + EMA 的训练在第 1300 步左右暂停，先跑这组；`scripts/ema_constlr_jobs.sh` 跑完这组后从 RICL + EMA 第 1000 步的 checkpoint 续训（11-27 13:58 开始，日志里恢复了第 1000 步的 `train_state` 和 EMA 权重）。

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

`scripts/final_evals.sh` 跑剩下的消融（π0.5-RICL 随机检索和插值、RICL 5000 步，然后两个模型的共享检索库和 RICL 随机检索），最后重新生成报告。
`scripts/v2_jobs.sh` 跑第 4 轮：后台训练 v2（FSDP 8 卡，和还在跑的评测共用 GPU）→ 等评测结束 → 离线上下文探针 → kNN 动作复制闭环评测 → 等 v2 训练结束 → v2 的任务库 kNN 和随机检索评测 → 报告。
它在运行时不要改这个文件（bash 边执行边读脚本）；重启时用 `STAGES=` 跳过 `train_bg`，否则会再起一个训练。
`scripts/round4_extra.sh`：v2 训练结束后跑 v2 的离线探针；v3 训练结束后（RICL 的自回归解码和训练同时跑会让训练慢约 9 倍）跑 RICL 共享库随机检索（2610.05492 的 RICL-Random），最后生成报告。
`scripts/v3_jobs.sh`：等 v2 训练结束 → 训练 v3（vePFS 锁，另一台机器在训时等待）→ v3 评测（带指令 kNN、不带指令 kNN、随机检索）→ 探针 → 报告。
`scripts/v2_early_eval.sh`：把训练中间的 checkpoint 复制出来（训练只保留 5000 的倍数），每任务 2 次快速闭环评测。
`scripts/ema_jobs.sh`：训练 v3 + EMA（`pi05_libero_ricl_mix_ac_pd_ema`）→ EMA 权重的三组评测（带指令 kNN、不带指令 kNN、随机检索）→ 5000 步和最终 checkpoint 的探针（带和不带指令）→ 报告。
`scripts/ema_followup.sh`：等 `ema_jobs.sh` 结束 → 导出同一次训练的原始权重（`openpi_icl.raw_params`，写到 `run1_raw/9999`），评测带指令和不带指令 kNN、跑探针 → 训练 RICL + EMA（`pi0_fast_libero_ricl_ema`，数据并行 8 卡，和 RICL run1 一样）→ RICL + EMA 的任务库（带插值）、共享库（不插值）评测和原始权重的任务库评测 → RICL + EMA 的探针 → 报告。
`scripts/ema_constlr_jobs.sh`：训练学习率不衰减的 v3 + EMA（`pi05_libero_ricl_mix_ac_pd_ema_constlr`）→ 导出 5000、9999 步的原始权重 → 五组评测同时跑（EMA 权重：带指令 kNN、不带指令 kNN、随机检索；原始权重：带指令、不带指令 kNN）→ EMA 和原始权重在 5000、9999 步的探针 → 报告 → 续训暂停的 RICL + EMA（`ema_followup.sh` 的 `ricl_train ricl_eval ricl_probe report` 阶段）。

从 agent 的工具调用里（或任何可能被中止的 shell 里）启动这些脚本时，用 `setsid nohup bash icl/scripts/<脚本> >> <日志> 2>&1 < /dev/null &`。
只用 `nohup` 时，脚本和那次工具调用在同一个进程组里，中止调用会把脚本和它的子进程一起杀掉：2026-11-25 18:26 在 t-20261126001512-qkjhj 上，三个脚本就是这样被杀的（agent 日志里在同一时刻记录了 abort），留下了任务 20–27 的 claim 文件和一个 v3 训练锁。
重启前删掉这些文件；锁文件里记的主机名和 PID 可以用来确认持有者已经不在了。

**第二台机器（t-20261118145657-2fbdd）**：在那台机器上执行

```bash
nohup bash /high_perf_store3/users/fuhu/zero-wam/icl/scripts/remote_jobs.sh > /high_perf_store3/users/fuhu/zero-wam/icl/logs/pipeline_remote.log 2>&1 &
```

它会马上拿锁训练 v3，然后和本机一起分担 v3 的评测。本机的 `v3_jobs.sh` 发现锁被占用就等待，最终 checkpoint 出现后直接跳到评测。这样 v3 能早大约 5 小时出结果。
（2026-11-26 v3 已经在 t-20261126001512-qkjhj 上训完、评测完，第二台机器不再需要。）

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
| 训练时的 EMA | dummy 模型 decay 0.9，3 步训练 + 续训到 5 步：`params`（EMA）和 `train_state` 里的原始权重在 27/28 个可训练张量上不同，23 个冻结的 SigLIP 张量完全相同（只改 EMA 范围之前有 10 个不同）。v3 + EMA 第 1000 步：SigLIP 23/23 个张量 EMA = 原始 = pi05_libero；可训练权重到初始化的 L2 距离，原始 29.5，EMA 11.0（0.375 倍，decay 0.999 在第 1000 步约为 0.37）。训练速度 2.5 s/步，和 v3 一样。RICL 的 checkpoint 原来不存 `train_state`（上游为了省时间注释掉了），EMA 训练时原始权重会丢、也不能续训；改成有 EMA 时保存之后，RICL + EMA 第 1000 步的 checkpoint 里 `train_state` 有原始权重（32 个张量）、优化器状态和步数 |

## 结果

### RICL 复现（LIBERO-90 任务 20–69，去掉 51，共 49 个训练没见过的任务，每任务 10 次）

| 方法 | 49 个任务 | RICL-共享库至少成功一次的 19 个任务 | 对 pi0_fast_libero 的 McNemar（只 RICL 成功 / 只基线成功 / p） |
| --- | --- | --- | --- |
| pi0_fast_libero（不检索，不做 RICL 训练） | 122/490 = 24.9% | 60.5% | |
| RICL，共享检索库，不插值（2610.05492 的设定） | 76/490 = 15.5% | **40.0%** | 12 / 58 / 2.2e-8 |
| RICL，任务库，带插值（RICL 原设定） | 80/490 = 16.3% | 38.4% | 17 / 59 / 1.4e-6 |
| RICL，任务库，不插值 | 79/490 = 16.1% | 38.4% | 16 / 59 / 6.1e-7 |
| RICL，任务库，随机检索 | 70/490 = 14.3% | 33.2% | 12 / 64 / 1.0e-9 |
| RICL，共享库，随机检索，不插值（2610.05492 的 RICL-Random） | 73/490 = 14.9% | 35.3% | 12 / 61 / 4.8e-9 |
| RICL，任务库，带插值，5000 步 checkpoint | 84/490 = 17.1% | – | 14 / 52 / 2.8e-6 |
| RICL + EMA 0.999，任务库，带插值（EMA 权重 / 同一次训练的原始权重） | 78/490 = 15.9% / 82/490 = 16.7% | 37.4% / 40.0% | 15 / 59 / 2.6e-7；12 / 52 / 4.6e-7 |
| RICL + EMA 0.999，共享库，不插值（EMA 权重） | 75/490 = 15.3% | 36.3% | 10 / 57 / 4.0e-9 |
| arXiv:2610.05492 报告的 RICL-Image（共享库，不插值，他们的 25 个任务） | – | 40.0% | – |
| arXiv:2610.05492 报告的 RICL-Random（同上，均匀随机检索） | – | 26.0% | – |

- 按 2610.05492 的设定（共享检索库、不插值，只保留 RICL-Image 至少成功一次的任务）：我们这样筛出 19 个任务（他们 25 个），这些任务上的成功率 40.0%，他们报告的也是 40.0%（95% CI 27.2–54.0）。
- 他们的 RICL-Random 是从共享库里均匀随机取（多数是别的任务的示范），26.0%，比 RICL-Image 低 14 个点（p = 0.0004）。同设定下我们的共享库随机检索在这 19 个任务上是 35.3%，只低 4.7 个点，配对比较 24 / 21（p = 0.77），在线检索只有 2.1% 的帧来自本任务。所以 RICL-Image 比随机检索好这一点没有复现出来：我们的 RICL 基本不看检索到的是什么，和离线探针的结论一致。
- 但同一批任务上，没有做 RICL 训练的 pi0_fast_libero 更好（24.9% 对 15.5%，配对 McNemar p = 2.2e-8）。2610.05492 没有报告这个基线。
- RICL 的几个检索设定之间差别都不显著：共享库对任务库不插值 20 / 23（p = 0.76），对随机检索 25 / 19（p = 0.45）；插值开关 5 / 4（p = 1）。
  共享库时在线检索只有 24.9% 的帧来自本任务。2610.05492 也发现随机检索有不低的成功率。
- RICL 更好的任务有 8 个（如 35 open the microwave 2 vs 0），更差的有 14 个（如 20 turn on the stove 1 vs 10，24 put the black bowl in the bottom drawer 2 vs 9），两者都 0/10 的有 23 个。
- RICL 在自己的 priming 任务上没有问题：任务 2、9、10 闭环 15/15。所以问题是迁移：只用 20 个任务做 RICL 训练后，模型丢掉了 pi0_fast_libero 原有的一部分泛化能力，20 条新任务示范的上下文补不回来。
- 检索：任务库时在线检索 100% 来自本任务，但查询离示范帧越来越远（归一化距离中位数 0.97，d_max 按训练集算），插值权重平均只有 0.0009，所以插值基本不起作用。
- 离线指标（任务内留一法，前 5 步动作 MAE，10 个任务）：pi0_fast_libero 0.119，RICL 2000 步 0.121、5000 步 0.117，直接复制最近邻示范的动作 0.111。离线误差分不出差别，闭环成功率才看得出来。

原始结果：`outputs/eval/ricl_run1_*`、`outputs/eval/pi0_fast_libero`。

### π0.5 ICL 的调整

根据上面的结论，π0.5-RICL 的主配置 `pi05_libero_ricl_mix` 在 priming 数据里加入 pi05_libero 原本训练过的 40 个 LIBERO spatial/object/goal/10 任务（每个 20 条，`libero_icl/convert_lerobot.py`，任务号 100–139），即 60 个任务、189581 帧，其余配方不变。和 RICL 完全同数据的 20 任务配置 `pi05_libero_ricl` 也保留着（`scripts/remote_jobs.sh` 会在第二台机器上训它）。

### π0.5-RICL v1（`pi05_libero_ricl_mix`，同样 49 个任务、每任务 10 次）

| 方法 | 49 个任务 | 对 pi05_libero 的 McNemar（只 ICL 成功 / 只基线成功 / p） |
| --- | --- | --- |
| pi05_libero（不检索） | 177/490 = 36.1% | |
| π0.5-RICL，任务库 kNN | 178/490 = 36.3% | 22 / 21 / 1.0 |
| π0.5-RICL，任务库随机检索 | 187/490 = 38.2% | 30 / 20 / 0.20 |
| π0.5-RICL，共享检索库 | 167/490 = 34.1% | 21 / 31 / 0.21 |
| π0.5-RICL，任务库 kNN + 推理时插值 | 176/490 = 35.9% | – |

- π0.5-RICL 比 RICL-π0-FAST 高 20 个点（36.3% 对 16.3%），也没有像 RICL 那样比自己的基线差：加入 40 个原任务的 priming 避免了遗忘。
- 但它基本不用上下文：kNN 对随机检索 17 / 26（p = 0.22），对共享库 25 / 14（p = 0.11，共享库时只有 28.7% 的检索帧来自本任务），插值权重平均 0.005，开关插值 15 / 13（p = 0.85）。
  有提升的任务（如 44 turn on the stove 1 → 9，41 put the frying pan on top of the cabinet 0 → 3）随机检索时也有，来自 priming 数据本身，不是来自上下文。
- 和 VICTR（arXiv:2611.08698，附录 Table III，LIBERO-100 的 30 个未见任务）的结论一致：他们 π0.5 上 RICL（k=4，不插值）37.3%，π0.5 基线 37.8%；插值降到 26.6%；k=1 时 RICL 41.2%。

原始结果：`outputs/eval/pi05_libero`、`outputs/eval/pi05_ricl_mix_run1_*`。完整报告（图、视频）：`report/REPORT.md`、`report/index.html`。

### 离线上下文探针（49 个评测任务，示范 0 每 20 步一帧当查询，前 5 步动作的平均绝对误差）

| 策略 | kNN 上下文（本任务其余 19 条示范） | 本任务随机帧 | 相邻任务号的示范（kNN） |
| --- | --- | --- | --- |
| pi05_libero（无上下文） | 0.1187 | | |
| π0.5-RICL v1 | 0.1173 | 0.1178 | 0.1162 |
| pi0_fast_libero（无上下文） | 0.1442 | | |
| RICL-π0-FAST（不插值） | 0.1375 | 0.1370 | 0.1375 |
| RICL-π0-FAST + EMA（不插值，EMA 权重） | 0.1413 | 0.1421 | 0.1389 |
| kNN 动作复制（无模型） | **0.1054** | 0.2946 | 0.2462 |
| π0.5-ICL v2，训练 1000 步 | 0.1128 | 0.1230 | 0.1209 |
| π0.5-ICL v2，最终（10k 步） | 0.1159 | 0.1183 | 0.1167 |
| π0.5-ICL v3，5000 步，带指令 | 0.1181 | 0.1214 | 0.1228 |
| π0.5-ICL v3，5000 步，不带指令 | 0.1191 | 0.1241 | 0.1268 |
| π0.5-ICL v3，最终（10k 步），带指令 | 0.1185 | 0.1208 | 0.1221 |
| π0.5-ICL v3，最终（10k 步），不带指令 | 0.1203 | 0.1233 | 0.1254 |
| π0.5-ICL v3 + EMA，5000 步，带指令（EMA 权重 / 同一次训练的原始权重） | 0.1151 / 0.1159 | 0.1198 / 0.1202 | 0.1217 / 0.1221 |
| π0.5-ICL v3 + EMA，5000 步，不带指令（EMA / 原始） | 0.1181 / 0.1190 | 0.1235 / 0.1239 | 0.1266 / 0.1266 |
| π0.5-ICL v3 + EMA，最终，带指令（EMA / 原始） | 0.1158 / 0.1163 | 0.1203 / 0.1199 | 0.1207 / 0.1210 |
| π0.5-ICL v3 + EMA，最终，不带指令（EMA / 原始） | 0.1185 / 0.1199 | 0.1226 / 0.1233 | 0.1238 / 0.1241 |
| π0.5-ICL v3 + EMA 学习率不衰减，5000 步，带指令（EMA / 原始） | 0.1116 / 0.1113 | 0.1202 / 0.1193 | 0.1203 / 0.1190 |
| π0.5-ICL v3 + EMA 学习率不衰减，5000 步，不带指令（EMA / 原始） | 0.1150 / 0.1146 | 0.1228 / 0.1231 | 0.1252 / 0.1238 |
| π0.5-ICL v3 + EMA 学习率不衰减，最终，带指令（EMA / 原始） | 0.1111 / 0.1115 | 0.1188 / 0.1211 | 0.1202 / 0.1221 |
| π0.5-ICL v3 + EMA 学习率不衰减，最终，不带指令（EMA / 原始） | 0.1131 / 0.1141 | 0.1217 / 0.1251 | 0.1227 / 0.1259 |

- 两个 ICL 模型的误差和上下文无关：换成随机帧或别的任务的示范，误差变化不超过 0.0011，逐任务符号检验 p ≥ 0.39。
- 检索到的动作本身有用：直接复制最近示范帧的动作块，误差 0.105，比两个模型都低，49 个任务里 49 个比随机帧低、45 个比别的任务低。
- 所以 v1 和 RICL 在没见过的任务上都没在读上下文，示范里有用的信息没被用上。这是 v2 要解决的问题。
- v2 训练 1000 步时已经在用上下文：kNN 上下文比随机帧低 0.010（49 个任务里 39 个更低，p = 3.9e-5），比别的任务的示范低 0.008（38 个，p = 1.4e-4）。
- 训到最终 checkpoint 后这种依赖基本消失：kNN 比随机帧只低 0.0024（27/49 个任务更低，p = 0.57），比别的任务的示范低 0.0008（27/49，p = 0.57）。
- v3（指令 dropout）的依赖保留到了训练结束：带指令时 kNN 比随机帧低 0.0023（34/49，p = 0.009），比别的任务的示范低 0.0036（33/49，p = 0.021）；不带指令时比别的任务的示范低 0.0050（39/49，p = 3.8e-5）。差距仍然很小：kNN 复制在 kNN 和随机帧之间差 0.19。
- 学习率不衰减（v3 + EMA 恒定 2.5e-5）时依赖大得多，也不随训练变小：最终 checkpoint 带指令时 kNN 比随机帧低 0.0077（EMA 权重，42/49，p = 3.6e-7）和 0.0096（原始权重，40/49），kNN 上下文的误差 0.111 是所有模型里最低的（无模型的 kNN 复制是 0.105）。
- RICL 和 pi0_fast_libero 的 FAST 解码各有 3–7 帧失败（openpi 返回全零动作），计入了误差。

原始结果：`outputs/offline_eval/probe/*.json`。

### kNN 动作复制（无模型，闭环，同样 49 个任务、每任务 10 次）

| 方法 | 49 个任务 | 至少成功一次的任务 |
| --- | --- | --- |
| kNN 动作复制，任务库 | **304/490 = 62.0%** | 49 |
| pi05_libero | 177/490 = 36.1% | 24 |
| π0.5-RICL v1，任务库 | 178/490 = 36.3% | 25 |
| RICL-π0-FAST，任务库，带插值 | 80/490 = 16.3% | 22 |

- 只执行最近示范帧后面的动作块，就比所有模型都好：对 pi05_libero，只有复制成功 192 次，只有 pi05_libero 成功 65 次（p = 1e-15）；在 pi05_libero 0/10 的 25 个任务上，复制成功 149/250 次。
- 评测初始状态（benchmark 的 init states 0–9）和示范的初始状态不同，但 LIBERO-90 同一任务的物体摆放变化很小，所以示范的相对动作搬过来常常能用。
- 两者互补：任一成功的 (任务, 初始状态) 占 75.3%。pi05_libero 更好的 13 个任务（如 24、46、50、61、68）主要是它训练时见过的动作类型：拿起东西放进篮子或托盘、把杯子放到盘子上。
- 这说明在这个协议下，上下文里的示范足以完成大部分新任务；RICL 和 v1 没有用上它。v2 是否接近或超过 62%，是检验它真的做到 in-context learning 的标准。
- 共享检索库时复制只有 106/490 = 21.6%：同一场景里有多个任务，DINOv2 按画面检索，只有 19.5% 的检索帧来自本任务，照抄的是别的任务的动作。示范必须来自要做的任务（RICL 原设定的任务库）。

原始结果：`outputs/eval/knn_copy_task`、`outputs/eval/knn_copy_shared`。

### π0.5-ICL v2 闭环（`pi05_libero_ricl_mix_ac` 最终 checkpoint，同样 49 个任务、每任务 10 次）

| 方法 | 49 个任务 | 至少成功一次的任务 | 对 pi05_libero 的 McNemar（只该方法成功 / 只基线成功 / p） |
| --- | --- | --- | --- |
| pi05_libero | 177/490 = 36.1% | 24 | |
| π0.5-RICL v1，任务库 kNN | 178/490 = 36.3% | 25 | 22 / 21 / 1.0 |
| π0.5-ICL v2，任务库 kNN | 187/490 = 38.2% | 26 | 32 / 22 / 0.22 |
| π0.5-ICL v2，任务库随机检索 | 177/490 = 36.1% | 23 | 22 / 22 / 1.0 |
| kNN 动作复制，任务库 | 304/490 = 62.0% | 49 | 192 / 65 / 1e-15 |

- v2 离 62% 的标准很远：和 kNN 复制比，只有 v2 成功 70 次，只有复制成功 187 次（p = 1.8e-13）。在 pi05_libero 0/10 的 25 个任务上，v2 成功 7/250 次（3 个任务），复制成功 149/250 次。
- kNN 对随机检索 25 / 15（p = 0.15），对 v1 的 kNN 25 / 16（p = 0.21），都不显著。这和离线探针一致：最终 checkpoint 基本不看上下文。
- 提升最大的任务（44 turn on the stove 1 → 7，41 put the frying pan on top of the cabinet 0 → 3）在随机检索时也有（7、2），v1 上也一样（9、3），所以来自 priming 数据，不是来自示范。
- 结论：v2 没有做到 in-context learning。动作上下文这条通路能用（训练 1000 步时探针能看出依赖），但 priming 任务只看指令就能做对，训练越久模型越不用示范。v3（指令 dropout）检验的就是这一点。

原始结果：`outputs/eval/pi05_ricl_mix_ac_run1_task`、`outputs/eval/pi05_ricl_mix_ac_run1_task_random`。

### π0.5-ICL v3 闭环（`pi05_libero_ricl_mix_ac_pd` 最终 checkpoint，v2 + 指令 dropout 0.5，同样 49 个任务、每任务 10 次）

| 方法 | 49 个任务 | 至少成功一次的任务 | 对 pi05_libero 的 McNemar（只该方法成功 / 只基线成功 / p） |
| --- | --- | --- | --- |
| pi05_libero（带指令，不检索） | 177/490 = 36.1% | 24 | |
| π0.5-ICL v2，任务库 kNN | 187/490 = 38.2% | 26 | 32 / 22 / 0.22 |
| π0.5-ICL v3，任务库 kNN，带指令 | 193/490 = 39.4% | 24 | 38 / 22 / 0.052 |
| π0.5-ICL v3，任务库随机检索，带指令 | 186/490 = 38.0% | 24 | 30 / 21 / 0.26 |
| π0.5-ICL v3，任务库 kNN，不带指令（只给示范） | 140/490 = 28.6% | 20 | 19 / 56 / 2.2e-5 |
| kNN 动作复制，任务库 | 304/490 = 62.0% | 49 | 192 / 65 / 1e-15 |

- v3 也远低于 62%：带指令时和 kNN 复制比，只有 v3 成功 67 次，只有复制成功 178 次。在 pi05_libero 0/10 的 25 个任务上，v3 带指令成功 1/250 次，不带指令 0/250，随机检索 0/250，复制 149/250。
- 带指令时，kNN 对随机检索 22 / 15（p = 0.32），对 v2 的 kNN 31 / 25（p = 0.50），都不显著。
- 不带指令时，示范确实提供了任务信息。49 个任务里有 48 个所在的场景不止一个评测任务，只看画面分不出要做哪个，但 v3 只靠示范就能在同一场景的不同任务上成功：LIVING_ROOM_SCENE1 的 46（alphabet soup 放进篮子）和 47（cream cheese 放进篮子）都是 10/10；LIVING_ROOM_SCENE5 的 67（白杯子放左盘）10/10、68（黄白杯子放右盘）9/10；KITCHEN_SCENE4 的 22（关下面的抽屉）和 24（黑碗放进下面的抽屉）都是 10/10。
- 但这只发生在 pi05_libero 本来就会做的任务上：不带指令时成功过的 20 个任务，pi05_libero 带指令都至少成功过一次。也有会做的任务在不带指令时完全失败（v3 带指令 → 不带指令：30 put the black bowl on the plate 10 → 0，55 alphabet soup 放进托盘 8 → 0，60 7 → 0）。
- 结论：指令 dropout 让模型学会了从示范里读出要做哪个任务（在已经会的动作之间选），但没有学会照着示范做新的动作，所以离 kNN 复制还很远。可能的原因是 priming 数据的 60 个任务里，模型需要从示范得到的只有任务身份，动作本身靠权重里已有的能力就够了。

原始结果：`outputs/eval/pi05_ricl_mix_ac_pd_run1_task`、`outputs/eval/pi05_ricl_mix_ac_pd_run1_task_noprompt`、`outputs/eval/pi05_ricl_mix_ac_pd_run1_task_random`，探针 `outputs/offline_eval/probe/pi05_ricl_mix_ac_pd_*.json`（`_5000_` 是 5000 步的 checkpoint；不带指令的随机帧、别的任务两组是在 `scripts/v3_jobs.sh` 之外单独跑的）。

### 训练时的 EMA：π0.5-ICL v3 + EMA 0.999（同样 49 个任务、每任务 10 次）

训练 A 是 v3（无 EMA），训练 B 是 v3 + EMA。两次训练的种子、数据顺序和优化完全相同，B 的原始权重就是另一次无 EMA 的 v3 训练。

| 方法 | 带指令 kNN | 不带指令 kNN | 带指令随机检索 |
| --- | --- | --- | --- |
| pi05_libero（带指令，不检索） | 177/490 = 36.1% | – | – |
| v3，训练 A（无 EMA） | 193/490 = 39.4% | 140/490 = 28.6% | 186/490 = 38.0% |
| v3 + EMA，训练 B，EMA 权重 | 186/490 = 38.0% | 143/490 = 29.2% | 185/490 = 37.8% |
| v3 + EMA，训练 B，原始权重 | 189/490 = 38.6% | 144/490 = 29.4% | – |
| kNN 动作复制 | 304/490 = 62.0% | – | – |

| 配对比较（只前者成功 / 只后者成功 / McNemar p） | 带指令 kNN | 不带指令 kNN |
| --- | --- | --- |
| EMA 权重 对 原始权重（同一次训练 B） | 14 / 17 / 0.72 | 12 / 13 / 1.0 |
| 训练 B 的原始权重 对 训练 A（两次无 EMA 的训练） | 18 / 22 / 0.64 | 15 / 11 / 0.56 |
| EMA 权重 对 训练 A | 16 / 23 / 0.34 | 17 / 14 / 0.72 |

- EMA 对闭环成功率没有可测的影响。同一次训练里，EMA 权重和原始权重的成功次数只差 3 次（带指令）和 1 次（不带指令），没有一个任务差 3 次以上。这比两次无 EMA 训练之间的差别（193 对 189）还小。
- EMA 也没有让模型更会用示范：EMA 权重的 kNN 对随机检索是 18 / 17（p = 1），和 kNN 复制比只有 EMA 成功 66 次、只有复制成功 184 次（p = 4.6e-14）。
- 离线探针上 EMA 的动作误差略低。5000 步时 kNN 上下文的误差，EMA 0.1151，原始权重 0.1159，EMA 在 35/49 个任务上更低（符号检验 p = 0.004）；最终 checkpoint 是 0.1158 对 0.1163（31/49，p = 0.085）。
  对上下文的依赖没有变：最终 checkpoint 随机帧减 kNN 的误差差，EMA 0.0045（35/49，p = 0.004），原始权重 0.0037（32/49，p = 0.044），训练 A 0.0023（34/49，p = 0.009）。两次训练之间的差别比有无 EMA 的差别大。
- 原因是这个配方的学习率在第 3000 步已经降到 2.5e-6（峰值的 1/10），之后 7000 步权重变化很小。EMA 平均的是最后约 1000 步，所以 EMA 权重离原始权重只有 2.4（可训练权重的 L2 距离；原始权重离初始化 38.3，两次训练的原始权重之间 23.7）。
  pi05_libero 自己的配置在 warmup 之后学习率一直是 5e-5（`decay_lr` 等于 `peak_lr`），那里 EMA 是唯一的降噪手段；学习率已经衰减的配方里，EMA 几乎不改变权重。
- 结论：缺少 EMA 不是 v2、v3 用不上示范的原因。学习率不衰减、EMA 真正改变权重时的对照见下一节。

原始结果：`outputs/eval/pi05_ricl_mix_ac_pd_ema_run1_task{,_noprompt,_random}`（EMA 权重）、`outputs/eval/pi05_ricl_mix_ac_pd_ema_raw_run1_task{,_noprompt}`（原始权重），探针 `outputs/offline_eval/probe/pi05_ricl_mix_ac_pd_ema_*.json`（`_raw_` 是原始权重，`_raw_5000_` 那组是在 `scripts/ema_followup.sh` 之外单独跑的）。
checkpoint：`outputs/checkpoints/pi05_libero_ricl_mix_ac_pd_ema/run1/{5000,9999}`（EMA），`run1_raw/{5000,9999}`（导出的原始权重）。

### 学习率不衰减时的 EMA：v3 + EMA，warmup 之后恒定 2.5e-5（同样 49 个任务、每任务 10 次）

训练 C 是 `pi05_libero_ricl_mix_ac_pd_ema_constlr`：和训练 B（v3 + EMA）只差学习率不衰减。C 的原始权重就是“学习率不衰减、无 EMA”的模型。

| 方法 | 带指令 kNN | 不带指令 kNN | 带指令随机检索 |
| --- | --- | --- | --- |
| pi05_libero（带指令，不检索） | 177/490 = 36.1% | – | – |
| v3，训练 A（学习率衰减，无 EMA） | 193/490 = 39.4% | 140/490 = 28.6% | 186/490 = 38.0% |
| v3 + EMA，训练 B，原始权重（学习率衰减） | 189/490 = 38.6% | 144/490 = 29.4% | – |
| v3 + EMA，训练 B，EMA 权重（学习率衰减） | 186/490 = 38.0% | 143/490 = 29.2% | 185/490 = 37.8% |
| 学习率不衰减，训练 C，原始权重 | **201/490 = 41.0%** | 159/490 = 32.4% | – |
| 学习率不衰减 + EMA，训练 C，EMA 权重 | 185/490 = 37.8% | **161/490 = 32.9%** | 177/490 = 36.1% |
| kNN 动作复制 | 304/490 = 62.0% | – | – |

| 配对比较（只前者成功 / 只后者成功 / McNemar p） | 带指令 kNN | 不带指令 kNN |
| --- | --- | --- |
| C 的 EMA 权重 对 C 的原始权重（学习率不衰减时 EMA 的作用） | 15 / 31 / 0.026 | 24 / 22 / 0.88 |
| C 的原始权重 对 训练 A（学习率不衰减的作用，都没有 EMA） | 35 / 27 / 0.37 | 42 / 23 / 0.025 |
| C 的原始权重 对 B 的原始权重（同上，另一次学习率衰减的训练） | 35 / 23 / 0.15 | 37 / 22 / 0.067 |
| C 的 EMA 权重 对 训练 A（恒定学习率 + EMA 对 衰减、无 EMA） | 29 / 37 / 0.39 | 37 / 16 / 0.0055 |
| C 的原始权重 对 pi05_libero | 45 / 21 / 0.0043 | – |

| 可训练权重的 L2 距离 | EMA − 原始权重 | 原始权重 − 初始化 | 最后 1000 步的训练 loss |
| --- | --- | --- | --- |
| 训练 B（学习率衰减），5000 步 / 最终 | 2.6 / 2.4 | 37.3 / 38.3 | 0.0069 |
| 训练 C（学习率不衰减），5000 步 / 最终 | 22.6 / 22.4 | 70.9 / 98.6 | 0.0088 |

- 学习率不衰减时，EMA 确实改变了权重：EMA 离原始权重 22.4，是训练 B 的 9 倍，和两次学习率衰减的训练之间的距离（23.7）差不多。原始权重在后半程还在走（第 5000 步到最终相距 69.1）。
- 但 EMA 权重并不更好。带指令时比同一次训练的原始权重少成功 16 次（185 对 201，p = 0.026）。差 3 次以上的任务都是 EMA 更差：22 close the bottom drawer 7 → 4，41 put the frying pan on top of the cabinet 6 → 2，54 tomato sauce 放进篮子 8 → 3。不带指令时两者一样（161 对 159，p = 0.88）。
  离线探针上也分不出来：kNN 上下文的误差，EMA 0.1111，原始权重 0.1115（EMA 在 28/49 个任务上更低，p = 0.39）。
- 真正有影响的是学习率。同样没有 EMA，学习率不衰减（C 的原始权重）在不带指令时比训练 A 多成功 19 次（159 对 140，p = 0.025），比 B 的原始权重多 15 次（p = 0.067）。
  带指令时 41.0% 是目前最好的 ICL 结果，也是第一个显著好于 pi05_libero 的（45 / 21，p = 0.004），但和训练 A 比不显著（35 / 27，p = 0.37）。
- 探针上，模型对示范的依赖也明显变强。最终 checkpoint 随机帧减 kNN 的误差差：C 的 EMA 0.0077（42/49 个任务 kNN 更低，p = 3.6e-7），C 的原始权重 0.0096（40/49，p = 9.3e-6）；训练 A 是 0.0023，训练 B 是 0.0045 / 0.0037。
  C 在 5000 步和最终差不多（EMA 0.0086 / 0.0077），没有像 v2、v3 那样随训练变小。kNN 上下文的误差 0.111，比 v3 的 0.1185 低（35/49，p = 0.004），离 kNN 复制的 0.105 更近。
- 闭环上，模型还是没用上“检索到的是哪几帧”：C 的 EMA 权重 kNN 对随机检索 35 / 27（p = 0.37）；和 kNN 复制比，只有 C 成功 73 次，只有复制成功 192 次（p = 1.6e-13）。
- 结论：在这几组训练里，训练时的 EMA 不重要。学习率衰减的配方里，EMA 几乎不改变权重（RICL + EMA 也一样，见下一节）；学习率不衰减时，EMA 改变了权重，但闭环不比原始权重好，带指令时更差。比 EMA 影响大的是学习率不衰减：示范的作用变大，只给示范时成功率从 28.6% 升到 32.4%。
  这些都只来自一次训练。两次学习率衰减的训练之间差 4 次成功（193 对 189），带指令时 41.0% 对 39.4% 需要再训一次才能确认。

原始结果：`outputs/eval/pi05_ricl_mix_ac_pd_ema_constlr_run1_task{,_noprompt,_random}`（EMA 权重）、`outputs/eval/pi05_ricl_mix_ac_pd_ema_constlr_raw_run1_task{,_noprompt}`（原始权重），探针 `outputs/offline_eval/probe/pi05_ricl_mix_ac_pd_ema_constlr_*.json`（`_raw_` 是原始权重，`_5000_` 是 5000 步）。
checkpoint：`outputs/checkpoints/pi05_libero_ricl_mix_ac_pd_ema_constlr/run1/{5000,9999}`（EMA），`run1_raw/{5000,9999}`（导出的原始权重）。训练日志 `logs/train/pi05_libero_ricl_mix_ac_pd_ema_constlr_run1.log`，流水线日志 `logs/ema_constlr_jobs_<hostname>.log`。

### RICL + EMA 0.999（`pi0_fast_libero_ricl_ema`，同样 49 个任务、每任务 10 次）

RICL 的配方（学习率到第 3000 步衰减到 2.5e-6）加 EMA 0.999，其余和 RICL run1 相同。

| 方法 | 49 个任务 | RICL-共享库至少成功一次的 19 个任务 |
| --- | --- | --- |
| pi0_fast_libero（不检索，不做 RICL 训练） | 122/490 = 24.9% | 60.5% |
| RICL run1（无 EMA），任务库，带插值 | 80/490 = 16.3% | 38.4% |
| RICL + EMA，任务库，带插值，EMA 权重 | 78/490 = 15.9% | 37.4% |
| RICL + EMA，任务库，带插值，原始权重 | 82/490 = 16.7% | 40.0% |
| RICL run1（无 EMA），共享库，不插值 | 76/490 = 15.5% | 40.0% |
| RICL + EMA，共享库，不插值，EMA 权重 | 75/490 = 15.3% | 36.3% |

- EMA 没有影响，和 π0.5 学习率衰减时（训练 B）一样。同一次训练的 EMA 权重对原始权重 16 / 20（p = 0.62），差 3 次以上的任务只有两个，方向相反（22 close the bottom drawer 4 → 1，44 turn on the stove 4 → 7）。
  原始权重对 RICL run1 是 29 / 27（p = 0.89），共享库 EMA 对 run1 是 17 / 18（p = 1）。三组都还是比 pi0_fast_libero 差（只基线成功 52–59 次，只 RICL 成功 10–15 次，p ≤ 4.6e-7）。
- 权重上，EMA 离原始权重 2.2，原始权重离初始化 37.9，和 RICL run1 相距 33.8。学习率衰减后 EMA 几乎不动权重，和 π0.5 的 2.4 / 38.3 / 23.7 一样。
- 探针（不插值）：kNN 0.1413，随机帧 0.1421，别的任务 0.1389。kNN 只在 29/49 个任务上比随机帧好（p = 0.25），和 RICL run1 一样不看上下文。这次 kNN 那组有 12 帧 FAST 解码失败（run1 是 7 帧），所以平均误差比 run1 的 0.1375 高。
- 这次训练在第 1300 步左右暂停过（GPU 先给学习率不衰减的 π0.5 训练），从第 1000 步的 checkpoint 续训。openpi 的数据加载器续训时从头开始，所以第 1000–2000 步重复了第 0–1000 步的数据。EMA 和原始权重是同一次训练的，比较不受影响。

原始结果：`outputs/eval/ricl_ema_run1_{task,shared}`（EMA 权重）、`outputs/eval/ricl_ema_raw_run1_task`（原始权重），探针 `outputs/offline_eval/probe/ricl_ema_*.json`。
checkpoint：`outputs/checkpoints/pi0_fast_libero_ricl_ema/run1/{5000,9999}`（EMA），`run1_raw/9999`（导出的原始权重）。训练日志 `logs/train/ricl_ema_run1.log`（02:01 开始的那次，暂停前和续训后都在里面），流水线日志 `logs/ema_followup_<hostname>.log`。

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
| 1.7 | 评测：RICL（插值关、共享检索库、任务库随机检索、5000 步） | 完成 |
| 1.8 | 评测：RICL 共享库随机检索（2610.05492 的 RICL-Random） | 完成（14.9%，19 个任务上 35.3%，对共享库 kNN 的 40.0% p = 0.77） |
| 2.1 | π0.5-RICL 模型、数据、训练、推理代码 | 完成 |
| 2.2 | π0.5-RICL-mix 训练 10k 步（2.4 s/步，loss 0.088 → 0.006） | 完成 |
| 2.3 | 评测：pi05_libero、π0.5-RICL-mix（任务库、随机检索、共享库、插值） | 完成 |
| 2.4 | 离线上下文探针（π0.5-RICL、RICL、kNN 动作复制、两个基线） | 完成 |
| 2.5 | kNN 动作复制闭环评测（任务库、共享库） | 完成 |
| 2.6 | π0.5-ICL v2（动作上下文）代码 + 训练 10k 步 | 完成（loss 0.086 → 0.006，`outputs/checkpoints/pi05_libero_ricl_mix_ac/run1/9999`） |
| 2.7 | 评测：v2 任务库 kNN、随机检索；v2 离线探针 | 完成（kNN 38.2%，随机检索 36.1%，远低于 kNN 复制的 62.0%） |
| 2.8 | π0.5-ICL v3（v2 + 指令 dropout）代码 + 训练 10k 步 | 完成（2026-11-25 19:51 → 11-26 03:03，2.5 s/步，loss 0.091 → 0.0065，`outputs/checkpoints/pi05_libero_ricl_mix_ac_pd/run1/9999`；和 16 个评测进程同时跑时约 30 s/步，所以排在 v2 闭环评测之后） |
| 2.9 | 评测：v3 带指令 / 不带指令 kNN、随机检索；v3 离线探针 | 完成（带指令 39.4%，随机检索 38.0%，不带指令 28.6%） |
| 2.10 | 训练时的 EMA：只对可训练权重做的 EMA、原始权重导出；v3 + EMA 0.999 训练 10k 步 | 完成（2026-11-26 13:57 → 21:06，2.5 s/步，loss 0.091 → 0.0063） |
| 2.11 | 评测：v3 + EMA 的 EMA 权重（带指令 / 不带指令 kNN、随机检索）和原始权重（带指令 / 不带指令 kNN）；探针 | 完成（EMA 38.0% / 29.2% / 37.8%，原始 38.6% / 29.4%，同一次训练配对 p = 0.72 / 1.0） |
| 1.9 | RICL + EMA 0.999（`pi0_fast_libero_ricl_ema`）训练 10k 步，任务库 / 共享库评测，原始权重对照 | 完成（11-27 00:22 首次开始；02:01 修了 RICL checkpoint 不存原始权重的问题后重训；03:40 在第 1300 步左右暂停，13:58 从第 1000 步续训，11-28 01:09 训完，4.5 s/步。任务库 EMA 15.9%、原始 16.7%（p = 0.62），共享库 15.3%） |
| 2.12 | 学习率不衰减的 v3 + EMA（`pi05_libero_ricl_mix_ac_pd_ema_constlr`，warmup 之后恒定 2.5e-5）训练 10k 步 | 完成（11-27 03:41 → 10:49，2.5 s/步，最后 1000 步 loss 0.0088，v3 是 0.0069） |
| 2.13 | 评测：2.12 的 EMA 权重（带指令 / 不带指令 kNN、随机检索）和原始权重（带指令 / 不带指令 kNN）；5000、9999 步的探针 | 完成（EMA 37.8% / 32.9% / 36.1%，原始 41.0% / 32.4%；EMA 对原始 p = 0.026 / 0.88，不带指令时对 v3 p = 0.0055） |
