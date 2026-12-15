# 任务书：机器 D，人手视频示范 + 独立的示范 SigLIP

给机器 D（t-20261129224425-xl5lq）上的 goal 会话使用，写于 2026-11-29。这是 `GOAL.md` 的一个补充实验：A、B、C 的分工和任务都不变，D 只做本文件里的事。本文件没写到的地方，照同目录的 `GOAL.md` 做。

路径记法同 `GOAL.md`：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$VID=$ZW/video_icl`。

## 0. 目标

`GOAL.md` 里的人手视频模型 `vid_a`、`vid_b` 让示范帧和当前图像共用一个 SigLIP，示范这一路也回传梯度。D 训练两个对照模型，和它们只差一处：示范帧改用一个单独的 SigLIP 编码。这个 SigLIP 和当前图像的 SigLIP 结构相同（So400m/14），从 pi05_base 的 SigLIP 初始化，参与训练。

要回答的问题：
1. **主问题**：只看人手视频、不给指令（h4）时，独立 SigLIP 的成功率是否高于共用 SigLIP？h4 和 h5（换成配对任务的视频）之间的差距是否变大？
2. 模型是否更依赖视频？离线探针里，不给指令时把视频换成配对任务的，预测动作的变化和误差的增加是否比 `vid_a`、`vid_b` 大？
3. 有没有代价？看训练任务门槛、给指令时（h1）的成功率、每步时间和显存。
4. 两种上下文专家初始化下结论是否一致？一种是随机初始化的 `vid_a` 型，一种是用 pi05_base 权重的 `vid_b` 型。
5. 和机器人示范的情况是否一致？qkjhj 上的 `cf_a2_demo_siglip`（CF-A' 加独立示范 SigLIP）相对 CF-A' 有没有开始读示范图像？

**完成标准**：
- 第 9 节里 D 的里程碑全部通过验收。
- `$VID/outputs/report/REPORT_D.md` 逐条回答上面 5 个问题。
- 报告里的每个数字都能追溯到文件：D 和 A、B 的结果在 `$VID/outputs/` 下，`cf_a2_demo_siglip` 的结果在 `$ZW/contextflow_pi05/` 下。

## 1. 背景

**各台机器在做什么**

| 机器 | 主机 | 任务 |
| --- | --- | --- |
| A | t-20261126001512-qkjhj-worker-0 | M1 数据、M2 代码；`vid_a` 种子 42、43；最后的 REPORT.md |
| B | t-20261129233922-d9r42-worker-0 | `vid_b` 种子 42、43 |
| C | t-20261129233914-d5f44-worker-0 | `vid_a_robot`、`vid_b_robot`，种子 42 |
| D | t-20261129224425-xl5lq-worker-0 | 本文件 |

- **A 的卡要晚一些才空出来。** qkjhj 的 8 张卡在跑另一个会话的 `cf_a2_demo_siglip`，预计 11-30 约 02:00 UTC 训完，之后自动评测约半小时。A 的 `vid_a` 要到那以后才开训，所以 `vid_a` 的结果会比 B、D 的晚。
- **A 的 M2 还在做。** 11-29 18:58 UTC 时，A 还在跑 M2 的单元测试，`state/M2_DONE` 还没有写。

**为什么要试独立的示范 SigLIP**
- 共用一个 SigLIP 时，同一套权重既要编码机器人相机拍的当前图像，又要编码头戴视角的人手视频，两种画面差别很大。单独一个 SigLIP 可以只为人手视频调整，不影响当前图像的特征。
- CF-A' 完全不读示范图像：换掉示范图像，预测动作的变化不超过 0.0006。但它有示范的状态和动作序列可以依赖。`cf_a2_demo_siglip` 就是在这个设置下测独立 SigLIP 的作用，代码是 `$ZW/contextflow_pi05/code` 的 commit ce84a63。
- D 的示范里只有视频，一半训练样本还去掉了指令，模型必须读视频才能知道做哪个任务。所以 D 测的是：读人手视频时，专门的编码器有没有帮助。

**代价**
- 多 414.8M 个要训练的参数，以及它们的优化器状态。
- 计算量基本不变。`vid_a`、`vid_b` 的示范帧本来就要过 SigLIP 并回传梯度，D 只是换了一套权重。所以 D 的每步时间应该和 `vid_a`、`vid_b` 接近。
- 参考：`cf_a2_demo_siglip` 在 8 张卡上 1.8–1.9 s/步，每卡 20.5 GB。cf_a2 在 4 张卡上就是 1.8 s/步，因为它的示范帧不回传梯度。

## 2. 规则

- `GOAL.md` 第 2 节的规则全部适用，包括：
  - 示范里只能有人手视频的像素；
  - 留出任务的数据不能进训练；
  - 训练锁；
  - 后台任务用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动；
  - 训练和大规模评测不共用同一张卡。
- **D 只写这些地方**：
  - 代码：`$VID/code_D`（分支 `video_icl_D`），环境脚本 `$VID/env_D.sh`；
  - 执行记录：`$VID/PROGRESS_D.md`，按里程碑写，带 UTC 时间和主机名；
  - 日志：`$VID/logs/D/`；
  - 模型和结果：`$VID/outputs/checkpoints/{vid_a_ds,vid_b_ds}/`、`$VID/outputs/eval/{vid_a_ds,vid_b_ds}/`；
  - 报告：`$VID/outputs/report/` 下文件名带 `_D` 的文件；
  - 标记：`$VID/state/D_DONE`。训练脚本还会自动写锁文件 `state/locks/vid_a_ds_s42.lock`、`state/locks/vid_b_ds_s42.lock`。
- **不要改**：
  - `$VID/code`（A 的共享代码，M2 之后冻结）、`GOAL.md` 和本文件；
  - A、B、C 的 PROGRESS、summary、标记文件、模型和结果，这些只读；
  - `$ZW/contextflow_pi05`、`$ZW/icl`、`$ZW/embodied_icl` 下的任何文件。
- cherry-pick 会把 `cf_a2_demo_siglip` 这个配置也带进 `code_D`。不要用它训练或评测，它属于 qkjhj 上的会话。

## 3. 环境和目录

- **机器**：t-20261129224425-xl5lq-worker-0，8×H20，每张卡 97 GB，挂同一个 vePFS。D-M0 先跑 `hostname` 核对。
- **conda 环境**：同 `GOAL.md`，`$ZW/conda_envs/openpi`，训练用 JAX。
- **环境脚本**：
  - D-M2 之前用 `source $VID/env.sh`（A 建的）。
  - D-M2 之后用 `$VID/env_D.sh`。它照 `$VID/env.sh` 抄，只把 PYTHONPATH 的第一项 `$VID_ROOT/code` 换成 `$VID_ROOT/code_D`。D 的训练、评测、探针都先 source 它，并在 `$VID/code_D` 下启动。
- **卡的分配**：`vid_a_ds` 用 0–3 号卡，`vid_b_ds` 用 4–7 号卡。哪个先训完，就先在它空出来的 4 张卡上评测它。
- **评测时** `MUJOCO_EGL_DEVICE_ID` 要等于 `CUDA_VISIBLE_DEVICES` 里的物理卡号。这是 B 在 M0 时发现的。

## 4. 模型

| 模型 | 对照 | 和对照的唯一区别 | 种子 |
| --- | --- | --- | --- |
| `vid_a_ds` | `vid_a`（A 训） | 示范帧用独立的 SigLIP | 42 |
| `vid_b_ds` | `vid_b`（B 训） | 示范帧用独立的 SigLIP | 42 |

- **其余全部和对照相同**：示范 16 帧、64 个示范 token、图像压缩器、指令 dropout 0.5、上下文专家的初始化和尺寸、当前状态的输入方式、动作专家加 LoRA、训练数据、训练配方。
- **独立示范 SigLIP**（照 ce84a63 的做法）：
  - 新模块 `demo_img`，结构同 `PaliGemma/img`（So400m/14，`scan=True`）；
  - `merge_pretrained` 用 pi05_base 的 `PaliGemma/img` 权重初始化它；
  - 参与训练（`freeze_siglip=False`），示范帧这一路不截断梯度；
  - 当前图像仍然走 `PaliGemma/img`，只从当前图像拿梯度。
- **种子用 42**，分别和 `vid_a` s42、`vid_b` s42 配对。数据这一侧（抽哪条人手视频、哪些样本去掉指令）只由种子决定，所以和对照完全相同。D-M2 要验证这一点。

## 5. 代码（D-M2）

等 `$VID/state/M2_DONE` 出现。等待时可以先读 ce84a63 和 A 的代码，想好怎么合并，但不要在 `$VID/code` 里动任何东西。`M2_DONE` 出现后：

1. 从 A 的 tag 建自己的 worktree：
   ```bash
   git -C $ZW/contextflow_pi05/code worktree add $VID/code_D -b video_icl_D video_icl_m2
   ```
2. 移植 ce84a63：`git -C $VID/code_D cherry-pick ce84a63`，然后解决冲突。冲突主要在 `contextflow/model.py` 的 `embed_demo`，因为 A 在这里加了 `demo_siglip_grad`。合并后的规则：
   - `demo_siglip=True`：示范帧走 `demo_img`，不截断梯度，`demo_siglip_grad` 不起作用；
   - `demo_siglip=False`：和 A 的代码完全一样。
3. 在 `config.py` 里加三个配置：
   - `vid_a_ds`：`vid_a` 的模型配置加上 `demo_siglip=True`。其余字段完全照 `vid_a`，包括数据来源、指令 dropout、存档目录、锁目录和训练配方。
   - `vid_b_ds`：同样照 `vid_b`。
   - `debug_vid_ds`：CPU 上跑测试用的小模型。
4. 新建 `$VID/env_D.sh`，见第 3 节。
5. CPU 单元测试。
   - 原有的测试全部通过：原来的 12 个、A 在 M2 加的视频测试、ce84a63 带来的 demo SigLIP 测试。
   - 新增测试：
     - 真实尺寸的参数统计：两个 SigLIP 各 414.8M，都参与训练；示范 token 仍是 64 个；没有状态和动作压缩器。
     - 只依赖示范 token 的梯度：在 `demo_img` 上不为零，在 `PaliGemma/img` 上严格为零。
     - `merge_pretrained` 之后，`demo_img` 和检查点里的 `PaliGemma/img` 逐个张量相等。
     - 示范被屏蔽时，换掉示范内容，输出完全不变。
     - `debug_vid_ds` 训练 3 步、保存、重新加载都正常。策略在 `--demo human`、`human_mismatch`、`none` 下，以及不给指令时，都能输出动作。
     - 同一种子下，`vid_a_ds` 和 `vid_a`、`vid_b_ds` 和 `vid_b` 的数据完全一样：前 200 个训练样本的任务、示范视频编号、是否去掉指令都相同。
   - 另外检查 `git diff video_icl_m2 video_icl_D`：只能有 demo SigLIP 相关的改动和新配置，`--stat` 贴进 PROGRESS_D.md。
6. 提交，打 tag `video_icl_D_m2`。之后 `code_D` 冻结；再要改，就从这个 tag 另建分支，并写进 PROGRESS_D.md。

评测和探针用 A 在 M2 写的 `contextflow.vid_eval` 和 `contextflow.vid_probe`，用法见这两个文件开头的说明，从 `code_D` 运行。如果 M2 里没有这两个脚本，就照 `GOAL.md` 第 8 节在 `code_D` 里自己写。

## 6. 训练（D-M3、D-M4）

**配方**：同 `GOAL.md` 6.3。
- 20k 步，全局 batch 32，`--fsdp_devices 4`。
- 学习率 cosine：前 1000 步 warmup，峰值 2.5e-5，到第 20k 步降到 2.5e-6。
- AdamW，梯度裁剪 1.0，不用 EMA。
- 每 2000 步存档，最终保留第 10k 步和最后一步。
- 启动前设 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`。
- 命令示例：
  ```bash
  source $VID/env_D.sh; cd $VID/code_D
  CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 setsid nohup \
    python -m contextflow.train --config vid_a_ds --exp_name s42 --seed 42 --fsdp_devices 4 --resume \
    >> $VID/logs/D/train_vid_a_ds_s42.log 2>&1 < /dev/null &
  ```

**和主实验用同一套设置**
- 开训前读 `state/M3_SETTINGS`，以及 `M3_SETTINGS_B`、`M3_SETTINGS_C`（如果有）。`vid_a_ds` 的示范帧数跟 `vid_a` 的实际设置，`vid_b_ds` 跟 `vid_b`。
- 如果主实验退到了"示范这一路截断梯度"（`GOAL.md` 第 7 节第 3 条），D 的 `demo_img` 照样参与训练，这正是 D 要比的东西。报告里写明对照模型用的是哪种设置。
- 如果开训时 `M3_SETTINGS` 还没出现，就按默认设置开训（16 帧）。之后它如果改了帧数：D 还没到第 2000 步，就停掉、按新设置重训；已经过了第 2000 步，就停下来问我。

**显存不够时**
- openpi 的 SigLIP 本来就是 `scan` 加逐层重计算（`remat_policy="nothing_saveable"`，见 `$ZW/icl/openpi/src/openpi/models/siglip.py`），这方面没有再省的余地。
- 所以改成每个模型用 8 张卡（`--fsdp_devices 8`，全局 batch 仍是 32），先训 `vid_a_ds`，再训 `vid_b_ds`。
- 不要为了省显存改帧数、batch 或学习率。

**预计耗时**：按 `cf_a2_demo_siglip` 推算，`vid_a_ds` 在 4 张卡上约 3.5–4 s/步，20k 步约 20–22 小时。`vid_b_ds` 的上下文专家更大，可能要 25–30 小时。以 D-M3 的实测为准。

## 7. 评测（D-M5、D-M6）

全部照 `GOAL.md` 第 8 节，协议见 8.1，统计方法见 8.5。每个模型用最后一步的 checkpoint。
- **留出任务**：8.2 的 h1–h7，S1、S2、O1、O2 各 50 次。
- **训练任务门槛**（8.4）：TS1、TS2、TO1、TO2 上 h1 合计不低于 70%；另外测 h4 和 h6。
- **离线探针**：8.6。
- **中途检查**（8.7）：第 10k 步的 checkpoint，在 TS1、TO1、S1、O1 上测 h4 和 h6，各 10 次。
- 训练结束后，门槛、探针和留出任务评测同时开跑。门槛不过时，留出任务的结果先不用，照 `GOAL.md` 排查。
- 结果放在 `$VID/outputs/eval/<模型>/s42/` 下，例如留出任务放 `held/<条件>/<suite>/task_XX.json`，训练任务放 `train/`，探针是 `probe.json`。

## 8. 报告

**`$VID/outputs/report/summary_D.md`**（写 D_DONE 之前完成）
- 两个模型的全部结果表（第 7 节）。每个结果写"成功次数 / 50"和 Wilson 95% 区间，4 个任务合计另列。
- D 内部的配对检验，用双侧精确 McNemar，按同一任务、同一初始状态配对：h4 对 h5、h4 对 h6、h1 对 h2、h1 对 h3。
- 训练曲线、每步时间、每卡显存、实际用的设置。
- 冒烟测试后对 `demo_img` 的检查：和 pi05_base 的 SigLIP 比，每个张量是否都变了，变化多大。
- 结果文件路径。

**`$VID/outputs/report/REPORT_D.md`**（`A_DONE` 和 `B_DONE` 都出现以后写）
- A、B 的结果目录从 `state/A_DONE`、`state/B_DONE`、`PROGRESS_A.md`、`PROGRESS_B.md` 和 `summary_B.md` 里找。
- **总表**：`vid_a_ds`、`vid_a` s42、`vid_a` s43、`vid_b_ds`、`vid_b` s42、`vid_b` s43 六行；h1–h7 和训练任务门槛，每个任务一列，再加合计。
- **配对检验**：`vid_a_ds` 对 `vid_a` s42、`vid_b_ds` 对 `vid_b` s42，比较 h1、h4、h5、h6。对 s43 的检验也列出来。
  - 解读时要考虑跑与跑之间的波动：同一配置跑两遍，CF-B 是 17/200 对 31/200。D 只有一个种子，所以差距要明显超过这个量级、并且检验显著，才能下结论。
- **探针对比**：不给指令时，`other_task` 相对 `true` 的动作变化和误差增加。D 的两个模型和 `vid_a`、`vid_b` 对比。
- **训练对比**：每步时间、显存、训练曲线。
- **机器人示范的对照**：`cf_a2_demo_siglip` 的结果和 CF-A' 比。CF-A' 的 c1 是 138/200，换掉示范图像时动作变化 0.0003–0.0006。
  - `cf_a2_demo_siglip` 的结果在 `$ZW/contextflow_pi05/PROGRESS.md` 末尾自动追加的那一段，以及 `outputs/eval/cf_a2_demo_siglip_19999/` 和 `outputs/report/demo_probe_cf_a2_demo_siglip.txt`。
  - 写报告时如果还没有这些结果，就写明缺这一项。
- **结论**：逐条回答第 0 节的 5 个问题。
- REPORT_D.md 不修改 A 的 REPORT.md。

## 9. 里程碑和验收

- **D-M0 环境**
  - `hostname` 是 t-20261129224425-xl5lq-worker-0。
  - 8 张卡空闲。
  - 渲染自检：`source $VID/env.sh; cd $VID/code; python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $VID/outputs/report/render_check_D.json`。这个脚本 A 已经提交（commit 73fdea5）。各张卡的结果应该一致，另外三台机器都是俯视 50.26、腕部 63.29。
  - 结果写进 PROGRESS_D.md。
- **D-M2 代码**：`M2_DONE` 已出现；第 5 节的测试全部通过；打好 tag `video_icl_D_m2`。
- **D-M3 冒烟测试**：两个模型并行，用真实尺寸，在 2 个训练任务上训 300 步（例如 `--exp_name smoke --num_train_steps 300 --task_limit 2`，参数以 `train.py` 为准）。
  - loss 明显下降。
  - 记录每步时间和每卡显存，按第 6 节定下设置。
  - `demo_img` 的每个张量都离开了 pi05_base 的初始值；`PaliGemma/img` 也在变。
  - 用冒烟的 checkpoint 完整跑通 1 个闭环 episode，h1、h4 各一次。
- **D-M4 训练**：两个模型都训完 20k 步；第 10k 步做中途检查。
- **D-M5 门槛和探针**：训练任务门槛通过；离线探针完成。
- **D-M6 评测**
  - h1–h7 全部跑完。
  - 逐个核对协议参数：50 次、初始状态 0–49、seed 7、示范和条件对应。
  - 写好 summary_D.md，再写 `state/D_DONE`，内容是时间、主机名和结果目录。
- **D-M7 对比报告**：每 30 分钟查一次，`A_DONE` 和 `B_DONE` 都出现后，按第 8 节写 REPORT_D.md。

## 10. 什么时候停下来问我

- `hostname` 不是 t-20261129224425-xl5lq-worker-0，或者 D-M0 不通过。
- 等了 12 小时还没有 `M2_DONE`。
- 移植 demo SigLIP 时，不改动 `vid_a`、`vid_b` 的训练行为就合不进去。
- 每个模型用 8 张卡仍然显存不够。
- D 过了第 2000 步以后，`M3_SETTINGS` 改了帧数。
- 训练任务门槛低于 70%，排查后找不到原因。
- 锁冲突：别的主机在训同名的模型。
- 要继续就必须用到 `GOAL.md` 第 2 节禁止的输入。
- 写完 D_DONE 后 48 小时，`A_DONE` 或 `B_DONE` 还没出现。

其他决定自己做，写进 PROGRESS_D.md。

## 11. 不在本任务范围内

- 第二个种子。
- 给 C 的机器人视频模型加独立 SigLIP。
- 冻结任何一个 SigLIP 的变体。
- 修改 A、B、C 的模型、代码或报告。
- `GOAL.md` 第 13 节列出的内容。

## 附：机器 D 的 goal 文本

在 t-20261129224425-xl5lq 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 你是机器 D（主机 t-20261129224425-xl5lq）。按 /high_perf_store3/users/fuhu/zero-wam/video_icl/GOAL_D.md 执行 D 的全部工作，没写到的地方照同目录的 GOAL.md：先做 D-M0；等 state/M2_DONE 出现（每 10 分钟查一次）后做 D-M2，在自己的 worktree video_icl/code_D 里给人手视频模型加上独立的示范 SigLIP，测试通过后打 tag video_icl_D_m2；训练并评测 vid_a_ds 和 vid_b_ds 的种子 42（D-M3 到 D-M6），写好 summary_D.md 后写 state/D_DONE；等 state/A_DONE 和 state/B_DONE 都出现后完成 D-M7 的 REPORT_D.md。完成标准：GOAL_D.md 第 9 节里 D 的里程碑全部通过验收，REPORT_D.md 逐条回答第 0 节的 5 个问题，每个数字都能追溯到文件。执行记录只写 video_icl/PROGRESS_D.md，不要改 video_icl/code，也不要改别的机器的文件。遇到第 10 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
