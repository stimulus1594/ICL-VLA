# 任务书：B 线起步——LIBERO-Latent 是否成立、LIBERO 上独立重试的提升空间、多次尝试的工具

给 t-20261126001512-qkjhj 上的 goal 会话使用，写于 2026-12-02。只做评测和写代码，不训练模型。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LL=$ZW/libero_latent`（本任务的目录）。

## 0. 目标

论文的 B 部分要证明：同一场景里多次尝试时，带历史的策略比"同一模型、同样次数、不带历史的独立重试"成功得更多。计划见 `$ZW/embodied_icl/ICML2027_PLAN.md`：
- 理论：第 5.3、5.4 节；
- 数据构造：第 6.4.2 节；
- 实验：第 7.2 节的 E0.4、第 7.7 节的 E5.0；
- 工程：第 8 节的 D4、D5、D11。

主实验之前要先确认三件事，都只用现成的 B0 就能做，不需要训练：

1. **LIBERO-Latent 成立吗？**（E5.0）
   - L1（隐藏目标）：B0 拿到真实指令时，每个候选目标的成功率是否都 ≥ 85%？指令换成空字符串时，B0 选中各候选目标的比例是多少？理想情况下，不看历史就无法知道隐藏的是哪一个，平均下来成功率接近 1/N。
   - L2（动作坐标系旋转）：B0 的成功率怎样随旋转角 |θ| 下降？哪个角度范围让它降到 30–50%？补偿旋转后的专家能否 ≥ 85%？
2. **普通任务上，独立重试有多大提升空间？**（E0.4）B0 在同一初始状态独立试 4 次，要报告：
   - 每次单独的成功率、4 次内累计成功率、前面都失败时这一次的成功率；
   - Beta-二项拟合；
   - 总失败、时成时败、总成功的场景各有多少；
   - 同一场景的失败轨迹是否相近。

   同时选出 10 个"时成时败"的任务，留给以后的 E7。
3. **工具可靠吗？** 多次尝试运行器的第 1 次尝试要和标准评测逐个初始状态一致；统计脚本要能复现 RoboTwin 上已有的全部数字。

**完成标准**：
- 第 6 节的里程碑全部通过验收。
- `$LL/outputs/report/REPORT.md` 逐条回答上面 3 个问题。
- 每个数字都能追溯到 `$LL/outputs/` 下的文件。

## 1. 背景

- **B0**：
  - π0.5 用 36 个训练任务（LIBERO-Spatial 8 个、Object 8 个、Goal 全部 10 个、LIBERO-10 全部 10 个）带指令训练 30k 步。
  - checkpoint 在 `$ZW/contextflow_pi05/outputs/checkpoints/b0/run/29999`，配置 `b0`。
  - 训练任务上约 95%；4 个留出任务（S1、S2、O1、O2）上 20/200。
  - 用 `--policy contextflow --config b0` 评测，参照 `$ZW/contextflow_pi05/logs/eval_b1_paper.sh`。
- **评测协议**（和 layout_test 相同）：
  - 50 个官方初始状态，env seed 7，10 步等待，每 5 步重新规划；
  - 最大步数：Spatial 220、Object 280、Goal 300、LIBERO-10 520、LIBERO-90 400；
  - 全部任务用纹理颜色修正（`$ZW/embodied_icl/eicl/cf_colorspace_eval.py` 的补丁）。
- **RoboTwin 上的参考数字**（Zero-WAM 官方模型，80 个场景 × 4 次独立尝试，数据在 `$ZW/outputs/dpt_probe/run1/<任务>/scenes.jsonl` 和 `summary.json`）：
  - 每次单独的成功率 27、27、25、20（/80）；
  - 累计 33.8%、48.8%、57.5%、60.0%；
  - 前面都失败时这一次的成功率 22.6%（12/53）、17.1%（7/41）、5.9%（2/34）；
  - 最大似然拟合 Beta(0.72, 1.62)，预测 4 次累计 60.8%；所有场景成功率都相同（30.9%）时应为 77.3%；
  - 32 个场景总失败、43 个时成时败、5 个总成功；
  - 同场景和跨场景失败轨迹的距离之比，8 个任务里 7 个在 0.35–0.70。

  `$ZW/paper_icml2027/scripts/make_figures.py` 的 `retry_figure` 已经实现了大部分计算，可以参照。
- **L1 的任务组**：LIBERO-Goal 的 10 个任务共用一个场景。

  | 组 | 候选目标（LIBERO-Goal 任务） | N | 以后的用途 |
  | --- | --- | --- | --- |
  | `bowl` | put the bowl on the stove / put the bowl on top of the cabinet / put the bowl on the plate | 3 | 训练和测试 |
  | `switch` | turn on the stove / open the middle drawer of the cabinet | 2 | 训练和测试 |
  | `wine` | put the wine bottle on top of the cabinet / put the wine bottle on the rack | 2 | 只测试 |

  各任务的成功条件是它 BDDL 文件里的 goal 谓词。任务编号和谓词一律从 LIBERO 的 benchmark 和 BDDL 文件里查，不要凭记忆写。
- **L2**：每个场景一个固定角度 θ。执行时，动作的平移部分（前 3 维）变成 R_z(θ)·Δp，旋转部分和夹爪不变。补偿旋转的专家输出 R_z(−θ)·a_B0。

## 2. 规则

- 不训练、不微调任何模型。
- **只读**：`$ZW/contextflow_pi05`、`$ZW/layout_test`、`$ZW/demo_swap`、`$ZW/relayout`、`$ZW/video_icl`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/cf_official`、`$ZW/paper_icml2027`、`$ZW/outputs`、`$ZW/Zero-WAM`、`/high_perf_store3/users/fuhu/shared`。需要代码时用 `git clone` 到 `$LL` 下，不用 `git worktree`（它会往原仓库写元数据）。
- 不改模型代码。新功能写成 `$LL/lib/` 下的外挂模块，做法和 `layout_test/lib/layout_eval.py` 一样：先打补丁，再调用原来的评测代码。`$LL` 本身 `git init` 成仓库，跟踪 `lib/`、`scripts/`、`tests/` 和环境脚本。
- git 命令一律用绝对路径。后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。运行时设 `PYTHONDONTWRITEBYTECODE=1`。缓存和临时文件放 `$LL/.cache/`。
- 执行记录只写 `$LL/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：t-20261126001512-qkjhj，8×H20。M0 记下 `hostname`；检查 8 张卡空闲（每张显存占用低于 4 GB，没有别的计算进程）；每张卡同时起 4 个渲染进程，画面要和以前的自检值一致（俯视标准差 50.26、腕部 63.29），可以只读地照 `$ZW/demo_swap/scripts/m0_egl.sh` 做。
- **代码**：
  ```bash
  git clone /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code /high_perf_store3/users/fuhu/zero-wam/libero_latent/code_cf
  git -C /high_perf_store3/users/fuhu/zero-wam/libero_latent/code_cf checkout --detach demo_swap_m1
  ```
- **环境脚本**：`$LL/env.sh`，照 `$ZW/layout_test/env_cf.sh` 抄。PYTHONPATH 第一项换成 `$LL/code_cf`，末尾加 `$LL/lib` 和 `$ZW/embodied_icl`。
- **目录**：`$LL/GOAL.md`（本文件）、`$LL/PROGRESS.md`、`$LL/lib/`、`$LL/scripts/`、`$LL/tests/`、`$LL/logs/`、`$LL/outputs/{eval,report}/`。
- **GPU 和渲染**：`MUJOCO_EGL_DEVICE_ID` 设成和 `CUDA_VISIBLE_DEVICES` 相同的卡号；每个进程设 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`；每卡最多 3 个进程。

## 4. 代码（M1）

### 4.1 多次尝试运行器（`$LL/lib/multi_attempt.py`，D5）

- 同一初始状态做 K 次尝试，每次都 `reset` 加 `set_init_state` 回到同一状态，env seed 不变。
- **第 1 次尝试必须和标准评测逐次相同**：50 个初始状态按顺序跑，策略的随机数和 `libero_icl.eval_libero` 一样，不重新设种子。
- **第 2 次起每次换一个采样噪声**：每次尝试开始前，把策略的随机数种子设成由（任务，初始状态，尝试编号）确定的值，在 PROGRESS.md 里写明公式。

  LIBERO 评测是确定的，不换噪声的话，后面几次只是第 1 次的重复。
- **每次尝试记录**：
  - 成功与否、步数、第一次合夹爪时的末端位置；
  - 末端位置的整条轨迹，用来算失败路径；
  - 可选（`--save_states`）：每步的仿真状态，存成压缩的 npz，以后做仿真纠正要用；
  - L1 下每个候选目标第一次满足的步数。
- **留出以后要用的接口**（这次不用，只要写好、能测）：
  - 历史输入：策略可以拿到前几次尝试的记录；
  - 共享首次尝试：从同一个第 1 次尝试分出"带历史"和"不带历史"两个分支；
  - 提前结束：外部判断"卡住"时结束这次尝试。
- **结果文件**：`$LL/outputs/eval/<实验>/<条件>/<suite>/task_XX.json`，每个初始状态一行，下面是 K 次尝试的记录。写明 checkpoint、种子公式、颜色修正和 `$LL` 仓库的 git 版本。

### 4.2 LIBERO-Latent（`$LL/lib/latent.py`，D4）

- **L1**：
  - 在一个组的场景里，每一步对组内每个候选目标都判断一次 goal 谓词，用 `env.env._eval_predicate`，写法参照 `libero_icl.eval_libero` 的 `OTHER_TASK`。
  - 指令可以是某个候选的真实指令，也可以是空字符串。
  - 判成功的规则：
    - 给真实指令时，只按这个候选的谓词判成功，和标准评测一样；
    - 给空指令时，任何一个候选谓词先满足，这次尝试就结束，并记下选中的是哪一个；
    - 以后做 B 的主实验时，只有隐藏的那个候选算成功，满足别的候选算"完成了但选错"，同样结束这次尝试。
  - 每组的场景统一用组内第一个任务的 50 个初始状态，所有候选在同一批场景上比较。隐藏目标的分配写成可配置的，默认是初始状态编号对 N 取余。
- **L2**：给环境的 `step` 包一层，动作的平移部分乘 R_z(θ)。θ 按场景固定：
  - 用 `--theta <度数>` 指定绝对值；
  - 偶数号初始状态用 +θ，奇数号用 −θ；
  - 补偿模式（`--compensate 1`）先把策略输出的平移部分乘 R_z(−θ) 再交给环境，执行的动作就和原来一样。
- 两个包装都要能和 4.1 的运行器一起用。

### 4.3 多次尝试的统计（`$LL/lib/retry_stats.py`，D11）

- 每次单独的成功率；K 次内累计成功率，带按场景 bootstrap 的 95% 区间；前面都失败时这一次的成功率，带 Wilson 区间。
- Beta-二项最大似然拟合，以及它预测的累计和条件曲线；所有场景成功率都相同时的预测。
- 场景分类：总失败、时成时败、总成功。
- 同场景和跨场景失败轨迹的距离之比，定义照 RoboTwin 的 `summary.json`（`failure_path_dist_same_scene_m`、`failure_path_dist_other_scene_m`、`failure_consistency_ratio`）。先在 `$ZW/Zero-WAM/evaluation/robotwin/` 下找到生成它的代码，照它的定义实现。
- 两个分支"K 次内是否成功"的配对 McNemar 检验，按场景配对。

### 4.4 测试

- **CPU 单元测试**（`$LL/tests/`）：
  - 用 `$ZW/outputs/dpt_probe/run1/*/scenes.jsonl` 复现第 1 节列出的全部 RoboTwin 数字；
  - R_z(θ) 再乘 R_z(−θ) 等于单位阵；补偿模式下执行的动作和原动作逐位相同（允许 1e-6 的浮点误差）；
  - L1 的候选谓词从 BDDL 正确解析出来。
- **GPU 冒烟测试**：
  - B0 在 O2 上，前 5 个初始状态，K = 2：第 1 次尝试和 `$ZW/relayout/outputs/eval/b0h/none/libero_object/task_05.json`（B0 在留出任务上的标准评测，颜色修正，同样协议）逐次相同；第 2 次和第 1 次不完全相同；
  - L1 `bowl` 组空指令跑 2 次，确认记录了选中的候选；
  - L2 θ = 45° 和补偿模式各跑 1 次。
- 通过后提交，打 tag `latent_m1`。

## 5. 评测

### 5.1 E5.0（M2）：LIBERO-Latent 是否成立

| 部分 | 条件 | 规模 |
| --- | --- | --- |
| L1 专家 | 每个候选目标给真实指令，在本组的 50 个场景上各跑 1 次 | 7 个格子 |
| L1 不带历史 | 每组给空指令，在本组的 50 个场景上各跑 1 次，记下选中的候选 | 3 个格子 |
| L2 曲线 | θ ∈ {0, 15, 30, 45, 60, 90}°，6 个任务（见下） | 36 个格子 |
| L2 补偿专家 | θ = 45° 和 90°，补偿模式，同样 6 个任务 | 12 个格子 |

- L2 的 6 个任务：TS1（libero_spatial 6）、TS2（libero_spatial 4）、TO1（libero_object 9）、TO2（libero_object 4），以及 LIBERO-Goal 的 put the bowl on the plate、turn on the stove。
- 每格 50 次，合计 58 个格子。

### 5.2 E0.4（M3）：普通任务上的提升空间

- **先筛**：
  - LIBERO-90 的第 0、3、6、…、87 号任务，共 30 个；每个用初始状态 0–9，各跑 1 次，共 300 次。
  - 选出成功率在 20%–80% 之间的任务。超过 10 个时取最接近 50% 的 10 个；不到 10 个时，用最接近 50% 的补足，在报告里写明。
- **再跑**：
  - 选出的 10 个任务，初始状态 0–29，K = 4，共 1,200 次；
  - 4 个留出任务（S1、S2、O1、O2），初始状态 0–49，K = 4，共 800 次；
  - 都带 `--save_states`。
- **附带核对**：留出任务第 1 次尝试的结果，应和 relayout 已有的 B0 标准评测（`$ZW/relayout/outputs/eval/b0h/none/`，S1 9、S2 14、O1 0、O2 4，/50）逐个初始状态完全一致。
- **报告内容**：每个任务和合计的单次、累计、条件成功率；Beta 拟合；场景分类；失败路径比；"时成时败的场景占多少"（也就是历史最多能救回多少）；和 RoboTwin 的数并排。

## 6. 里程碑和验收

- **M0 环境**：hostname、GPU 空闲、渲染正常、代码克隆和环境脚本建好。
- **M1 代码**：第 4 节的代码和测试全部通过，打好 tag `latent_m1`。
- **M2 E5.0**：58 个格子齐全，全部通过核对（50 次、初始状态、种子、条件、颜色修正、版本都对）。
- **M3 E0.4**：筛选的 300 次和正式的 2,000 次都齐全，通过核对。
- **M4 报告**：写 `$LL/outputs/report/REPORT.md`：
  - E5.0：每个候选的专家成功率；空指令时选中各候选的比例，以及对每种隐藏目标的成功率；L2 的成功率随 |θ| 变化的表和曲线数据；补偿专家的成功率；推荐的 θ 训练和测试范围。
  - E0.4：第 5.2 节列的全部内容。
  - 工具：第 1 次尝试和标准评测是否一致；RoboTwin 数字是否复现。
  - 结论：逐条回答第 0 节的 3 个问题。

预计用时：M0 约 15 分钟，M1 3–5 小时，M2 约 1 小时，M3 约 1.5 小时，M4 约 1 小时。

## 7. 什么时候停下来问我

- L1 某个候选的专家成功率低于 85%。先如实记下，问我要不要换任务组。
- LIBERO-90 的 30 个任务里，成功率在 20%–80% 之间的不到 5 个。
- 运行器的第 1 次尝试和标准评测对不上，而且找不到原因。
- 要完成任务就必须改模型代码或只读目录里的文件。
- GPU 被别的任务占着，或者所有卡的渲染都不正常。

其他决定自己做，写进 PROGRESS.md。

## 8. 不在本任务范围内

- 训练任何模型，包括带历史的 B 模型。
- critic、仿真纠正（DGAC 式候选挑选）、外部失败数据。
- RoboTwin。

## 附：goal 文本

在 qkjhj 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/libero_latent/GOAL.md 在本机做 B 线起步：M0 环境检查（8 张卡空闲、渲染正常，只读克隆 contextflow_pi05/code 到 libero_latent/code_cf 并切到 demo_swap_m1）；M1 写外挂模块 libero_latent/lib/（多次尝试运行器、LIBERO-Latent 的 L1 隐藏目标和 L2 动作坐标系旋转、多次尝试的统计）和测试，第 1 次尝试要和标准评测逐次相同，统计要复现 RoboTwin 的全部数字，通过后打 tag latent_m1；M2 跑 E5.0（58 个格子）；M3 跑 E0.4（筛选 300 次，正式 2,000 次）；M4 写 libero_latent/outputs/report/REPORT.md。完成标准：第 6 节的里程碑全部通过验收，REPORT.md 逐条回答第 0 节的 3 个问题，每个数字都能追溯到 libero_latent/outputs/ 下的文件。执行记录只写 libero_latent/PROGRESS.md。不训练模型，不改模型代码，不往 contextflow_pi05、layout_test、demo_swap、relayout、video_icl、icl、embodied_icl、cf_official、paper_icml2027、outputs、Zero-WAM 和 shared 里写任何文件。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
