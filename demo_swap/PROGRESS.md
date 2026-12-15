# demo_swap 执行记录

任务书：`demo_swap/GOAL.md`。时间都是 UTC。`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$SW=$ZW/demo_swap`。

## 2026-12-01 14:00 M0 环境（通过，t-20261126001512-qkjhj-worker-0）

- `hostname`：t-20261126001512-qkjhj-worker-0，和任务书一致。
- GPU：8×H20，13:59:57 每张卡显存占用 3–4 MiB，利用率 0%，`nvidia-smi --query-compute-apps` 没有计算进程（`logs/m0/gpus_at_m0.txt`）。
  进程表里只有平台入口的 `keep_gpu_alive_8gpu.py`（`--auto-pause`，检测到别的 GPU 进程会让开，最多占 2 GB），以及 tmux 会话和本会话。它不是实验，没有动。
- 渲染检查：每张卡同时起 4 个 `contextflow.render_check --child`（`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，libero_spatial 任务 0，初始状态 0），
  32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，和以前的自检值一致。8 张卡都可用。
  - 脚本 `scripts/m0_egl.sh`；结果 `outputs/report/render_check_m0.json`、`logs/m0/egl_multi_<卡>_<序号>.txt`、`logs/m0/egl_good_gpus.txt`。
  - `render_check.py` 在 ce84a63 里没有，从 video_icl 分支（73fdea5）原样复制到 `$SW/code/contextflow/render_check.py`，随 M1 一起提交；
    判定脚本 `$ZW/video_icl/scripts_A/egl_ok.py` 只读调用。
- 代码和环境：
  - worktree：`git -C $ZW/contextflow_pi05/code worktree add $SW/code -b demo_swap ce84a63`（绝对路径），分支 `demo_swap`，HEAD ce84a63。原工作区仍在 `contextflow` 分支，没有动。
  - `$SW/env.sh`：照 `$ZW/contextflow_pi05/env.sh` 抄，三处改动：PYTHONPATH 第一项换成 `$SW/code`，末尾加 `$ZW/embodied_icl`，加 `export SW_ROOT=$ZW/demo_swap`。
  - 驱动脚本放在 `$SW/scripts/`（照 video_icl 的 `scripts_A/` 的做法），Python 代码改动只在 worktree 里。驱动脚本里设 `PYTHONDONTWRITEBYTECODE=1`，避免往只读目录写 `__pycache__`。

## 2026-12-01 14:24 M1 代码（通过，t-20261126001512-qkjhj-worker-0）

- 提交 808064f（分支 demo_swap，父提交 ce84a63），附注 tag `demo_swap_m1` 指向它。之后的评测都用这个 tag 的代码，每个结果文件记 `code_version`（`git describe --tags --dirty`）。
- 改动：
  - `contextflow/policy.py`：`ContextFlowPolicy` 新增 `demo_images`、`demo_state`、`demo_actions`（`task`/`mismatch`，默认 `task`）。
    有一项不是 `task` 时，`set_task` 分别对本任务示范和配对任务示范调用 `_data.demo_arrays`（各自下采样到 8 帧 / 128 步），每一部分取自参数指定的那一条，`demo_mask` 为 True。
    三项都是 `task` 时走原来的代码路径，没有改。`--demo` 不是 `task` 时给了替换参数会直接报错（任务书说"只在 `--demo task` 时生效"，报错比悄悄忽略安全）。
  - 结果 json 的 `demo` 字段保留原来的 `mode`、`lerobot_episode`、`frames`，新增 `parts`（每部分是 task 还是 mismatch）和 `part_episodes`（每部分的 LeRobot episode）。`lerobot_episode` 仍是 `--demo` 模式对应的那条。
  - `libero_icl/eval_libero.py`：三个命令行参数；每次试验新增 `other_success`、`other_success_step`、`max_lift_target`、`max_lift_other`，另加 `max_lift_objects`（场景里每个可移动物体的最大抬高，用来区分"抓了第三个物体"和"什么都没抓"，第 0 节问题 6 需要）。结果 json 另记 `other_task`、`render`、`code_version`。`success` 不变。
    - 谓词：核对过 LIBERO 解析后谓词名是小写（`on`、`in`），用 `env.env._eval_predicate([...])`，在每个策略步的 `env.step` 之后判断。
    - `other_success_step` 和原来的 `steps` 同一个记法：成立时那一个动作的序号（从 0 起，不算 10 步等待）。
    - 抬高：`env.env.sim.data.body_xpos[env.env.obj_body_id[名字]][2]`，基准是第一个策略步之前（10 步等待之后）的高度，取 episode 里的最大差值（不小于 0）。
    - 渲染方式：看 robosuite 的 `MjSim.from_xml_string` 是否被 `eicl.cf_colorspace_eval` 的补丁替换，记成 `colorspace_linear` 或 `default`。
  - `contextflow/demo_probe_swap.py`：从 `$ZW/embodied_icl/outputs/cf_check/demo_probe_a2.py` 复制后改（原文件没动）。示范变体都通过 `set_task` 组出来，和闭环用同一段代码。
    任务书要的 6 个变体之外加了 `all_mm`（三部分都换），这样闭环的 6 个条件在探针里都有对应。
  - `contextflow/tests/test_demo_swap.py`（新文件）；`contextflow/render_check.py`（从 video_icl 分支复制，M0 用）。
- 核对：
  - 谓词名和物体名在仿真里核对过：把"另一个"物体直接放到盘子上 / 篮子上方，60 步后 `other_success` 的谓词变成 True，本任务目标仍是 False（`logs/m1/predicate_check.txt`）。
  - CPU 单元测试：`JAX_PLATFORMS=cpu pytest contextflow/tests` 33 个全部通过，用时 11 分 04 秒（原有 13 个 + 新加 20 个，`logs/unit_tests.log`）。新测试：
    - 默认参数时，`set_task` 交给模型的示范数组和 ce84a63 的 `set_task`（从 git 取出原文件执行）逐位相同，两个模型配置、4 个任务、`task`/`mismatch`/`none` 三种模式都比了；
    - 8 种替换组合（含只换图像、只换状态、只换动作），每部分都和对应那条示范单独下采样的结果逐位相同，`part_episodes` 也对；三部分都换和原来的 `--demo mismatch` 逐位相同；
    - 4 个场景里 `other_success` 用到的物体名、区域名都在 bddl 里（LIBERO 解析器），谓词写法和解析结果一致。
    - 故意把图像的来源改成状态的来源，替换测试有 4 个失败，说明测试能查出这种错误（改回后重跑 20 个通过）。
  - GPU 冒烟：`cf_a2_demo_siglip` 在 S1、O1 上每个条件 1 次（`scripts/run_cells.sh`，`outputs/smoke/`，`logs/smoke/`）。12 个结果都有新字段，`demo.part_episodes` 和条件对得上，渲染方式 Spatial 是 default、Object 是 colorspace_linear（`logs/smoke/smoke_check.txt`）。
    `all_task` 的第 0 次试验和以前的 c1 完全一样：S1 失败（220 步，44 次推理），O1 在第 119 步成功（24 次推理）。
- 驱动脚本：`scripts/eval_cell.sh`（一个评测格，参数和 `$ZW/contextflow_pi05/logs/eval_cf.sh` 相同，加 `MUJOCO_EGL_DEVICE_ID` 和三个替换参数），`scripts/run_cells.sh`（按模型依次跑，每卡最多 3 个进程，已有结果跳过，最多跑 3 遍）。
- 报告脚本 `contextflow/demo_swap_report.py` 先不提交：M3 期间分支 HEAD 保持在 tag 上，评测记下的版本就是 `demo_swap_m1`。M3 跑完再提交。

## 2026-12-01 14:25:51 M3 cf_a2_demo_siglip started (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- cells: conditions all_task img_mm state_mm act_mm state_act_mm all_mm x tasks libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5, 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 processes per GPU; code demo_swap_m1; results outputs/eval/cf_a2_demo_siglip/, logs logs/eval/

## 2026-12-01 14:30 M2 离线探针（通过，t-20261126001512-qkjhj-worker-0）

- `scripts/m2_probe.sh`，代码 `demo_swap_m1`，14:23:34–14:25:00，两个模型各用 1 张卡（GPU 0、1）。结果 `outputs/probe/cf_a2_demo_siglip.{json,txt}`、`outputs/probe/cf_a2.{json,txt}`，日志 `logs/probe/`。
- 查询帧沿用原脚本：每个留出任务转换数据里的第 1–3 条 episode（第 0 条是示范），每条 8 帧（`np.linspace(5, 长度-10, 8)`），共 24 帧；每帧所有变体用同一个噪声 `jax.random.key(帧号)`，10 步 flow。4 个任务都做了（新补 S2）。
- 复现：cf_a2_demo_siglip 在 O2、S1、O1 上"本任务示范""只换图像""状态和动作一起换""去掉示范"四个变体的 MAE 和变化，和以前的 `contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt` 到小数点后 4 位全部相同；
  cf_a2 换图像的变化 0.0004–0.0006、S1 状态和动作一起换 0.1142，和 CFA2.md 的 0.0003–0.0006、0.114 一致。
- 前 5 步预测动作相对"本任务示范"的平均变化（O2 / S1 / O1 / S2）：

| 变体 | cf_a2_demo_siglip | cf_a2 |
| --- | --- | --- |
| 只换图像 img_mm | 0.0017 / 0.0056 / 0.0014 / 0.0099 | 0.0005 / 0.0006 / 0.0004 / 0.0005 |
| 只换状态 state_mm | 0.0083 / 0.0047 / 0.0098 / 0.0291 | 0.0258 / 0.0241 / 0.0306 / 0.0129 |
| 只换动作 act_mm | 0.0397 / 0.0941 / 0.0384 / 0.1142 | 0.0245 / 0.1056 / 0.0255 / 0.1010 |
| 状态和动作 state_act_mm | 0.0452 / 0.1073 / 0.0464 / 0.1172 | 0.0460 / 0.1142 / 0.0522 / 0.1106 |
| 三部分都换 all_mm | 0.0453 / 0.1081 / 0.0464 / 0.1163 | 0.0460 / 0.1142 / 0.0521 / 0.1105 |
| 去掉示范 no_demo | 0.1406 / 0.1329 / 0.1436 / 0.2058 | 0.0968 / 0.1191 / 0.0936 / 0.1469 |

- 作为闭环的预期：两个模型换图像几乎没有影响（cf_a2_demo_siglip 0.001–0.010，cf_a2 不到 0.001）。cf_a2_demo_siglip 主要读动作序列，只换动作就占了"状态和动作一起换"的 85–97%；
  cf_a2 在 Object 上状态和动作各占一半左右，在 Spatial 上也是动作为主。

## 2026-12-01 14:41:40 M3 cf_a2_demo_siglip finished (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- every cell has its result file under outputs/eval/cf_a2_demo_siglip/

## 2026-12-01 14:41:40 M3 cf_a2 started (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- cells: conditions all_task img_mm state_mm act_mm state_act_mm all_mm x tasks libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5, 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 processes per GPU; code demo_swap_m1; results outputs/eval/cf_a2/, logs logs/eval/

## 2026-12-01 14:57:26 M3 cf_a2 finished (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- every cell has its result file under outputs/eval/cf_a2/

## 2026-12-01 15:00 M3 闭环评测（通过，t-20261126001512-qkjhj-worker-0）

- `scripts/run_cells.sh`（`setsid nohup`，日志 `logs/m3_run_cells.log`）：cf_a2_demo_siglip 14:25:51–14:41:40，cf_a2 14:41:40–14:57:26，各 24 个格子同时跑，8 张卡每张 3 个进程。cf_a2 在 cf_a2_demo_siglip 全部结束后才开始。没有格子失败，不用重跑。
  每个格子的参数和 `contextflow_pi05/logs/eval_cf.sh` 相同（50 次、初始状态 0–49、seed 7、replan 5、`--demo task --no_prompt 0`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`），另加 `MUJOCO_EGL_DEVICE_ID`=`CUDA_VISIBLE_DEVICES` 和三个替换参数；Spatial 用 `libero_icl.eval_libero`，Object 用 `eicl.cf_colorspace_eval`。
- 结果 `outputs/eval/<模型>/<条件>/<suite>/task_XX.json` 48 个，日志 `logs/eval/<模型>_<条件>_<suite>_<id>.log`。每个结果记的代码版本都是 `demo_swap_m1`（M3 期间分支 HEAD 没动）。
- 核对：`python -m contextflow.demo_swap_report check` → 48/48 通过（`outputs/report/checks.json`）。逐个查了：50 次、初始状态 0–49、seed 7、replan 5、config 和 checkpoint、三个替换参数和目录名一致、`demo.part_episodes` 和条件一致、渲染方式（Spatial default、Object colorspace_linear）、新字段齐全。
- 复现检查：新跑的 `all_task` 和以前的 c1 逐个初始状态完全相同，两个模型都是 200/200 对一致（cf_a2_demo_siglip 145/200，cf_a2 138/200）。差距为 0，不需要再查示范数组（单元测试本来也查过逐位相同）。cf_a2_demo_siglip 的 `all_mm` 和以前的 c3 一样是 0/200。
- 合计（成功 / 做了别的任务，200 次）：

| 条件 | cf_a2_demo_siglip | cf_a2 |
| --- | --- | --- |
| all_task | 145 / 0 | 138 / 2 |
| img_mm | 141 / 0 | 131 / 1 |
| state_mm | 91 / 0 | 97 / 8 |
| act_mm | 0 / 46 | 4 / 14 |
| state_act_mm | 0 / 46 | 0 / 45 |
| all_mm | 0 / 47 | 0 / 46 |

- 其他决定：
  - `outputs/report/scene_layout.json`（`python -m contextflow.demo_swap_report layout`，14:32 在 GPU 0 上跑了一个 LIBERO 环境，不到 1 分钟）：4 个场景里每个物体在 50 个初始状态下的平均位置。用来解释"抓了哪个物体"：O1 场景里奶油奶酪正好在 O2 场景里番茄酱的位置上，O2 场景里牛奶就在 O1 场景里牛奶的位置上，S2 场景里饼干盒在 S1 场景里碗的位置上。
  - 输出目录里留着 eval_libero 写的 `task_XX.claim`（以前的运行也留着），没有删。

## 2026-12-01 15:10 M4 报告（通过，t-20261126001512-qkjhj-worker-0）

- `outputs/report/REPORT.md`，由 `python -m contextflow.demo_swap_report report` 生成（脚本在 `$SW/code`，提交 fefc2b1、139de06、5b77dae，报告头记了脚本版本 demo_swap_m1-3-g5b77dae）。
  所有数从 `outputs/` 下的文件算出，汇总在 `outputs/report/numbers.json`；以前的闭环结果（c1、c2、c3）复制到 `outputs/report/previous_results.json`，带原路径。
- 按第 7 节：每个模型一张结果表（每格"成功 x/50，做了别的任务 y/50"，合计带 Wilson 95% 区间）；McNemar（各条件对 all_task、state_mm 对 act_mm、两个模型同条件，另加每个任务内的检验）；失败分类（5 cm，理由和 3 cm / 8 cm 的结果都写了）；探针和闭环并排；复现检查；结论逐条回答第 0 节 6 个问题。
- 第 8 节"结论"的每句话都由脚本从表里的数生成，句子依赖的判断（比如"不显著"）都有 assert，数变了会报错而不是写出错的话。用正则核对过：第 8 节的每个数都在第 1–7 节的表里出现。
- 决定：失败分类在任务书的三类之外单列"第三个物体"（目标和配对物体都没抬起、别的物体抬起过）。按三类算它会落进"什么都没抬起来"，但换了动作以后机器人常去抓第三个物体（O1 抓奶油奶酪），不单列会把"抓错"算成"没抓"。
- 结论摘要：
  1. cf_a2_demo_siglip：只换图像 141/200（本任务示范 145，p = 0.65），只换状态 91/200（p = 1.8e-10，主要掉在 S2 41→8、O1 37→26），只换动作、状态和动作一起换、三部分都换都是 0/200。
  2. 机器人照着换来的示范去配对示范里手臂去的位置：O2 换上 O1 的动作，把牛奶放进篮子 46–47/50（cf_a2：14、45、46/50）；O1 换上 O2 的动作，番茄酱 0/50，去抓了奶油奶酪 45–48/50；Spatial 上 cf_a2_demo_siglip 的另一只碗从没被放到盘子上（cf_a2 最多 2/50，出现在本任务示范），S2 换上 S1 的动作去抬饼干盒。
  3. 动作序列起决定作用：只换动作 0/200 和 4/200，只换状态 91/200 和 97/200；但状态也不是没用（cf_a2_demo_siglip 的 S2，cf_a2 的 O1 25→1、O2 48→12）。
  4. 两个模型换图像都不影响闭环；cf_a2 更依赖状态序列（Object 上掉、Spatial 上 S1 35→45），只换动作时 cf_a2_demo_siglip 完全跟着动作走（O2 做了别的任务 46/50），cf_a2 只有 14/50。
  5. 探针和闭环方向一致（Spearman 0.60–0.81），大小对不上：同样大小的探针变化，闭环里可以是从 41 掉到 8，也可以是从 35 升到 45。
  6. 本任务示范时的失败：cf_a2_demo_siglip 55 次里抓错 0、抓对了没放好 42、什么都没抓起来 13；cf_a2 62 次里抓错 3、抓对了没放好 33、什么都没抓起来 26。
