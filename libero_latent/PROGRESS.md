# libero_latent 执行记录

任务书：`GOAL.md`。路径记法 `$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LL=$ZW/libero_latent`。时间都是 UTC。

## M0 环境（2026-12-02 08:44–09:27，t-20261126001512-qkjhj-worker-0）

- `hostname`：t-20261126001512-qkjhj-worker-0，和任务书一致。
- GPU（09:24 检查，`logs/m0/gpu_query.csv`、`logs/m0/compute_apps.csv`、`logs/m0/nvidia_smi_before.txt`）：8 张 H20，每张显存占用 3–4 MiB，利用率 0%，`nvidia-smi --query-compute-apps` 为空。
  进程表里只有平台入口的 `keep_gpu_alive_8gpu.py --auto-pause`（检测到别的 GPU 进程会让开，最多占 2 GB），和 demo_swap、layout_test 记录的一样，不是实验，没有动。
- 渲染（`scripts/m0_egl.sh`，照 `layout_test/scripts/m0_egl.sh` 写，只读调用 `video_icl/scripts_A/egl_ok.py`）：每张卡同时起 4 个 `contextflow.render_check --child`（`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，libero_spatial 任务 0，初始状态 0）。
  32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，和以前的自检值一致。8 张卡都可用（`logs/m0/egl_good_gpus.txt`，`outputs/report/render_check_m0.json`）。
- 代码：`git clone $ZW/contextflow_pi05/code $LL/code_cf`，`checkout --detach demo_swap_m1`（808064f）。用 clone 不用 worktree，原仓库的 worktree 列表里没有新增条目，原仓库工作区干净。原仓库只忽略 `.pytest_cache`，clone 不缺文件。
- 环境脚本 `$LL/env.sh`：照 `layout_test/env_cf.sh` 抄，PYTHONPATH 第一项换成 `$LL/code_cf`，末尾是 `$LL/lib` 和 `$ZW/embodied_icl`；另外设了 `PYTHONDONTWRITEBYTECODE=1`，`TMPDIR`、`XDG_CACHE_HOME`、`MPLCONFIGDIR` 放 `$LL/.cache/`。
- `$LL` 已 `git init`，只跟踪 `lib/`、`scripts/`、`tests/`、`env.sh` 和 `.gitignore`（cc1af1c）。
- 结论：通过。

## M1 代码（2026-12-02 09:27–09:53，t-20261126001512-qkjhj-worker-0）

- 外挂模块（`$LL/lib/`，不改 `code_cf` 和任何只读目录）：
  - `multi_attempt.py`（D5）：和 `layout_eval` 一样，先打颜色修正补丁，再把 `libero_icl.eval_libero.run_task` 换成多次尝试版本，然后调用原来的 `eval_libero.main()`（参数解析、`np.random.seed`、认领、建策略都用原代码）。每次尝试的循环逐行照 `eval_libero.run_task`（reset、set_init_state、10 步等待、每 5 步查询一次、`done` 结束、最多 MAX_STEPS 步）。
  - `latent.py`（D4）：L1 隐藏目标的判定（`instructed` / `any` / `hidden` 三种规则）和 L2 动作坐标系旋转（包 `env.step`）。
  - `retry_stats.py`（D11）：多次尝试的统计。
  - `cells.py`：格子定义（结果路径 → 运行参数）；`driver.py`：按队列文件跑格子，每卡最多 3 个进程，带锁；`latent_report.py`：核对和报告。
  - 脚本：`scripts/eval_cell.sh`（一个格子）、`scripts/run_cells.sh`（小批量，冒烟测试用）、`scripts/unit_tests.sh`。
- **随机数规则**（写进每个结果文件的 `seed_formula`）：
  - 第 1 次尝试：不重设种子，用策略自己的随机流，和标准评测一样。
  - 第 k 次（k ≥ 2）：尝试开始前策略的 key 设成 `jax.random.key(10_000_000·S + 100_000·task_id + 100·init_state + k)`，S 是 libero_spatial 1、libero_object 2、libero_goal 3、libero_10 4、libero_90 5；task_id 是环境（场景）的任务号。
  - 全局 numpy 随机数：第 k 次尝试 reset 之前，设回第 1 次 reset 之前的状态；这个初始状态的全部尝试做完后，策略 key 和 numpy 状态都设回第 1 次尝试刚结束时的状态。这样下一个初始状态的第 1 次尝试看到的随机数和标准评测完全一样。
  - 为什么要设回 numpy 状态：LIBERO 的 reset 用 `np.random` 摆放家具（柜子、炉子、酒架，LIBERO-Goal 的范围是 2 cm），初始状态里没有家具位置。不设回的话，同一个初始状态的第 2 次尝试，家具位置就和第 1 次不同。单元测试 `test_reset_draws_fixture_placement` 验证了这一点：连续两次 reset 的场景哈希不同，设回状态后相同。每次尝试都记录 reset 前 numpy 状态的哈希（`np_rng_before_reset`），以及 set_init_state 后场景的哈希（`scene`：模型里各 body 的位置、朝向，加上仿真状态）。
- **每次尝试记录**：
  - 成功与否、`steps`（沿用 eval_libero 的算法）、查询次数、结束原因（`ended_by`）；
  - 第一次合夹爪（夹爪指令从 ≤0 变成 >0）时的步数和末端位置；
  - 末端位置的整条轨迹：等待结束时一个点，之后每步一个点；
  - L1/L2 的记录；
  - 带 `--save_states 1` 时，每个初始状态写一个 `task_XX_states/init_YY.npz`，内容是：每个策略步之前的扁平仿真状态（最后再加一个）、策略输出的动作、实际执行的动作、模型 XML、reset 前的 numpy 状态、初始状态。
- **留给以后的接口**（已写好并测过，B0 不用）：
  - 历史输入：策略如果有 `set_history`，每次尝试前拿到这个场景前几次尝试的记录（`--history previous`）或者空表（`--history none`）。
  - 共享首次尝试：`--branches 1`。第 1 次只跑一次，之后分出 `history` 和 `no_history` 两个分支跑第 2–K 次，两个分支用相同的尝试种子。
  - 提前结束：`--stop_hook 模块:函数`。每个策略步之后调用，返回 True 就结束这次尝试，记为 `stop_hook`，不算成功。
- **L1**：
  - 组只按 GOAL 表里的指令写；任务号用指令在 LIBERO benchmark 里查，谓词用 LIBERO 的解析器从各自的 BDDL 里读：
    - bowl：stove 1 `on akita_black_bowl_1 flat_stove_1_cook_region`、cabinet 4 `on … wooden_cabinet_1_top_side`、plate 8 `on … plate_1`；
    - switch：stove 7 `turnon flat_stove_1`、drawer 0 `open wooden_cabinet_1_middle_region`；
    - wine：cabinet 2 `on wine_bottle_1 wooden_cabinet_1_top_side`、rack 9 `on wine_bottle_1 wine_rack_1_top_region`。
  - "组内第一个任务"按 GOAL 表里的顺序取，所以场景是：bowl 用任务 1 的 50 个初始状态，switch 用任务 7，wine 用任务 2。环境也用这个任务的 BDDL 建。10 个 LIBERO-Goal 的 BDDL 除了 `:language`、`:obj_of_interest`、`:goal` 之外完全相同（有测试）。
  - 给策略的指令用 benchmark 里的 `task.language`，和标准评测一样。BDDL 里的 `:language` 有的写法不同，例如任务 0 是 "open the middle layer of the drawer"，没有用它。
  - 判定规则：
    - `instructed`：只有给定候选的目标满足才结束，并算成功；
    - `any`：空指令时，第一个满足的候选结束这次尝试，记为 `selected`；
    - `hidden`：只有隐藏的候选算成功，满足别的候选记 `wrong_goal`，同样结束。隐藏目标默认按初始状态编号对 N 取余，也可以用 `mod+K` 或 `fixed:<候选>`。
  - 同一步有两个候选同时满足时，按候选顺序取第一个，并在 `selected_tie` 里记下。
  - 每步记录每个候选第一次满足的步数，也记录等待结束时各候选是否已经满足（`goal_at_start`）。
- **L2**：
  - 包 `env.step`：平移变成 R_z(θ)·Δp。偶数号初始状态用 +θ，奇数号用 −θ；θ = 0 时动作原样传过去。
  - `--compensate 1`：策略输出的平移先乘 R_z(−θ) 再交给环境。每次尝试记录"执行的动作和策略原始输出的最大差"，以及平移有分量超过 1（会被控制器截断）的步数。
- **单元测试**（CPU，`scripts/unit_tests.sh`，35 个通过，112 s，`logs/m1/unit_tests.log`）：
  - RoboTwin 数字全部复现：
    - 每次单独 27、27、25、20；累计 33.8 / 48.8 / 57.5 / 60.0%；条件 12/53、7/41、2/34；
    - Beta(0.72, 1.62)，预测累计 60.8%；平均成功率 30.9%，同成功率时 77.3%；
    - 32 / 43 / 5 个场景；
    - 8 个任务的失败路径 3 个数都和各自的 `summary.json` 一致；7 个比值在 0.345–0.704，即两位小数的 0.35–0.70，handover_block 是 0.99；
    - Beta 参数、累计曲线和 bootstrap 区间也和 `paper_icml2027/figures/numbers.json` 一致。
  - R_z(θ)·R_z(−θ) = I；补偿后执行的动作和原动作的差 < 1e-15；θ = 0 时动作对象原样传递。
  - 三组 L1 的任务号和谓词与 BDDL 原文的 `(:goal …)` 一致；三个场景各 50 个初始状态在等待结束时，没有任何候选目标已经满足；按 LIBERO 的范围拨炉子开关、拉中间抽屉，对应谓词变真。判定的三种规则都测了。
  - 运行器：
    - 在 CPU 的 LIBERO 环境（无相机，物理相同）上，用带 jax key 的随机策略比较原版 `eval_libero.run_task` 和运行器（K = 3）。O2 前 4 个初始状态里，第 1 次尝试每一步的动作都相同，成功、步数、查询次数也相同；第 2、3 次的动作不同；同一初始状态的各次尝试场景哈希相同。
    - 另用假环境测了记录字段、K 不影响第 1 次尝试、合夹爪记录、历史接口、共享首次尝试、提前结束、`--save_states` 和 L2 包装。
  - 在打 tag 的版本上又跑了一遍单元测试，记在 `logs/m1/unit_tests_latent_m1.log`。
- **GPU 冒烟测试**（`scripts/run_cells.sh`，结果在 `outputs/eval/smoke/`，核对 `python -m latent_report smoke` → `outputs/report/smoke_check.json`，全部 ok）：
  - B0 在 O2 上，初始状态 0–4，K = 2。第 1 次尝试的（成功，步数，查询次数）和 `relayout/outputs/eval/b0h/none/libero_object/task_05.json` 的 0–4 号逐个相同：失败 280 56、成功 253 51，以及 3 个失败 280 56。第 2 次的轨迹 5 个都不同，其中初始状态 1 第 2 次失败了。各次尝试场景相同。
  - L1 bowl 空指令跑 2 次：`selected` 都记了，两次都是 plate（第 137 步、第 69 步），其余候选是 None，`goal_at_start` 全为假。
  - L2 θ = 45° 在 TS1 初始状态 0 上成功（142 步）；补偿模式也成功（107 步），最大补偿误差 1.1e-16。
  - 颜色修正：文件纹理全部是 linear。另有 2 个内置纹理（天空盒渐变、平面桌面）保持 auto，和 layout_test 结果里的统计一样。
- 提交：9e80bc2（代码和测试）、f556d0f（核对脚本的小修正，以及 `run_cells.sh` 不再用 bash 保留的变量名 `GROUPS`）。tag `latent_m1` 打在 f556d0f 上。
- 结论：通过。

## M2/M3 运行（2026-12-02 09:52 起，t-20261126001512-qkjhj-worker-0）

- 驱动：`python -m driver --queue logs/queue.txt --per_gpu 3`（`logs/driver.log`，锁 `logs/driver.lock`）。8 张卡，每卡最多 3 个进程。每个格子一个进程，用 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，并让 `MUJOCO_EGL_DEVICE_ID` 和 `CUDA_VISIBLE_DEVICES` 相同（`scripts/eval_cell.sh`）。代码版本 `latent_m1`。
- 队列顺序：先排 E0.4 的 4 个留出任务（K = 4，50 个初始状态，最长），再排 E0.4 筛选的 30 个格子，然后是 E5.0 的 58 个格子。LIBERO-90 正式的 10 个格子等筛选结果出来后再加。
- 在打 tag 的版本上重跑了单元测试，35 个通过（`logs/m1/unit_tests_latent_m1.log`）。

### E0.4 筛选结果（10:03 完成，`python -m latent_report screen` → `outputs/report/e04_selection.json`）

- 30 个格子都通过核对（50 次的要求换成 10 次，初始状态 0–9，种子、版本、颜色修正都对）。
- 成功次数（/10）：
  - 0 次：任务 0、3、15、18、21、27、36、39、42、45、48、63、66、69、75、78、81、84、87，共 19 个；
  - 4 次：任务 6；6 次：任务 12；8 次：任务 33；
  - 9 次：任务 30；
  - 10 次：任务 9、24、51、54、57、60、72，共 7 个。
- 在 20%–80% 之间（2–8 次，含两端）的只有 3 个：任务 6（open the bottom drawer of the cabinet）、12（put the black bowl at the back on the plate）、33（close the microwave）。
- 不到 5 个，属于任务书第 7 节要停下来问的情况。LIBERO-90 的正式运行（10 个任务 × 30 × 4）先不跑，等回复。
- 按规则机械补足的结果是 30、0、3、9、15、18、21。这些任务的成功率是 0% 或 ≥ 90%，不是"时成时败"，用来选 E7 的任务没有意义，所以不采用，只记下。
- E5.0 和 E0.4 留出任务部分不受影响，照常在跑。

### 10:12 版本记录出错，重跑受影响的格子

- 原因：09:57 起，我在工作区里改了已跟踪的 `lib/latent_report.py`（报告用的代码，运行器不 import 它）。之后启动的格子，`git describe --dirty` 记成了 `latent_m1-dirty`。到 10:12 共写出 17 个这样的结果。
- 处理：
  - `latent_report.py` 已恢复成 tag 里的版本。新加的报告代码放进未跟踪的新文件 `lib/latent_checks.py`、`lib/latent_numbers.py`、`lib/latent_md.py`，`git describe` 不把未跟踪文件算作 dirty。在所有格子跑完之前，不再改任何已跟踪文件。
  - 当时的改动另存为 `logs/dirty/latent_report_diff_0957_1012.txt`。
  - `scripts/move_dirty.sh` 把版本是 `latent_m1-dirty` 的结果移到 `outputs/eval_dirty/`（相对路径不变，`logs/dirty/move_dirty.log`）。它会等到 10:12 前启动的进程全部结束，期间写出的 dirty 结果也一并移走。驱动发现结果文件没了，会用干净的 `latent_m1` 重跑这些格子。
  - 重跑的结果按理应该和 dirty 那次逐个初始状态相同，可以顺带当作复现检查。
- L1 专家的前几个格子已经跑完，都 ≥ 85%（bowl 3 个候选 50/50，switch stove 50/50、drawer 49/50，wine cabinet 49/50，wine rack 至少 44/50）。没有触发第 7 节"专家低于 85%"那一条。数字以重跑结果为准。

### 10:14 预备性筛选（等回复期间）

- 在队列末尾、E5.0 之后，加了 LIBERO-90 其余 60 个任务（任务号除以 3 不整除的那些）的筛选：初始状态 0–9，各跑 1 次。结果放在同一个目录 `outputs/eval/e04_screen/k1/libero_90/`。
- 用途：如果回复选"从全部 90 个任务里选"，它们就能直接用；没得到同意之前不用于选任务。`logs/queue_before_extra_screen.txt` 是加之前的队列。

## 接手（2026-12-03 02:31 起，t-20261126001512-qkjhj-worker-0）

按 `GOAL_resume.md` 接手。原来的会话 12-03 停了，机器没换。`hostname` 是 t-20261126001512-qkjhj-worker-0。

### 第 0 节的状态核对（02:31–02:35）

- 结果文件：`outputs/eval/*/*/*/task_*.json` 共 156 个，和 GOAL_resume 第 0 节一致：
  - E5.0 58 个（L1 10 个，L2 48 个）；
  - E0.4 留出任务 4 个（`e04/k4`，S1、S2、O1、O2）；
  - E0.4 筛选 90 个（`e04_screen/k1/libero_90`，任务 0–89）；
  - smoke 4 个。
- 版本：smoke 4 个是 `9e80bc2`，其余 152 个都是 `latent_m1`，没有 dirty。模型代码都是 `demo_swap_m1`，`render` 都是 `colorspace_linear`。`outputs/eval_dirty/` 里是 10:12 那次移走的 34 个。
- 队列 `logs/queue.txt` 原有 154 行，152 个格子（第 93、94 行是注释），没有 `#end`。152 个格子全部有结果，没有缺的格子。
- 仓库：`git describe --tags --always --dirty` 是 `latent_m1`。未跟踪文件是 `GOAL_resume.md`、`lib/latent_checks.py`、`lib/latent_md.py`、`lib/latent_numbers.py`、`scripts/move_dirty.sh`，和第 0 节一致。
- 用 `latent_checks.header_problems`（10 次、初始状态 0–9、K = 1）把 90 个筛选格子重新核对了一遍，没有问题；成功次数重算的结果和第 1 节一致：区间内 15 个（6、11、12、14、19、22、29、33、38、43、44、49、53、59、77），按规则选中 6、11、12、14、29、38、43、49、59、77。
- 结论：对得上，没有第 6 节要停下来问的情况。

### E0.4 选任务（02:35–02:46）

- 旧文件 `outputs/report/e04_selection.json` 改名为 `e04_selection_screen30.json`，内容没动（sha256 e07febf7…f3）。
- 新文件由 `python -m latent_checks screen` 写出（`lib/latent_checks.py` 是未跟踪文件，改它不影响 `git describe`）：
  - `rule`：原来那条规则，后面加"从 90 个任务里选：原定的 30 个只有 3 个在区间内，用户 12-03 决定"；
  - `tasks`：90 个任务，每个带 `original_30` 标记；
  - `in_band`：15 个；`band_order`：区间内按离 50% 的远近排序的结果；
  - `selected`：6、11、12、14、29、38、43、49、59、77；
  - `original_30`：原定 30 个任务按同一规则的结果（区间内 6、12、33，机械补足后是 0、3、6、9、12、15、18、21、30、33，`used: false`），并和 `e04_selection_screen30.json` 比对过，一致（`file_agrees: true`）。
- 选法的细节：离 50% 的距离按成功次数和 5 的差算。距离 0 的是 38；距离 1 的是 6、12、29、49、59、77；距离 2 的是 14、43，到这里 9 个。距离 3 的有 11、19、22、33、44、53 六个，平局取任务号小的 11。所以原定任务里在区间内的 33（8/10）没选上。
- `python -m cells list e04_l90` 读这个文件，列出的 10 个格子就是上面 10 个任务。

### 机器和渲染自检（02:46–02:47）

- GPU（02:46:53，`logs/resume_20261203/gpu_and_driver_before.txt`）：8 张卡显存占用 3–4 MiB，利用率 0%，`nvidia-smi --query-compute-apps` 为空。进程表里除了旧驱动，只有平台的 `keep_gpu_alive_8gpu.py --auto-pause` 和 `codex-proxy.py`，和 M0 时一样。
- 渲染自检：照第 3 节用原来的 `scripts/m0_egl.sh`（02:46:54–02:47:03）。这个脚本会覆盖 M0 的记录，所以先把 M0 的 32 个 `egl_multi_*.txt`、`egl_good_gpus.txt` 和 `render_check_m0.json` 备份到 `logs/resume_20261203/m0_orig_backup/`。
  - 结果：32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，8 张卡都通过（`0 1 2 3 4 5 6 7`）。
  - 32 个 `egl_multi_*.txt` 和 M0 的逐字节相同，`render_check_m0.json` 里的 `gpus` 和 `good_gpus` 也和 M0 的相同。
  - 这次的结果另存为 `outputs/report/render_check_resume.json`。`outputs/report/render_check_m0.json` 换回了 M0 那份（09:24:45），`logs/m0/egl_multi_*.txt` 现在是这次的（内容和 M0 相同）。

### 旧驱动还在，往队列追加格子（02:48）

- 判断依据：`ps -p 2542737 -o pid,etime,lstart,cmd`（02:46:53）显示 `2542737  16:54:31  Wed Dec  2 09:52:22 2026  python -m driver --queue …/logs/queue.txt --per_gpu 3`，和 `logs/driver.lock` 里的 `2542737 t-20261126001512-qkjhj-worker-0 2026-12-02 09:52:22` 一致。它没有子进程，日志最后一行是 12-02 11:15:35。所以按第 3 节"还在"处理，没有另起驱动，也没有删锁。
- 追加：`logs/queue.txt` 先备份为 `logs/resume_20261203/queue_before_append.txt`，然后在末尾加了一行注释、`python -m cells list e04_l90` 的 10 个格子和一行 `#end`（02:48:02）。
- 新格子的启动记录（`logs/driver.log`）：02:48:16 到 02:48:34，10 个格子依次启动，都是 try 1：任务 6、11、12、14、29、38、43、49 在 GPU 0–7 的 slot 0，59、77 在 GPU 0、1 的 slot 1。`ps` 显示 10 个 `eval_cell.sh` 的父进程都是 2542737。离追加 14–32 秒，在 2 分钟以内。
- 每格的日志第一行都记了 `libero_latent latent_m1, code demo_swap_m1`。参数由 `lib/cells.py` 决定：`--attempts 4 --save_states 1 --suite libero_90 --num_trials 30 --init_offset 0 --seed 7 --replan_steps 5`，10 格共 1,200 次。
- 估计用时：留出任务的格子 200 次用了 60–72 分钟；LIBERO-90 的格子 120 次，最多 400 步，估计 1 小时左右。

### 10 个格子跑完（03:34）

- `logs/driver.log`：10 个格子 03:09:36 到 03:34:06 先后结束，都是 exit 0、result written。03:34:06 驱动写了 `driver end: 162/162 cells have results`，自己退出，锁也删了。用时 21–46 分钟一格。
- 跑完以后 `git describe` 还是 `latent_m1`，没有改过已跟踪的文件。

### 核对发现：LIBERO-90 29 和 38 的 4 次尝试不是从同一场景开始（03:36–03:58）

- `python -m latent_checks check`：E5.0 58/58、筛选 90/90、留出任务 4/4 通过；LIBERO-90 的 10 格里 8 格通过，**29 和 38 没通过**：30 个初始状态全部是"attempts start from different scenes"。
- 现象：
  - 同一初始状态的 4 次尝试，reset 前 numpy 状态的哈希相同，但场景哈希不同。存下来的仿真状态（`a1_states[0]` 到 `a4_states[0]`）完全相同，不同的是模型里一个家具的位置：29 是 `white_cabinet_1_main`，38 是 `flat_stove_1_main`，第 2、3 次比第 1 次偏了 0.6–1.9 cm（在 CPU 的 LIBERO 环境上复现）。
  - `latent_checks repro` 里，这两格第 1 次尝试和筛选（同一任务，K = 1，初始状态 0–9）逐个比：29 只有 3/10 相同，38 只有 4/10，末端轨迹都只有初始状态 0 相同。另外 8 格都是 10/10，末端轨迹也 10/10。
- 原因（在 CPU 环境上逐次记下 reset 里的 numpy 抽样确认）：
  - LIBERO 的 `BDDLBaseDomain._add_placement_initializer` 在每次 hard reset 时，给 BDDL `:init` 里的每个 open / close / turnon / turnoff 条件往 `object_property_initializers` 追加一个 sampler，从不清空。`_reset_internal` 摆家具之前，对列表里每一项都从 `np.random` 抽一次。
  - 所以这类场景每 reset 一次，摆家具之前就多抽一次，家具位置跟着变。把 numpy 状态设回去也没用。
  - 29（KITCHEN_SCENE5，`(Open white_cabinet_1_top_region)`）和 38（KITCHEN_SCENE8，`(Turnon flat_stove_1)`）有这种条件，另外 8 个选中的任务、4 个留出任务都没有。有这种条件的场景一共是 LIBERO-90 的 0–5、22–39，libero_spatial 4，libero_10 的 3、8、9。
  - 标准评测每个初始状态只 reset 一次，初始状态 i 的家具位置由"新环境的第 i+1 次 reset"决定。K = 4 时，初始状态 i 的第 1 次尝试是第 4i+1 次 reset，所以 i ≥ 1 时也和标准评测不一样了。
- 影响范围：只有 K > 1、而且场景有这种条件的格子。就是 `e04/k4/libero_90/29` 和 `38`。
  - K = 1 的格子（E5.0、筛选）每个初始状态只 reset 一次，和标准评测相同。E5.0 里有这种条件的只有 TS2（libero_spatial 4），K = 1，不受影响。
  - E0.4 留出任务和另外 8 个 LIBERO-90 任务没有这种条件，列表一直是空的。
- 这不属于第 6 节要停下来问的情况：第 1 次尝试对不上，但原因找到了（原任务书第 7 节写的是"对不上，而且找不到原因"）。决定：修运行器，重跑这两格。
- 修法（`lib/multi_attempt.py`，提交 40e8dec，tag `latent_m1.1`）：`run_scene` 在第 1 次尝试前记下列表长度，第 2 次起每次 reset 前把列表截回这个长度。sampler 本身都一样，只是个数变了，所以截掉以后每次尝试的 reset 和第 1 次完全相同。最后一次尝试结束时，列表长度和第 1 次之后一样，下一个初始状态的第 1 次尝试又和标准评测相同。没有这种条件的场景，列表是空的，这一步什么也不做。
- 测试：加了 2 个 CPU 测试（LIBERO-90 29）：
  - 一个确认 bug 和修法：numpy 状态相同时，第 2 次 reset 的场景不同；截断列表以后相同；
  - 一个跑原版 `eval_libero.run_task` 和运行器（K = 3）：3 个初始状态的第 1 次尝试每一步的动作都和原版相同，同一初始状态的各次尝试场景哈希相同。
  - `scripts/unit_tests.sh` 37 个通过（`logs/m1/unit_tests_resume_fix.log`）；在 tag `latent_m1.1` 上又跑了一遍（`logs/m1/unit_tests_latent_m1.1.log`）。
- 和第 2 节规则的关系：规则说新格子跑完之前不改已跟踪的文件，目的是不让结果的版本记成 dirty。这次必须改运行器才能让这两格符合任务书第 4.1 节，所以先提交、打 tag，再跑。重跑的两格记的版本是干净的 `latent_m1.1`，其余 160 个结果仍是 `latent_m1`；修改对它们是空操作，核对时按格子检查版本。报告代码（`latent_checks.py` 等）仍是未跟踪文件，等重跑完再提交。

### 重跑 29 和 38（04:01 起）

- 第一次的结果连同状态文件移到 `outputs/eval_scene_bug/e04/k4/libero_90/`（`task_29.json`、`task_29_states/`、`task_38.json`、`task_38_states/`），保留不删，只用来和重跑比较。
- 旧驱动 03:34 已经自己退出，锁也删了（`ps` 和 `pgrep` 都找不到驱动进程，`logs/driver.lock` 不存在）。按第 3 节"不在了"的做法起新驱动：`setsid nohup python -m driver --queue …/logs/queue.txt --per_gpu 3 >> logs/driver.log 2>&1 < /dev/null &`（pid 1312471，04:01:15）。队列没改：两格在 `#end` 上面，缺结果，驱动就会跑。
- 启动前 8 张卡显存 3–4 MiB、利用率 0%，没有计算进程。驱动读的 `logs/m0/egl_good_gpus.txt` 是 02:47 重做渲染自检写的 `0 1 2 3 4 5 6 7`。
- `logs/driver.log`：04:01:15 29 → GPU 0，04:01:17 38 → GPU 1，都是 try 1。两格日志的开始行记的版本是 `libero_latent latent_m1.1, code demo_swap_m1`。
- 04:27:50 29 结束，04:43:35 38 结束，都是 exit 0、result written。04:43:35 驱动写了 `driver end: 162/162 cells have results`，自己退出，锁已删。
- 重跑结果（`repro.json` → `e04_scene_bug_first_run_vs_rerun`）：
  - 29：4 次尝试场景相同的初始状态 0/30 → 30/30；第 1 次和筛选相同 3/10 → 10/10（末端轨迹也相同）；单次成功 22/17/18/18 → 14/17/19/15。
  - 38：0/30 → 30/30；4/10 → 10/10；6/8/9/7 → 11/12/12/8。
- CPU 复现（`python -m latent_checks scenebug` → `outputs/report/scene_bug.json`）：初始状态 0 的 4 次 reset，latent_m1 的做法下列表长度 1/2/3/4，29 的柜子相对第 1 次挪了 2.15/1.97/0.41 cm，38 的炉子 0.77/1.70/1.10 cm；latent_m1.1 的做法下长度都是 1，位移都是 0。两种做法复现出的场景哈希和 GPU 结果里记的逐个相同。

## M2、M3 核对（04:44–04:51，t-20261126001512-qkjhj-worker-0）

全部用提交后的代码重新生成（`python -m latent_checks screen / smoke / check / repro / scenebug`，`python -m latent_numbers`）。`e04_selection.json` 重新生成前后 sha256 相同。

- **M2 E5.0**（`checks.json` → `groups.e50`）：58 个格子都有结果，58 个通过核对，共 2,900 次，版本都是 `latent_m1`。上一会话没写 M2 的验收，这里补上：通过。
- **M3 E0.4**：
  - 筛选（`groups.e04_screen90`）：90 个格子都通过，900 次（原定 30 个任务的 300 次在其中），版本 `latent_m1`；
  - 正式运行（`groups.e04`）：14 个格子都通过，2,000 次（LIBERO-90 10 × 30 × 4 = 1,200，留出任务 4 × 50 × 4 = 800），版本 `latent_m1`（12 格）和 `latent_m1.1`（29、38）；
  - 状态文件抽查：14 格各前 2 个初始状态的 4 次尝试，112 次，状态数、动作形状都和记录一致；
  - 附带核对：留出任务的第 1 次尝试和 relayout b0h 逐个初始状态 200/200 相同（S1 9、S2 14、O1 0、O2 4）；LIBERO-90 10 格初始状态 0–9 的第 1 次尝试和筛选 100/100 相同，末端轨迹也 100/100 相同。
  - 结论：通过。
- 核对的项目：次数、初始状态、K、种子（第 1 次不重设，第 k 次按公式）、同一初始状态各次尝试的场景哈希和 reset 前 numpy 哈希、条件参数、给策略的指令、颜色修正、版本（按格子：`latent_m1`，29、38 是 `latent_m1.1`；不带 dirty）、模型代码 `demo_swap_m1`、checkpoint、env seed、replan、等待步数、最大步数（新加的一项）、状态文件。
- 冒烟测试的核对（`smoke_check.json`）重新生成，仍然全部 ok。

## M4 报告（04:44–04:53，t-20261126001512-qkjhj-worker-0）

- `outputs/report/REPORT.md`（488 行）由 `python -m latent_md` 生成，代码版本 `latent_m1.1-2-g6ee1aef`。数字来自 `numbers.json`、`checks.json`、`repro.json`、`smoke_check.json`、`e04_selection.json`、`scene_bug.json`、`render_check_m0.json`、`render_check_resume.json`，L2 曲线数据另存 `l2_curve.csv`。写出来的结论在 `outputs/report/conclusions.md`，生成时并进报告第 0 节。
- 内容对照原任务书第 6 节 M4：
  - E5.0：每个候选的专家成功率（2.1 节）；空指令时选中各候选的比例和每种隐藏目标的成功率（2.2 节）；L2 成功率随 |θ| 的表和曲线数据（3 节、`l2_curve.csv`）；补偿专家（3 节）；推荐的 θ 训练和测试范围（第 0 节）。
  - E0.4：每个任务和合计的单次、累计、条件成功率，Beta 拟合，场景分类，失败路径比，时成时败的占比，和 RoboTwin 并排（4.2、4.3 节）；E7 候选（4.4 节）。
  - E0.4 选任务的决定单独一节（4.1 节）：原定 30 个任务的筛选结果、90 个任务的筛选结果、区间内 15 个任务的排序、选中的 10 个和选法（包括 33 因为平局没选上），第 0 节也写了一段。
  - 工具：第 1 次尝试和标准评测的对比（5.1 节）、RoboTwin 数字的复现（5.2 节）、正式运行中发现并修好的场景问题（5.3 节）。
  - 第 6 节是核对表。
  - 结论（第 0 节）逐条回答任务书第 0 节的 3 个问题。
- 结论要点：
  - L1 专家 7 个候选都 ≥ 85%；空指令下 B0 在 bowl 组固定选盘子（46/50），switch 组 0/50，wine 组 5/50，不是均匀猜。
  - L2 合计 97 / 78 / 33 / 10 / 0.3 / 0%（0–90°），补偿专家 45° 和 90° 都是 97%；推荐训练 |θ| 24°–32°，测试 15° 和 45°。
  - E0.4 选出的 10 个任务：累计 45.7% → 74.3%，条件 27.0 / 25.2 / 13.5%，Beta(0.68, 0.78)，时成时败 53.3%（RoboTwin 53.8%）；留出任务累计 13.5% → 20.0%，时成时败 15.0%。失败路径比值 14 个任务里 13 个小于 1，4 个在 0.35–0.70。
  - 工具可靠；场景问题已修，重跑后通过。

## 提交

- 40e8dec（tag `latent_m1.1`）：运行器的场景修正和 2 个回归测试。`scripts/unit_tests.sh` 37 个通过（`logs/m1/unit_tests_resume_fix.log`，打 tag 后又跑一遍：`logs/m1/unit_tests_latent_m1.1.log`）。
- 2084a1c：报告代码 `lib/latent_checks.py`、`lib/latent_numbers.py`、`lib/latent_md.py`，上一会话的 `scripts/move_dirty.sh`；`.gitignore` 加上 `GOAL_resume.md`（和 `GOAL.md` 一样是任务书，不进仓库）。重跑都结束以后才提交。
- 6ee1aef：报告里 L2 合计一行改成一位小数。
- 工作区干净，`git describe` 是 `latent_m1.1-2-g6ee1aef`。没有 push。
- 结束时没有驱动、评测或测试进程在跑，8 张卡显存 3–4 MiB。

# E7.1（任务书 `GOAL_e71.md`，2026-12-03 起）

## M0 环境（2026-12-03 09:30–09:50 UTC，t-20261126023743-psnzm-worker-0）

- `hostname`：**t-20261126023743-psnzm-worker-0**，不是任务书第 3 节写的 qkjhj。8 张 H20，驱动 535.261.03（和 qkjhj 的 `logs/m0/nvidia_smi_before.txt` 相同）。共享盘 `/high_perf_store3/users` 相同。
- GPU（09:30，`logs/e71/m0/gpu_query.csv`、`compute_apps.csv`、`nvidia_smi_before.txt`、`ps_before.txt`）：8 张卡显存 3 MiB、利用率 0%，`--query-compute-apps` 为空。进程表里只有平台的 `keep_gpu_alive_8gpu.py --auto-pause` 和 `codex-proxy.py`，和以前一样。
- `logs/driver.lock` 不存在，没有驱动进程。
- 渲染自检（`scripts/m0_egl.sh`，09:31:06–09:32:07，`logs/e71/m0/m0_egl.log`）：先把 qkjhj 的 `logs/m0/egl_multi_*.txt`、`egl_good_gpus.txt`、`render_check_m0.json` 备份到 `logs/e71/m0/orig_backup/`。
  - GPU 0–5、7：每卡 4 帧都是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，和原来的自检值逐个相同。
  - **GPU 6 不通过**：4 个进程同时跑时 1 帧全黑（0 / 0），3 帧近乎全黑（标准差 1.08、1.01、1.09，腕部 0）。单独再跑两次（`logs/e71/m0/egl_retry_6_{1,2}.txt`）画面接近但不相同：像素和 17990176、17991702（参考值 17989059）。
  - `logs/m0/egl_good_gpus.txt` 现在是 `0 1 2 3 4 5 7`（驱动按它分卡）。这次的结果另存 `outputs/report/render_check_e71.json`；`outputs/report/render_check_m0.json` 换回了 qkjhj 那份；本次的 32 个文本另存在 `logs/e71/m0/`。
  - 这是第 7 节"渲染自检不通过"的情况。09:45 已发消息问用户：建议留在本机、GPU 6 不做任何渲染（评测只用 0–5、7，数据重放只在好卡上渲染，GPU 6 只给 NH 训练用），或者换回 qkjhj。等回复期间先做不渲染的 M1（代码和 CPU 测试）。
- 版本：`$LL` 工作区干净（只有未跟踪的 `GOAL_e71.md`），`git describe` 是 `latent_m1.1-2-g6ee1aef`（6ee1aef）；`code_cf` 干净，`demo_swap_m1`（808064f，detached）。`$CF/code` 是 `ce84a63`，干净，不动。
- 结论：环境可用，但 GPU 6 的渲染不通过，等用户决定。

## 接手、M0 复查（2026-12-03 10:54–11:00 UTC，t-20261126023743-psnzm-worker-0）

- 新会话 10:54 开始，接着上一会话的 M0 / M1。没有收到对 09:45 那条问题的回复。
- GPU（10:54）：8 张卡显存 3 MiB、利用率 0%，`--query-compute-apps` 为空；`logs/driver.lock` 不存在。
- 渲染复查（10:55:28–10:56:16，做法同 `scripts/m0_egl.sh`，每卡同时 4 个进程，结果在 `logs/e71/m0/recheck_1055/`，没有覆盖 `logs/m0/`）：
  - GPU 0–5、7：32 帧的像素和都是 17989059 / 18617173，和参考值相同。
  - GPU 6 仍不通过：4 帧像素和 (1179, 0)、(0, 0)、(763, 0)、(2983, 0)，近乎全黑。单独一个进程（`single_cuda6_egl6.txt`）画面正常，但像素和 17990652 / 18619285，和参考值不同。
  - robosuite 要求 `MUJOCO_EGL_DEVICE_ID` 在 `CUDA_VISIBLE_DEVICES` 里，不能把 EGL 和 CUDA 交叉指定到别的卡（`cross_*.txt`）。`nvidia-smi -q -i 6` 没有 ECC 或行重映射错误。
- GPU 6 的 CUDA 计算正常：同一个 JAX 程序（4096×4096 矩阵的 tanh 链，fp32 和 bf16）在 GPU 5、6、7 上结果的 sha1 相同（`logs/e71/m0/recheck_1055/gpu_compute.txt`）。
- 10:58 再次发消息问用户（第 7 节"渲染自检不通过"）：建议留在本机，GPU 6 不做任何渲染（数据重放和评测只用 0–5、7），只给 NH 训练用；另一个选择是换回 qkjhj。等回复期间只做不渲染的工作。

## M1 代码（2026-12-03 11:00–12:10 UTC，t-20261126023743-psnzm-worker-0）

接着上一会话没提交的改动做完、测试、提交。

- **配置挪出 `config.py`**：原有测试 `test_demo_swap.py::test_default_parts_bitwise_equal_to_original` 要求 `contextflow/config.py`、`data.py`、`model.py` 和 ce84a63 逐字相同，上一会话改了 `config.py`，6 个测试报错（`logs/e71/m1/cf_tests_all_dev.log`）。改法：`config.py` 恢复原样（原来的改动存为 `logs/e71/m1/config_py_moved_to_e71_config.diff`），E7.1 的配置放进新文件 `contextflow/e71_config.py`：
  - `E71TrainConfig` 是 `TrainConfig` 的子类，多两个字段 `e71_dir`、`e71_history`；
  - 模型 `E71_MODEL = dataclasses.replace(_B0_MODEL, use_demo=True, ctx_init="pretrained")`；
  - import 时把 `e71_h`、`e71_nh`、`debug_e71`、`debug_e71_b0` 加进 `config._CONFIGS`（`train.py`、`history.py`、测试都 import 它）。
  - `train.py` 的参数报告只对 `E71TrainConfig` 写，其余配置的行为和以前完全一样。
- **重建场景的方式和任务书不同**（第 1.1 节允许的偏离，下面是依据）：
  - 任务书的做法（用 `model_xml` 重置，再 `set_init_state`）不能逐位重现：`python -m e71_data xmlcheck --task 6 --init 0 --attempt 1`（CPU，`outputs/report/e71_xml_reset_check.json`）场景哈希不同，家具位置最多差 4.8e-7 m，第一个策略步的状态就差 3.4e-5，整次尝试最大差 3.43。原因：MuJoCo 写出的 XML 只有 6 位有效数字。
  - 改用和运行器完全相同的 reset：把全局 numpy 状态设成 npz 里存的 `np_rng_before_reset` / `np_rng_pos_gauss`，把 LIBERO 的 `object_property_initializers` 列表截到评测时那次 reset 的长度（构造后长度 n0，加上每次 reset 增加的条数 × 初始状态号；29、38 是 1 + 1·i，其余任务是 0），再 `env.reset()`、`set_init_state`。同一个任务的 30 个初始状态按 0–29、每个 4 次的顺序在一个环境里重放。
  - 上一会话已用 CPU（无相机，物理相同）重放了全部 1200 次尝试（`logs/e71/replay_cpu/task_XX.json`，10:08–10:18）：场景哈希 1200/1200 相同，每一步的状态最大差 0.0，末端轨迹 1200/1200 相同，`done` 只在成功的最后一步出现，1200/1200。
  - 这样不需要第 1.1 节的退路（`regenerate_obs_from_state`）。渲染出的画面是否就是评测时策略看到的，另用两项检查：M2 的 `policycheck`（B0 在重放的画面上给出和 npz 里逐位相同的动作），M5 前的 `e71_repro`。
- **其他补充**：
  - `lib/e71_checks.py`：E7.1 格子的核对（原来的 `latent_checks.check_cell` 会把 branches 当成问题），以及 `e71_repro` 和 E0.4 的比对。核对项写在模块说明里：初始状态 30–49、K = 4、各条件的配置和检查点、`--demo history` / `--branches 1` / `--history none`、颜色修正、版本不带 dirty；每个初始状态所有尝试场景相同，种子按运行器规则（H、R 相同），history_len，上下文记录（第 1 次和 R 分支为空，H 分支是链上最近一次失败，NH 永远为空，B0 没有）；三个格子同一场景哈希相同；B0 格子的设置和 E0.4 相同。
  - `lib/e71_analysis.py`：四个分支的统计、配对检验，以及失败停在哪个子任务（第 1.6 节）。在 E0.4 的 645 次失败上试跑通过（40 s，`outputs/report/e71_subtasks_e04.json`，`logs/e71/analysis/label_e04.log`）：例如任务 77 的 46 次失败都是抓到书没放进去，任务 12 的 37 次里 35 次没抓到碗。
  - `lib/e71_data.py`：渲染时每 50 步检查一次画面不是黑的（和运行器的保护相同）；`policycheck` 命令。
  - `tests/test_e71.py`：上一会话的假环境测试里没有一次成功（`goal_dist=0.05`），断言失败；改成 0.03，3 个初始状态的结果是 S/FFF、F/FFF、F/FFS，各种上下文情况都出现。加了 `e71_checks` 的测试：三种条件的假运行都通过核对，改坏种子、场景、上下文、分支各一处都能查出来。
  - `contextflow/tests/test_e71.py`：`train.py` 的端到端测试改成先训练一个 debug B0（3 步，存第 2 步），再让 debug E7.1 从它初始化（和 e71_h 从 B0 初始化的路径相同），检查参数报告写在检查点目录里、B0 的张量全部载入、新建的只有三个压缩器，并且检查点照常保存。
- 提交：`code_cf` 分支 `e71` 9b92d51；`$LL` 855c36e。
- 单元测试（CPU，在提交后的版本上）：
  - `scripts/unit_tests.sh`：43 个通过（原有 37 个 + E7.1 的 6 个），197 s，`logs/e71/m1/unit_tests_e71.log`（版本 `latent_m1.1-3-g855c36e`、`demo_swap_m1-1-g9b92d51`）。
- **JAX 持久编译缓存的问题**（12:10–12:25）：第一次在提交后的版本上跑 `code_cf` 全部测试（`logs/e71/m1/cf_tests_e71.log`），`test_train_debug_e71` 里第二段训练（debug E7.1 从 debug B0 初始化）第 0 步损失就是 NaN，随后进程因堆损坏（`corrupted double-linked list`）退出。查的过程：
  - 单独跑这个测试两次（`cf_train_debug_iso1.log`、`iso2.log`）都是 NaN，第二次段错误；第一段训练的损失（2.2026、2.2142、2.4525）也和上午那次（1.9553、2.1521、2.4118）不同。
  - 在测试之外照 `train.py` 一步步做（`.cache/tmp/nan_debug*.py`）：初始化后的参数有限、和检查点逐个相同；第一批数据有限；jit 的训练步（带或不带 donate）损失 6.6978，都正常。
  - 区别在于 `train.main` 会打开 JAX 的持久编译缓存（`~/.cache/jax`，HOME 是共享的 `/high_perf_store3/users/fuhu`，里面有 11 月以来别的机器写的条目）。把 HOME 换成空目录再跑（`cf_train_debug_iso3_freshcache.log`）：两段训练都正常（1.9553、2.1521、2.4118；6.6978、2.2404、10.3540），通过。所以是从共享缓存里载入的 CPU 可执行文件算错了。
  - 处理：`scripts/e71_cf_tests.sh` 每次用 `$LL/.cache/` 下新建的空 HOME；`test_train_debug_e71` 另外检查两段训练存下的参数全部有限。训练脚本 `scripts/e71_train.sh` 给每个模型单独的 HOME（`$LL/.cache/home_e71_h`、`home_e71_nh`），缓存从空开始，两个训练不共用。共享缓存里的旧条目没有动。
  - 这个问题只出在 CPU 测试；第一次全量测试里原有的 `test_contextflow.py` 也通过了，只是数值受了缓存影响（换空缓存后 debug 训练的损失从 2.2021 变成 1.9548）。
- 另外两个新文件（`code_cf`）：
  - `contextflow/e71_step0.py`：第 1.2 节的第 0 步核对（见 M3）。开发时在 GPU 0 上用 libero4 的 32 帧试跑（`logs/e71/m3/step0_libero4_dev2.json`，版本 `demo_swap_m1-1-g9b92d51` 加未提交的这个文件）：B0 的 batch 16 和 batch 32 逐位相同，E7.1 结构空上下文和 B0 逐位相同（损失、动作最大差都是 0.0）；给一个真实上下文时损失最大差 8.3、动作最大差 1.86，说明比较的确实是两个不同的计算。
  - `contextflow/e71_probe.py`：第 1.4 节的离线探针，等检查点。
- 提交和 tag：
  - `code_cf`（分支 `e71`）：9b92d51（模型代码和测试），236bf65（第 0 步核对、探针、测试补充）。tag `e71_m1` 打在 236bf65。
  - `$LL`：855c36e（运行器、格子、统计、核对、数据、分析、测试），e3bad5d（训练和 GPU 脚本、`xmlcheck`、`policycheck`、测试脚本的空 HOME）。tag `e71_m1` 打在 e3bad5d。
- 在打 tag 的版本上的测试：
  - `scripts/unit_tests.sh`：43 个通过（原有 37 + 新 6），202 s，`logs/e71/m1/unit_tests_e71_m1.log`（`latent_m1.1-4-ge3bad5d`）。
  - `scripts/e71_cf_tests.sh`：`pytest contextflow/tests` 49 个通过（原有 33 + 新 16），1029 s，`logs/e71/m1/cf_tests_e71_m1.log`（`demo_swap_m1-2-g236bf65`）。
- 第 4 节测试要求的对照：
  - 上下文函数对完整尝试和 `demo_arrays` 逐位相同（T = 400、237、31、5，也包括 float64 的运行器记录）；存 8 帧的失败尝试和完整尝试给出相同的上下文：`test_attempt_context_equals_demo_arrays`、`test_stored_8_frames_give_the_same_context`。
  - 数据集：上下文只来自同一场景的失败，只读训练划分，留出任务会报错，比例和 0.5 / 0.2 / 0.3 差 < 0.015（2 万个样本），H 和 NH 每个样本的目标帧相同：`test_dataset_*`。
  - 运行器：交给策略的数组就是策略当时的输入，R 分支和第 1 次尝试为空，上下文是链上最近一次失败；没有 `set_history_arrays` 的策略结果和 `latent_m1.1` 的运行器逐位相同（结果文件和状态文件）：`tests/test_e71.py`。原有 37 个照样通过。
  - 策略：设过历史再设空历史，KV 缓存逐位回到空上下文：`test_history_policy_cache_and_context_choice`。
  - debug 配置（fp32）空上下文和 B0 结构（同权重）的输出差：损失 1.43e-6、动作 4.77e-7，< 1e-5：`test_empty_context_equals_b0_fp32`。
- 结论：M1 通过。
- 12:47 现在的状态：M2 起都要渲染（数据重放、`policycheck`、`e71_repro`、评测），GPU 6 的问题还没有回复，先不做。
- 12:47–12:49 在 tag `e71_m1` 上把 libero4 的第 0 步核对正式跑了一遍（`scripts/e71_gpu_job.sh 0 python -m contextflow.e71_step0 --data libero4`，GPU 0，只算不渲染）：`outputs/report/e71_step0_libero4.json`，B0 batch 16 对 32、E7.1 空上下文对 B0 的损失和动作最大差都是 0.0，带上下文的对照动作最大差 1.86，`ok: true`。M3 正式的核对用 E7.1 训练数据的第一批（`--data e71`），等 M2 数据。
- 等用户回复 GPU 6 怎么处理（12:50）。

## 用户决定：GPU 6 不做渲染（2026-12-03 16:51 UTC 收到，t-20261126023743-psnzm-worker-0）

- 回复原文要点：qkjhj 已经释放，不换机器，就在本机做。GPU 6 不做任何渲染：数据重放、`policycheck`、`e71_repro` 和评测只用 0–5、7；训练照第 3 节，H 用 0–3，NH 用 4–7（GPU 6 的 CUDA 计算已验证正常，`logs/e71/m0/recheck_1055/gpu_compute.txt`）。
- 执行方式：
  - 渲染的任务都显式给出 GPU：`e71_data run --gpus "0 1 2 3 4 5 7"`；`policycheck` 用 GPU 3；驱动按 `logs/m0/egl_good_gpus.txt`（`0 1 2 3 4 5 7`，09:32 写的）分卡，评测和 `e71_repro` 不会分到 GPU 6。
  - 训练：`scripts/e71_train.sh e71_h 0,1,2,3`、`scripts/e71_train.sh e71_nh 4,5,6,7`，只算不渲染。
  - 结果文件里都记了 `MUJOCO_EGL_DEVICE_ID`，核对时确认没有 6。
- 16:51 检查：8 张卡显存 3 MiB、利用率 0%，没有计算进程；`logs/driver.lock` 不存在；`$LL` 和 `code_cf` 都是 `e71_m1`，没有未提交的已跟踪文件。

## M2 数据（2026-12-03 16:52 起，t-20261126023743-psnzm-worker-0）

- 开跑前的小改动（提交 b1f8c96，`e71_m1-1-gb1f8c96`）：`e71_data` 每个任务记下颜色修正（`render_mode()`、各类纹理色彩空间的个数，和评测结果文件头里的两项相同）和 GPU，`check` 拿它们和 E0.4 结果文件比，并确认没有在 GPU 6 上渲染；`task` 命令加了 `--out`、`--max_inits`，用于冒烟测试。
- 冒烟测试（16:52–16:53，`logs/e71/data_smoke/`，数据写在那里，不进 `data/e71`）：任务 29 初始状态 0–1（GPU 3，有 sampler 列表的那种场景）、任务 77 初始状态 0（GPU 5），共 12 次尝试带渲染重放，全部通过（场景哈希、每步状态差 0.0、末端轨迹、`done`），`colorspace_linear`，文件格式和大小对。
- 16:54:35 起正式生成：`python -m e71_data run --gpus "0 1 2 3 4 5 7"`（`logs/e71/data/run.log`，每个任务的日志 `logs/e71/data/task_XX.log`）。10 个任务各一个进程，GPU 0、1、2 各两个（6 和 49、11 和 59、12 和 77），3、4、5、7 各一个，没有用 GPU 6。版本 `e71_m1-1-gb1f8c96`。
- **画面就是 B0 当时看到的**（`policycheck`，GPU 3，16:55–16:57，`logs/e71/m2/policycheck.log`）：重放 E0.4 的一次尝试（第 k ≥ 2 次，策略 key 已知），把重放出的画面和状态在每个查询步交给 B0（配置 b0、检查点 29999、bf16，key 设成那次尝试的种子），和 npz 里存的策略动作比：
  - 任务 6 初始状态 0 第 2 次（成功，231 步）：47 次查询的动作全部逐位相同（最大差 0.0），`outputs/report/e71_policy_check_t06_i00_a2.json`；
  - 任务 49 初始状态 0 第 3 次（失败，400 步）：80 次查询全部逐位相同，`outputs/report/e71_policy_check_t49_i00_a3.json`。
  - 输入差一个像素，bf16 的动作就会不同，所以这说明重放的画面、状态和 E0.4 在 qkjhj 上给 B0 的逐位相同，本机的 GPU 推理也和 qkjhj 逐位相同。
- **发现：渲染用的 GPU 编号和 CUDA / nvidia-smi 的编号不是同一套**（16:57–17:01，`logs/e71/m0/egl_map/`）：
  - robosuite 渲染时取 `eglQueryDevicesEXT()` 列表里第 `CUDA_VISIBLE_DEVICES` 个设备（`robosuite/renderers/context/egl_context.py`）。本机 EGL 列表按 `/dev/dri/cardN` 排，而 card 号和 PCI 顺序是倒着成对的。直接查每个 EGL 设备的 DRM 文件（`egl_map.py` → `egl_map.json`，只查列表，不建显示和上下文）：EGL 0–7 依次是 nvidia-smi 的 6、7、4、5、2、3、0、1。
  - 所以 M0 自检里不通过的"GPU 6"（`CUDA_VISIBLE_DEVICES=6 MUJOCO_EGL_DEVICE_ID=6`，即 EGL 设备 6）在物理上是 nvidia-smi / CUDA 的 GPU 0（PCI 65:02.0），不是 nvidia-smi 的 GPU 6。数据生成期间 nvidia-smi 的 GPU 0 一直是 3 MiB、0%，和这一点相符。
  - 对用户决定的影响：所有渲染都按自检时的写法（`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，k ∈ {0–5, 7}），自检不通过的那个渲染设备（EGL 6）从来不用，决定的本意不变，做法不用改。
  - 用户允许训练用"GPU 6"的前提是这块卡的 CUDA 计算正常。出问题的物理卡其实是 CUDA 0（H 的四张卡之一），所以把计算检查在 8 张卡上都做了一遍（`gpu_compute_all8.txt`，16:58）：fp32、bf16 两个结果的 sha1 在 8 张卡上全部相同。前提对实际那块卡也成立，训练照原计划（H 用 0–3，NH 用 4–7）。
- 17:08–17:16 10 个任务先后结束，都是 exit 0（`logs/e71/data/run.log`）。每个任务 532–1293 s。
- 核对（`python -m e71_data index`、`check`，17:16–17:17，`outputs/report/e71_data_check.json`，`ok: true`）：
  - 重放：1200/1200 次尝试全部通过。场景哈希 1200/1200 和结果文件相同，每个策略步之前（和最后）的仿真状态和 `aK_states` 的最大差 0.0（要求 < 1e-8），末端轨迹 1200/1200 和 `eef_path` 相同，`done` 只在成功的最后一步出现 1200/1200，reset 前的 numpy 哈希和步数 1200/1200 对得上。
  - 颜色修正：10 个任务的 `render` 都是 `colorspace_linear`，纹理色彩空间的个数和 E0.4 结果文件头逐个相同。渲染用的 GPU 是 0、1、2、3、4、5、7（按自检时的编号），没有 6。版本都是 `e71_m1-1-gb1f8c96`。
  - 个数和 E0.4 结果文件重新数的一致：300 个场景，总失败 / 时成时败 / 总成功 = 77 / 160 / 63；成功 555 次、失败 645 次；时成时败场景里成功 303 次、失败 337 次。
  - 目标轨迹的帧数 104,146。任务书写的 103,591 是 E0.4 记录里 `steps` 的和；成功那次 `steps` 是最后一步的下标，实际执行了 `steps + 1` 个策略步，所以帧数多 555，104,146 = 103,591 + 555。
  - 按划分：训练（初始状态 0–26）270 个场景，68 / 148 / 54，成功 491 次（93,463 帧，其中时成时败场景里 275 次），失败 589 次（时成时败场景里 317 次）；验证（27–29）30 个场景，9 / 12 / 9，成功 64 次（10,683 帧，时成时败场景里 28 次），失败 56 次（时成时败场景里 20 次）。测试场景（30–49）不在数据里。
  - 占用：32.93 GB（目标轨迹 31.36 GB，失败尝试 1.57 GB），在 40 GB 以内。
- 缩略图（`python -m e71_data thumbs`，`outputs/report/e71_thumbs/`）：任务 6 初始状态 0 第 2 次、任务 49 初始状态 0 第 1 次，各取第 0、1/4、1/2、3/4 和最后一帧，上排俯视、下排腕部。看过：画面正常，方向和评测时一样（旋转 180°，机器人在上方），任务 6 最后一帧下层抽屉拉开，任务 49 番茄酱罐最后在篮子里。
- 结论：M2 通过。

## M3 训练（2026-12-03 17:18 起，t-20261126023743-psnzm-worker-0）

- **第 0 步核对**（17:18–17:20，GPU 0，`scripts/e71_gpu_job.sh 0 python -m contextflow.e71_step0 --data e71`，`outputs/report/e71_step0.json`，`code_cf` `e71_m1`）：
  - 一批 32 个样本取自 E7.1 训练数据的第 0–31 号（`E71Dataset(history=False)`，即 NH 的空上下文；H 的目标帧和它相同），固定噪声和时间，不做图像增强。
  - 误差基准：B0 自己把前 16 个样本放在 batch 16 和 batch 32 里算，损失和动作的最大差都是 0.0。本机 XLA 设了 `--xla_gpu_autotune_level=0`（平台给的环境变量），算子选择固定，所以没有任务书预计的 bf16 差别。
  - 新结构（B0 权重 + 随机初始化的三个压缩器）空上下文对 B0：32 个样本的损失和动作最大差都是 0.0，平均损失都是 0.114136。不超过基准的 10 倍（0 ≤ 10 × 0），通过。
  - 对照：同一批样本给一个真实上下文（libero4 task_100 ep_00 的示范格式），损失最大差 7.68、动作最大差 1.82。所以上面的 0 不是拿 B0 和自己比。
  - libero4 的 32 帧（`e71_step0_libero4.json`）结果相同（0.0 / 0.0，对照 1.86）。
- 启动前提交 e65aac9（`e71_train.sh` 把版本另写到 `outputs/checkpoints/<配置>/run_versions.txt`，因为 `train.py` 要求 `run/` 目录事先不存在）。
- 17:21:03 两个模型同时启动（照 `contextflow/train.py` 开头的例子，`--fsdp_devices 4`，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`）：
  - `setsid nohup bash scripts/e71_train.sh e71_h 0,1,2,3 >> logs/e71/m3/train_e71_h.log 2>&1 < /dev/null &`
  - `setsid nohup bash scripts/e71_train.sh e71_nh 4,5,6,7 >> logs/e71/m3/train_e71_nh.log 2>&1 < /dev/null &`
  - 版本：`code_cf` `e71_m1`（分支 `e71`），`$LL` `e71_m1-2-ge65aac9`，都不带 dirty。JAX 编译缓存各用各的空目录（`$LL/.cache/home_e71_h`、`home_e71_nh`）。
- 启动后的记录（两个日志相同的地方）：
  - 数据集：训练划分 270 个场景（68 / 148 / 54），成功 491 次；历史样本的目标帧 62,711 帧（训练集时成时败场景的成功尝试），E0.4 无历史样本 93,463 帧，libero4 36 个任务 1,516 条 251,068 帧；可当上下文的失败 317 次（时成时败场景）。320,000 个样本序号（10k 步 × 32）里三类各 159,946 / 63,698 / 96,356 个 = 0.4998 / 0.1991 / 0.3011。
  - 第 1 批：13 / 7 / 12 个样本，目标帧摘要 H 和 NH 都是 `218913cd76d92ac1`。
  - 参数报告（`outputs/checkpoints/e71_h/run/param_report.json`、`e71_nh/run/param_report.json`）：从 B0 载入 51 个张量（3,353,433,872 个值），B0 检查点里没有没用上的张量，没有形状不符；新建 251 个张量（143,181,824 个值），全在三个压缩器里：`demo_image_comp` 121、`demo_state_comp` 65、`demo_action_comp` 65。
  - 第 0 步：H 损失 0.6656（梯度范数 34.4），NH 0.0875（0.41）。H 一半样本带上下文，压缩器是随机初始化的，给出的上下文 token 是噪声，所以开始时损失高；空上下文时两者相同（上面的核对）。第 50 步 H 0.3079、NH 0.1183。梯度按 AdamW 的设置裁到范数 1。
  - 速度：第 0–90 步约 2.9–3.2 s/步（tqdm），预计 8 小时左右，在第 3 节的估计（2.5–3 s/步）附近，没有慢一倍。
- 17:31–17:34 训练期间先做了一次 `e71_repro` 的预跑（不算 M5 的正式核对；GPU 1，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，平台设了 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，训练每卡只占 35 GB，放得下）：参数和 `python -m cells args e71_repro/k1/libero_90/6` 相同，只把 `--out_dir` 换成 `logs/e71/m5_prelim/e71_repro`。任务 6 初始状态 0–4 的第 1 次尝试和 E0.4 逐个相同：成败、步数、查询次数、结束原因、场景哈希、reset 前 numpy 哈希、第一次合夹爪、末端轨迹，5/5。版本 `e71_m1-2-ge65aac9` / `e71_m1`。正式的 `e71_repro` 在 30 个格子开跑前用同一个版本再跑一次。
- 17:35–17:55 训练期间写好并提交了报告和分析代码（`$LL` 2d4039f、291f27c，`e71_m1-4-g291f27c`）：
  - `lib/e71_report.py`：把 M0 的记录从 `logs/e71/m0/` 抄进 `outputs/report/e71_m0.json`，从训练日志抽出损失曲线、速度、样本类别、H 和 NH 的目标帧摘要（`e71_train_curves.json`），汇总全部数字到 `numbers_e71.json`，画图，生成 `REPORT_E71.md`。在 M0–M3 已有的结果上试跑过。
  - `lib/e71_checks.py` 加了一项：H 分支里前面各次都成功、上下文为空的那次尝试，必须和 R 分支的同一次逐位相同（同一模型、种子、场景、空上下文）。这能在真实评测里查出 R 分支是否沿用了 H 分支的缓存。
  - `lib/e71_analysis.py` 修了一个 bug：子任务标签原来按（任务、初始状态、第几次）存，三个条件的同名尝试会互相覆盖；改成连条件一起作键。加了一个用假环境结果测统计的测试，`tests/test_e71.py` 7 个通过。
- 离线探针的帧（`probe_items` 不加载模型试跑）：验证集 30 个场景里时成时败的 12 个，成功尝试共 5,993 帧；每一帧都找得到 (b)（同一任务另一个验证场景的失败）。
- 第 5000 步的探针设成检查点写完后自动在 GPU 4 上跑（`logs/e71/m4/probe_5000.log`）；训练只占每卡 35 GB，放得下。
- 17:48 第 441 步，约 2.9 s/步。第 400 步损失 H 0.0567、NH 0.0566，H 开头的高损失已经降下来。
- 17:50 记录：上面这段进度第一次被我误写到了 `$ZW/PROGRESS.md`（那条命令里 `cd … && … &` 把 `cd` 一起放进了后台，后面的 `cat >> PROGRESS.md` 在工作区根目录执行）。这个文件是 17:49 新建的，里面只有这 7 行，原来不存在。已把内容移到这里，删掉了 `$ZW/PROGRESS.md`。以后后台命令都用绝对路径，不和 `cd` 连写。
- 18:00–18:55 报告代码补充并提交（`e71_m1-7-g…`）：问题 4 用按场景重抽样的差值区间判断（同一场景的几对不独立，单个比例的 Wilson 区间偏窄）；探针的结论按区间是否跨 0 写；加了"实施中的决定和偏离"一节；加了 B0 在 E0.4 场景上重复失败的参考值（274/344 = 79.7%，多子任务的任务 154/224 = 68.8%）。用假数据把整份报告生成了一遍（`.cache/tmp/fake_rep/`），格式没有问题。
- M5 的队列文件已备好：`logs/e71/queue_e71_repro.txt`（`e71_repro`）和 `logs/e71/queue_e71.txt`（30 个格子，H 在前，它最长）。
- 18:46 训练到第 1600 步，约 2.9 s/步，没有 NaN；第 1550 步损失 H 0.0541、NH 0.0539。
- 21:40 前后两个模型都存了第 5000 步的检查点（`outputs/checkpoints/e71_{h,nh}/run/5000`，各 32 GB）。
- 21:43 第 5000 步的探针自动启动后报错退出：`loss_given` 返回的是每个样本每一步的损失 [32, 50]，探针按每帧一个数存。改成每帧对 50 步取平均（和训练的损失一样），`code_cf` 提交 a05e24a（`e71_m1-1-ga05e24a`）。
- 21:46–21:58 重跑探针，但它和 NH 的训练共用 GPU 4，NH 从 2.9 s/步降到 6.3 s/步，探针自己约 1 帧/s。为了不拖慢训练，21:58 停掉了探针（672/5993 帧，没有写结果）。两个探针都改到训练结束后在 GPU 6 上跑（只算不渲染；评测的 JAX 用 CUDA 0–5、7）。NH 在 21:44–21:58 这段的速度受了影响，报告里的速度用中位数。
- **训练结束**（`python -m e71_report curves` → `outputs/report/e71_train_curves.json`）：
  - e71_h：12-04 01:52:33 exit 0；e71_nh：01:57:39 exit 0。两个都只留了第 5000 和 9999 步的检查点（各 32 GB），没有 NaN。
  - 速度：第 51–201 步 H 3.27、NH 3.04 s/步；全程中位数都是 3.03 s/步；从第 1 批到最后 8.49 / 8.57 小时。在第 3 节的估计附近（没有慢一倍）。
  - 损失（每 50 步的平均）：第 0 步 H 0.6656、NH 0.0875；第 0–450 步平均 0.1473 / 0.0700；第 4500–5000 步 0.0437 / 0.0434；第 9500–9999 步 0.0313 / 0.0314。
  - 样本类别：训练正好用了一遍 320,000 个样本序号，三类 159,946 / 63,698 / 96,356 = 0.4998 / 0.1991 / 0.3011。按批累计的计数到第 10,001 批（最后一步之后取出、没用来训练）是 159,958 / 63,704 / 96,370，多出的正是第 10,001 批的 32 个。
  - H 和 NH 的目标帧摘要 201/201 次相同（第 1 到 10,001 批，每 50 批一次）。
  - 结论：M3 通过（参数报告、第 0 步核对、两个模型训完 10k 步）。

## M4、M5（2026-12-04 01:55 起，t-20261126023743-psnzm-worker-0）

- 01:54:59 两个探针同时启动：第 5000 步在 GPU 2，第 9999 步在 GPU 3（`logs/e71/m4/probe_{5000,9999}.log`，`code_cf` `e71_m1-1-ga05e24a`）。
- 01:54:59 正式的 `e71_repro`：`python -m driver --queue logs/e71/queue_e71_repro.txt --per_gpu 3 --log_dir logs/e71/eval`（`logs/e71/driver_repro.log`），GPU 0，01:56:46 结束。`python -m e71_checks repro` → `outputs/report/e71_repro.json`：任务 6 初始状态 0–4 的第 1 次尝试和 E0.4 逐个相同 5/5（成败、步数、查询次数、结束原因、场景哈希、reset 前 numpy 哈希、第一次合夹爪、末端轨迹），`ok: true`。版本 `e71_m1-7-g9698bee` / `e71_m1-1-ga05e24a`，不带 dirty。
- 02:00:26 起跑 30 个格子：`python -m driver --queue logs/e71/queue_e71.txt --per_gpu 3 --log_dir logs/e71/eval`（`logs/e71/driver_e71.log`），GPU 0–5、7（`logs/m0/egl_good_gpus.txt`），每卡最多 3 个进程，版本和 `e71_repro` 相同。到 02:01:06 先起了 21 个（10 个 H、10 个 NH、1 个 B0）。格子跑完之前不改两个仓库里任何已跟踪的文件。
- 02:00–03:16 30 个格子全部跑完（`logs/e71/driver_e71.log`：03:16:41 `driver end: 30/30 cells have results`），每个格子 exit 0、一次就写出结果，没有重试。
- **M5 核对**（03:20，`python -m e71_checks cells` → `outputs/report/e71_checks.json`，`ok: true`）：
  - 30/30 个格子有结果、30 个通过，共 3,000 次尝试（h 1,400、nh 800、b0 800），没有跨格子的问题。
  - 每个格子：初始状态 30–49、K = 4、env seed 7、replan 5、等待 10 步、最多 400 步，配置和检查点按条件（h：e71_h/run/9999，nh：e71_nh/run/9999，b0：B0 29999），`--demo history`、`--branches 1`、`--history none` 按条件，`--save_states 1`，颜色修正，指令是任务原文；每个初始状态的所有尝试场景哈希和 reset 前 numpy 哈希相同；种子按运行器规则（第 1 次不重设，第 k 次按公式，H 和 R 相同）；history_len；上下文记录（第 1 次和 R 为空，H 是链上最近一次失败及其步数，NH 永远为空，B0 没有）；状态文件抽查。
  - 三个条件同一（任务、初始状态）的场景哈希相同：10/10 个任务。
  - H 分支里上下文为空的尝试（前面各次都成功）和 R 分支的同一次逐位相同：340/340。R 分支没有沿用 H 分支的缓存。
  - B0 格子的检查点、配置、seed、replan、等待步数、最多步数、渲染方式、纹理色彩空间、指令和 E0.4 相同。
  - 版本只有一种：`e71_m1-7-g9698bee` / `e71_m1-1-ga05e24a`，和 `e71_repro` 相同，不带 dirty。渲染设备（自检编号）0–5、7，没有 6。
  - 结论：M5 通过。
- **M4 探针**（01:55–03:30，`outputs/report/e71_probe_{5000,9999}.json`，和评测同时跑，所以慢：9999 步 4,717 s，5000 步 5,691 s）：验证集 12 个时成时败场景、5,993 帧。
  - 第 5000 步：(a) 0.07410、(b) 0.07410、(c) 0.07339；(b) − (a) = −0.00000 [−0.00001, +0.00001]，(c) − (a) = −0.00071 [−0.00111, −0.00043]。
  - 第 9999 步：(a) 0.08663、(b) 0.08661、(c) 0.08313；(b) − (a) = −0.00002 [−0.00006, +0.00003]，(c) − (a) = −0.00350 [−0.00548, −0.00222]。
  - 同一场景的失败和别的场景的失败给出的损失一样；空上下文反而更低，差距随训练变大；验证场景上的损失从第 5000 步到第 9999 步升高。
  - 结论：M4 完成。
- **M6 分析和报告**（03:20–03:45）：
  - `python -m e71_analysis label --cells e71`（`logs/e71/analysis/label_e71.log`，30 个格子的全部失败，每格 9–25 s）和 `--cells e04`（参考，用提交后的代码重新生成）→ `outputs/report/e71_subtasks.json`、`e71_subtasks_e04.json`。
  - `python -m e71_analysis stats` → `outputs/report/e71_stats.json`；`python -m e71_report all` → `numbers_e71.json`、`e71_branch_curves.csv`、`e71_figures/`、`REPORT_E71.md`（`$LL` 67a3790）。
  - 主要结果（200 个测试场景，4 次内累计）：H 177（88.5%），R 184（92.0%），NH 177（88.5%），R0 148（74.0%）。第 1 次：H/R 67.0%（同一次），NH 65.0%，R0 44.0%。
  - 配对检验（4 次内）：H 对 R，H 独有 3、R 独有 10，p = 0.092；H 对 NH，11 对 11，p = 1.000；NH 对 R0，46 对 17，p < 0.001；H 对 R0，44 对 15，p < 0.001；R 对 NH，16 对 9，p = 0.230。
  - 重复失败（相邻两次都失败时停在同一子任务）：H 87/113（77.0%），R 75/91（82.4%），NH 82/105（78.1%），R0 204/236（86.4%）；H − R = −5.4 个百分点 [−17.2, +5.6]（按场景重抽样）。
  - G4（H 的 4 次累计高于 R、p < 0.05、并且高于 NH）：没有达到。
  - 这是任务书第 0 节预先写的风险：H ≈ NH。提升来自用自己的成功微调（NH 比 R0 高 14.5 个百分点），给模型看前一次失败没有在这之上再提高。没有为了让 H 赢去改设计。
- 占用：`data/e71` 31 GiB，`outputs/checkpoints/e71_h` 63 GiB、`e71_nh` 61 GiB，合计约 155 GiB（166 GB），在 200 GB 以内。
- 03:39–03:53 在最后的版本上重跑了单元测试：`scripts/unit_tests.sh` 44 个通过（原有 37 + E7.1 7，199 s，`logs/e71/m6_unit_tests.log`，`e71_m1-8-g67a3790`；之后两次提交只改了报告代码 `lib/e71_report.py`，测试不涉及）；`scripts/e71_cf_tests.sh` 49 个通过（1008 s，`logs/e71/m6_cf_tests.log`，`e71_m1-1-ga05e24a`）。
- 报告最后由 `python -m e71_report all` 在 `e71_m1-9-gfc67abc` 上生成（03:39），报告里的结果数字都从 `outputs/` 下的文件读出：M0 和 M1 测试的记录、训练日志的曲线和速度先抄进 `outputs/report/e71_m0.json`、`e71_train_curves.json`。
- 只读目录核对（04:00）：`contextflow_pi05`、`embodied_icl`、`layout_test`、`demo_swap`、`video_icl`、`icl`、`cf_official`、`critic`、`paper_icml2027`、`outputs` 里没有 12-03 09:19 以后改过的文件。`relayout`、`cappro`、`reports` 里有，查过都是别的会话的训练日志、检查点、git tag 和进度报告（例如 `relayout/logs/train_rl_cpl_s43.log`、`cappro/code/.git/refs/tags/cappro_m6`、`reports/progress_20261203/`），E7.1 没有往这些目录写过东西。
- 缓存：M1 时有两次 CPU 测试（上一会话 10:04–10:09、我 11:44–11:50）还没把 HOME 换成 `$LL/.cache`，`train.main` 打开的 JAX 编译缓存往共享的 `/high_perf_store3/users/fuhu/.cache/jax` 写了 6 个文件（10:08–10:09、11:47–11:48），不符合"缓存放 `$LL/.cache`"。04:00 把这 6 个文件挪到了 `$LL/.cache/moved_from_home_jax/`（清单在 `moved.txt`，可以挪回去），共享缓存里其余 67 个旧文件没动。之后所有测试和训练都用 `$LL/.cache` 下单独的 HOME。
- 结束时（04:01）：8 张卡显存 3 MiB、利用率 0%，没有 E7.1 的进程，`logs/driver.lock` 不存在。`$LL`（`e71_m1-9-gfc67abc`）和 `code_cf`（分支 `e71`，`e71_m1-1-ga05e24a`）工作区干净，没有 push。
- 结论：M0–M6 全部通过，报告 `outputs/report/REPORT_E71.md`。M7（可选）没有做。
