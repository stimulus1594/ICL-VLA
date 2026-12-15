# latent_e51 执行记录（E5.1 数据准备）

任务书：`GOAL.md`。路径记法 `$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LL=$ZW/libero_latent`（只读），`$CF=$ZW/contextflow_pi05`（只读），`$E51=$ZW/latent_e51`，`$R=$E51/ll`。时间都是 UTC，主机是 t-20261129233922-d9r42-worker-0（下面简称 d9r42）。

## 开始前（2026-12-03 17:29–17:40，d9r42）

- 读了 `$LL/PROGRESS.md` E7.1 部分的"重建场景的方式"和"JAX 持久编译缓存的问题"两段：
  - 用 `model_xml` 重建场景不能逐位重现（XML 只有 6 位有效数字），E7.1 改用运行器自己的 reset（numpy 状态 + 截断 `object_property_initializers`）。本任务只跑运行器，不重建场景；场景是否相同用结果里的场景哈希核对。
  - 共享的 `~/.cache/jax` 里有别的机器写的 CPU 可执行文件，E7.1 的 CPU 测试从里面载入后算出 NaN。评测本身不开持久缓存（只有 `contextflow/train.py` 开，JAX 0.5.3 的 `jax_compilation_cache_dir` 默认是 None），本任务另外把 HOME 设成 `$R/.cache/home`（见"搬家"），不会碰到共享缓存。
- E7.1 还发现 EGL 设备编号和 CUDA 编号不是同一套（psnzm 上 EGL 0–7 是 nvidia-smi 的 6、7、4、5、2、3、0、1）。本任务的渲染一律按自检时的写法 `CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，自检和评测用的是同一个渲染设备，所以自检结果对评测有效。

## 代码的两个 clone（17:31，d9r42）

- `git clone --no-hardlinks $LL $R`，`git -C $R checkout -b e51 e71_m1`：`$R` 在 `e51` 分支，HEAD e3bad5d（tag `e71_m1` 是附注 tag 823b150，指向 e3bad5d）。
- `git clone --no-hardlinks $CF/code $R/code_cf`，`git -C $R/code_cf checkout --detach demo_swap_m1`：808064f（`git describe` 是 `demo_swap_m1`），工作区干净。没有用 `$LL/code_cf`。
- 用 `--no-hardlinks`：本地 clone 默认用硬链接共享对象文件，会改动 `$LL` 里对象文件的链接数；复制一份更符合只读的要求，内容相同。
- 两个 clone 的 push 地址都设成了 `DISABLED_no_push`（`git remote set-url --push origin DISABLED_no_push`），不可能误推回原仓库。用 clone 不用 worktree，`$CF/code` 的 `git worktree list` 里没有新增条目。
- 原仓库：`$LL` 工作区干净（17:59 时 HEAD 是 045d12e，psnzm 上的 E7.1 会话在继续提交，和本任务无关），`$CF/code` 是 ce84a63，干净。

## 搬家（M1 第一步，17:40–17:58，d9r42）

- 只改路径，单独一个提交 3f46592（`e71_m1-1-g3f46592`）：
  - `env.sh`：照 `$LL/env.sh` 抄，`LL_ROOT=$ZW/latent_e51/ll`，另加只读的 `LL_SRC=$ZW/libero_latent`；`TMPDIR`、`XDG_CACHE_HOME`、`MPLCONFIGDIR` 本来就在 `$LL_ROOT/.cache/` 下，另把 `HOME` 设成 `$LL_ROOT/.cache/home`（新建的空目录）。这样 `~/.cache/jax`、`~/.nv` 之类按 HOME 找的缓存都落在本任务目录里。查过：conda 环境是 Python 3.11，共享 home 下没有 `~/.local/lib/python3.11`，换 HOME 不会少掉任何包；`HF_HOME`、`OPENPI_DATA_HOME` 是显式设的，不受影响。
  - `scripts/*.sh`：都改成 source 自己仓库里的 `env.sh`（按脚本所在目录找）。`m0_egl.sh` 写进 JSON 的说明文字里的 `libero_latent/code_cf` 改成 `code_cf of LL_ROOT`。
  - `lib/cells.py`：`LL` 从 `LL_ROOT` 取（没设时用仓库目录），加 `LL_SRC`；E0.4 的 `e04_selection.json` 从 `LL_SRC` 读（`test_cells_e71_group` 要读它）。
  - `lib/e71_data.py`：`LL` 的默认值从写死的 `$LL` 改成仓库目录（设了 `LL_ROOT` 时行为不变）。
  - 运行器 `lib/multi_attempt.py`、`lib/latent.py` 一个字没改。
- `grep -rn libero_latent lib scripts tests env.sh`：代码里指向 `zero-wam/libero_latent` 的只剩 `cells.LL_SRC` 一处（`env.sh` 里是 `LL_SRC` 的定义）。其余命中都是文档字符串和 E5.0 报告的文字（例如 `multi_attempt.py` 文档里的 `libero_latent/code_cf`、`latent_md.py` 的报告正文），不是路径。
- `scripts/unit_tests.sh`：43 个通过，141 s（`logs/m1/unit_tests_move.log`，17:54–17:57）。
- `latent_checks`、`latent_numbers`、`latent_md`（E5.0 / E0.4 的报告代码）照旧用 `cells.LL`，搬家后它们只会在 `$R` 里找结果、往 `$R/outputs/report` 写。没有把它们改成读 `LL_SRC`，因为它们也往同一个 `LL` 写报告，改了就会写进 `$LL`。本任务不运行它们，只 import `latent_checks` 里的 `header_problems`、`same_trial` 等函数。

## M0 环境（17:52–17:59，d9r42）

- `hostname`：t-20261129233922-d9r42-worker-0（`$R/logs/m0/hostname.txt`），和任务书第 3 节一致。
- GPU（17:52，`logs/m0/gpu_query.csv`、`compute_apps.csv`、`nvidia_smi_before.txt`）：8 张 H20，每张显存 3 MiB、利用率 0%，`--query-compute-apps` 为空。进程表（`ps` 在这个会话里会因 SIGCHLD 崩，改用 `/proc` 列，`logs/m0/proc_list_before.txt`）里和 GPU 有关的只有平台的 `keep_gpu_alive_8gpu.py --auto-pause`（和它的 8 个子进程），按第 3 节不用管。
- `$R/logs/driver.lock` 不存在，没有驱动进程。
- 渲染自检（`$R/scripts/m0_egl.sh`，17:55:25–17:55:34，`logs/m0/m0_egl.log`）：每张卡同时 4 个进程，32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，和参考值相同。8 张卡都通过：`logs/m0/egl_good_gpus.txt` 是 `0 1 2 3 4 5 6 7`，`outputs/report/render_check_m0.json`。
- 版本：`$R` 在 `e51` 分支（从 `e71_m1` 开），提交搬家后 `git describe` 是 `e71_m1-1-g3f46592`，工作区干净；`$R/code_cf` 是 `demo_swap_m1`（808064f），工作区干净。
- 结论：通过。

## M1 代码（18:00–18:16，d9r42）

- 新代码（`$R/lib`，模型代码和运行器都没改）：
  - `cells.py`：`e51_curve`（`l2_t{20,25,35,40}` × 6 个任务，0–49，K = 1）、`e51_repro`（`l2_t30` × 6，0–9，K = 1）、`e51_l1`（bowl 3 个、switch 2 个候选，0–34，K = 2，显式给 `--l1_judge instructed`）、`e51_l2`（训练角度 × 6 个任务 × {B0 K = 3, 补偿 K = 2}，0–34），每格都带 `--save_states 1`；另有 `e51_phase1` = L1 + 复现 + 曲线（第 5 节的顺序）。
    - 实验名用组名（`e51_curve/l2_t25/...`、`e51_l2/l2_t25/...`），这样曲线角度或 30° 以后若和训练角度相同，结果路径也不会撞。
    - `e51_l2` 的角度只从 `outputs/report/e51_theta.json` 读；文件不存在时 `cells("e51_l2")` 和 `cell_args` 都报 `FileNotFoundError`，内容不对（空、重复、非整数）报 `ValueError`；不是训练角度的 `e51_l2` 格子也报错。`e51_l2` 的格子 B0（K = 3，次数多）排在前面。
  - `e51_theta.py`：第 1.2 节的规则。"第一次降到 x%"定义为：按角度从小到大，第一个合计成功率 ≤ x% 的实测点和它前一个点之间线性插值（实测点正好等于 x% 时就是那个角度）。四舍五入用"0.5 进一"（`floor(x + 0.5)`），不用 Python 的 `round()`（它把 28.5 变成 28）。b − a 用插值后、取整前的值比较；(a + b)/2 也用取整前的 a、b 算。训练角度离 15° 或 45° 不到 5° 时抛 `ThetaTooClose`，不写 `e51_theta.json`（结果另存 `e51_theta_rejected.json`），`e51_l2` 就跑不起来。读 E5.1 曲线格子之前先要求它们通过 `e51_checks.check_cell`。
  - `e51_checks.py`：每个格子的协议核对（次数、初始状态、K、种子、条件、颜色修正、检查点、记录的命令行等于格子参数、主机、GPU、版本恰好是 `e51_m1`）、每次尝试的记录、每个 npz（数组形状；执行动作和策略输出及 θ 的关系；各次尝试第一个状态相同；初始状态就是 LIBERO 的）、同一（任务，初始状态）在所有 E5.1 格子和 E5.0 格子里场景哈希相同、第 1 次尝试和 E5.0 逐个比（成功、步数、查询次数、末端轨迹、场景哈希；结束原因、reset 前 numpy 哈希、第一次合夹爪、L1/L2 记录另外报告）、专家成功率 ≥ 85%。复用了 `latent_checks.header_problems`、`same_trial`、`MAX_STEPS`。
  - `e51_index.py`：索引和计数。只索引 `e51_l1`、`e51_l2`（初始状态 0–34）。曲线和复现格子不进索引：它们在训练角度上的第 1 次尝试和 `e51_l2` 的第 1 次尝试是同一条（同一场景、同一随机流），而且有测试场景。L1 在隐藏目标 g 下的角色由每次尝试的 `goal_first_step` 定：目标 = g 的专家成功、途中没满足别的候选；失败 = 途中从没满足 g（满足过别的候选的记 `wrong_goal` 并记下先满足的那个，什么都没满足的记 `none`）；其余（别的专家途中满足了 g、g 的专家先满足了别的候选）不用。L2：目标 = 补偿专家成功，失败 = 不补偿 B0 失败。
  - `e51_report.py`：报告和 `numbers_e51_data.json`；写之前断言计数和从结果文件重算的一致、和索引逐条重数的一致、每格成功数和结果文件一致、训练角度重算一致、复现比较重做一致。它要等全部结果出来才能跑，所以打 tag 后如果还要改它，只会是 `e51_m1` 之后的提交，不影响结果里记的版本。
- CPU 测试 `tests/test_e51.py`（9 个）：角度规则（E5.0 的 6 个点给出 {24, 28, 32}，并且从 E5.0 结果文件读出的 6 个点和 REPORT.md 的数一致；b − a < 6° 的分支；主分支和窄分支各一个离测试角度太近的例子报错，正好 5° 不报错；四舍五入和插值）、格子参数（每个 `e51*` 格子的 K、初始状态、指令、判定、θ、补偿、`--save_states 1`；`e51_theta.json` 不存在时报错）、复现比较（拿 E5.0 `l1_bowl_stove` 的 35 个第 1 次尝试，改一个步数、末端轨迹的一个点、场景哈希、查询次数、缺一个初始状态，都能查出来，而且只报那一项）、索引（假结果含初始状态 0–39：35–39 不进索引，0–29 训练、30–34 验证；L1 每种隐藏目标下目标、失败（选错 / none）、不用分得对；L2 的目标、失败和 θ 的符号；计数）。
- `scripts/unit_tests.sh`：52 个通过（原有 43 + 新 9），139 s（`logs/m1/unit_tests_e51_dev.log`）。
- GPU 冒烟测试（18:08–18:10，不是格子，`logs/smoke_e51/run.sh`，结果在 `outputs/smoke_e51/`，不进 `outputs/eval`）：l1_bowl_plate K = 2（GPU 0）、TS2 θ = 24° B0 K = 3（GPU 1，带开关类初始条件的场景）、TO2 θ = 24° 补偿 K = 2（GPU 2），各 2 个初始状态。用 `e51_checks.check_cell` 核对（把格子的次数临时改成 2）：除了版本（冒烟时是 `e71_m1-1-g3f46592-dirty`）和命令行（次数、输出目录不同），没有别的问题，即真实输出的记录、npz 内容、场景哈希、执行动作和 θ 的关系都和核对代码的预期一致。l1_bowl_plate 初始状态 0、1 的第 1 次尝试和 E5.0 的逐个相同（5 项和另外几项都相同）。另外两个尝试步数碰巧相同（77/77、68/68），查过末端轨迹和动作都不同（种子 30100002、30100102）。
- 用 E5.0 的结果试跑 `e51_checks.check()`（没有 E5.1 结果时）：E5.0 里 350 个（任务，初始状态）的 2,750 条场景哈希全部一致。用假的曲线数字试跑 `e51_theta` 的写文件流程，写到临时目录，没碰 `outputs/report`。
- 提交 211aac4，tag `e51_m1`（附注 tag）。`git describe` 是 `e51_m1`，工作区干净。打 tag 后在这个版本上又跑一遍单元测试（`logs/m1/unit_tests_e51_m1.log`，和第一阶段同时跑，只用 CPU）。
- 结论：通过。

## M2 运行（18:16 起，d9r42）

- 18:16:14 起驱动：`cd $R/lib && setsid nohup python -m driver --queue $R/logs/queue.txt --per_gpu 3 >> $R/logs/driver.log 2>&1 < /dev/null &`（先 source `$R/env.sh`），pid 3921994，锁 `logs/driver.lock`。启动前 8 张卡 3 MiB、0%，没有计算进程；`git describe` 是 `e51_m1`，`code_cf` 是 `demo_swap_m1`。
- 队列 `logs/queue.txt`：第一阶段 35 个格子，按第 5 节先放 `e51_l1` 的 5 个，再放 `e51_repro` 的 6 个和 `e51_curve` 的 24 个，没有 `#end`。

### 第一阶段（18:16:14–18:39:54，24 分钟）

- 35 个格子全部 exit 0、写出结果，每个都是 try 1（`logs/driver.log`）。24 个槽一开始就排满（5 个 L1、6 个复现、13 个曲线），复现格子 18:19–18:21 结束，空出的槽依次给剩下的 11 个曲线格子。
- 中途看结果（只读，不改任何已跟踪文件）：`e51_repro` 的 6 个格子 60/60 个第 1 次尝试和 E5.0 `e50/l2_t30` 逐个相同（成功、步数、查询次数、末端轨迹、场景哈希，另外几项也相同），`check_cell` 都通过；先跑完的 3 个 L1 格子 105/105 相同。正式数字以 M2 核对为准。
- 打 tag 后的单元测试：52 个通过，146 s（`logs/m1/unit_tests_e51_m1.log`，开头一行记的是 `libero_latent e51_m1, code_cf demo_swap_m1`）。

### 定角度（18:40）

- `cd $R/lib && python -m e51_theta`（`logs/e51_theta.stdout.log`）：先用 `e51_checks.check_cell` 核对 24 个曲线格子，都通过，再写 `outputs/report/e51_theta.json`（`ok: true`，规则代码版本 `e51_m1`，`e51_theta.py` 的 sha1 c5ce8519…）。
- 6 个任务合计的成功率（E5.1 补测的 4 个角度每格 50 次，E5.0 的 6 个角度读 `$LL` 的结果）：

  | θ | 0° | 15° | 20° | 25° | 30° | 35° | 40° | 45° | 60° | 90° |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 合计 | 292/300 | 234/300 | **186/300** | **154/300** | 99/300 | **67/300** | **39/300** | 30/300 | 1/300 | 0/300 |
  | % | 97.3 | 78.0 | 62.0 | 51.3 | 33.0 | 22.3 | 13.0 | 10.0 | 0.3 | 0.0 |

  补测的 4 个角度各任务（TS1、TS2、TO1、TO2、bowl-plate、stove）：20° 46/29/22/8/45/36，25° 39/11/17/5/46/36，35° 25/4/9/0/17/12，40° 14/1/7/0/13/4。
- 规则：a 在 25°（51.3%）和 30°（33.0%）之间，a = 25 + (51.33 − 50)/(51.33 − 33.0)·5 = 25.36°；b 在 30°（33.0%）和 35°（22.3%）之间，b = 30 + (33.0 − 30)/(33.0 − 22.33)·5 = 31.41°。b − a = 6.04°，不小于 6°，走 {a, (a + b)/2, b} 这一支：25.36 → 25，28.38 → 28，31.41 → 31。
- **训练角度 {25, 28, 31}**，测试角度 15° 和 45°。离测试角度最近的是 25°（离 15° 10°）和 31°（离 45° 14°），都不少于 5°，不用停下来问。只用 E5.0 的 6 个点时规则给 {24, 28, 32}，补测后 a 往大挪了 1°、b 往小挪了 0.5°。
- b − a = 6.04° 离 6° 的分界只差 0.04°。如果走另一支（m = 28，{24, 28, 32}），结果和只用 E5.0 时一样。规则是事先定好的，照规则取 {25, 28, 31}，不调整。
- 25° 同时是曲线补测的角度：`e51_curve/l2_t25` 和 `e51_l2/l2_t25` 是两个不同的结果路径（实验名就是组名），不会互相覆盖。`e51_l2/l2_t25` 的 B0 第 1 次尝试应该和 `e51_curve/l2_t25` 的初始状态 0–34 逐个相同，M2 核对时顺带比一下。

### 第二阶段（18:41 起）

- 18:41 把 `e51_l2` 的 36 个格子和一行 `#end` 追加到队列（先写临时文件再 `mv`，驱动读队列时不会读到半行；原队列另存 `logs/queue_phase1.txt`）。顺序：B0 不补偿（K = 3，105 次）的 18 个在前，补偿专家（K = 2，70 次）的 18 个在后。
- 18:41:24 驱动开始启动第二阶段的格子（try 1）。

### 第二阶段期间的旁路工作（不碰仓库的已跟踪文件）

- 格子跑完之前不改 `$R` 里任何已跟踪的文件（否则新启动的格子会记成 `e51_m1-dirty`）。报告代码的调试放在 `$E51/scratch/`：`scratch/lib` 是 `$R/lib` 的拷贝，`scratch/fake_phase2.py` 把第一阶段的真实结果链接进 `scratch/ll_fake`，用 20° 曲线格子的数据伪造 36 个 `e51_l2` 格子（K = 3 / 2、35 个初始状态、θ 改成训练角度、npz 复制成 a2/a3），`scratch/run_fake_e2e.sh` 在 `LL_ROOT=scratch/ll_fake` 上跑 `e51_checks`、`e51_index`、`e51_report`（伪造的格子过不了核对，只把 `checks.ok` 置真来测报告）。报告的断言全部通过（索引、计数和从结果文件重算的相同，16 组独立重数相同，71 个格子的成功数，60 个曲线格子，角度重算 [25, 28, 31]，复现重做 235/235）。
- 由此在 scratch 里改了几处，等格子跑完再拷回仓库、跑测试、提交（这些提交在 `e51_m1` 之后，只是核对、索引和报告的代码，结果里记的版本仍是 `e51_m1`）：
  - `e51_index`：计数加上每个场景有几条目标、几条失败的分布（`targets_per_scene`、`failures_per_scene`），直接回答"每个场景各有多少条"；L1 的每条失败加 `end_step`（隐藏目标判定会在第几步结束它：先满足的那个候选的 `goal_first_step`，`none` 是 None），以后截断"满足了别的候选还继续走"的指令尝试时用；L2 按任务的计数按 `cells.L2_TASKS` 的顺序排。
  - `e51_checks`：加 `curve_vs_l2`（训练角度 25° 也是补测角度：`e51_l2/l2_t25` 的 B0 第 1 次尝试要和 `e51_curve/l2_t25` 的初始状态 0–34 逐个相同，同一机器同一代码，检查 K = 3 和后面的尝试不影响第 1 次）；加 `test_inits`（有初始状态 35–49 的格子只能是 `e51_curve` 的）。两项都算进 `ok`。
  - `e51_report`：问题 2 改成表格（每种划分、隐藏目标 / 角度的场景数、≥1 目标、≥1 失败、两者都有、每场景目标数和失败数的分布）；问题 3 加上 `curve_vs_l2`；规则写成中文；用时（每个格子的开始、结束）和占用（`du -sb`）写进 `numbers_e51_data.json`，报告里的这些数字也能追溯到 `outputs/`；报告头记报告代码自己的版本。
  - `tests/test_e51.py` 的索引测试加上分布和 `end_step` 的断言。scratch 里 9 个测试通过。
- 18:50 查过本任务没有往 `$E51` 以外写东西：共享的 `~/.cache/jax` 最新条目还是 12-03 11:48 的，`~/.nv`、`~/.cache` 下没有 17:29 以后的新文件（本任务的 HOME 是 `$R/.cache/home`，里面只有 `.nv`）；`$LL/outputs/eval/e50`、`$ZW/icl/.cache/openpi`、`$ZW/.cache/huggingface` 没有新文件；`/tmp` 下只有 kiro 自己的文件。`$CF/code/.git` 目录的修改时间是 17:59:19，正是我 17:59 在 `$CF/code` 里跑 `git status` 查工作区的时刻：`git status` 会临时建、删 `.git/index.lock`，只改了目录的时间戳，没有任何文件比 17:29 新（`find -newermt`），`index`（11-29）、HEAD、refs 都没变。以后查只读仓库一律用 `git --no-optional-locks status`，不再拿这个锁。`$LL/.git` 在 18:21、18:47 有新提交，是 psnzm 上 E7.1 会话的（提交说明是 E7.1 的报告），和本任务无关。- 19:18:36 驱动写了 `driver end: 71/71 cells have results`，自己退出，锁已删。第二阶段 18:41:24–19:18:36，37 分钟。`logs/driver.log` 里 71 次启动全是 try 1，71 个格子都是 exit 0、result written；`logs/eval/e51_*.log` 里没有 Traceback。结束时 8 张卡 3 MiB、0%，没有计算进程。
- 第二阶段的成功率（第 1 次尝试，6 个任务合计，初始状态 0–34）：B0 不补偿 25° 109/210（52%）、28° 84/210（40%）、31° 60/210（29%）；补偿专家（全部尝试）25° 413/420（98.3%）、28° 411/420（97.9%）、31° 413/420（98.3%）。补偿专家交给环境的动作就是 B0 自己的输出（误差 1e-16 量级），所以它在三个角度上的表现几乎一样，接近 E5.0 θ = 0 的 97.3%。

## 跑完以后的提交（19:19–19:28，d9r42）

- 71 个格子都有结果以后，把 scratch 里调好的 `e51_checks.py`、`e51_index.py`、`e51_report.py` 和 `tests/test_e51.py` 拷回仓库（`diff -rq` 确认 scratch 和仓库只差这 4 个文件），`ruff` 无问题，`scripts/unit_tests.sh` 52 个通过（`logs/m1/unit_tests_post_run.log`），提交 ee23c8e。在 ee23c8e 上又跑一遍，52 个通过（`logs/m1/unit_tests_ee23c8e.log`）。
- 报告里"E5.0 的参照"原来是照抄的数字，改成从 E5.0 的结果文件读（5 个 L1 候选在 0–49 上的成功数、补偿专家 45°、90° 的合计），提交 1c4479d。
- 这两个提交只动核对、索引和报告的代码，在所有格子跑完之后；结果文件里记的版本仍全部是 `e51_m1`。最后在 1c4479d（`e51_m1-2-g1c4479d`）上依次重跑了 `python -m e51_checks`、`python -m e51_index`、`python -m e51_report`，输出文件里记的代码版本都是这个。
- scratch 的伪造数据 `scratch/ll_fake`（349 MB）和 `scratch/lib`、`scratch/tests` 已删，只留脚本和日志备查。

## M2 核对（19:28，`python -m e51_checks` → `outputs/report/e51_checks.json`，`ok: true`）

- 格子：第一阶段 35/35、第二阶段 36/36 有结果并通过协议核对，问题数 0。`e51_curve` 24 格 1,200 次，`e51_repro` 6 格 60 次，`e51_l1` 5 格 350 次，`e51_l2` 36 格 3,150 次，合计 4,760 次，和任务书第 1.3 节的次数一致。
- 第 1 次尝试和 E5.0 逐个相同：L1 175/175（5 个格子 × 初始状态 0–34，对 `$LL/outputs/eval/e50/l1_<组>_<候选>/libero_goal/task_XX.json`），`e51_repro` 60/60（对 `$LL/outputs/eval/e50/l2_t30/<suite>/task_XX.json` 的 0–9）。比较成功、步数、查询次数、末端轨迹、场景哈希；结束原因、reset 前 numpy 哈希、第一次合夹爪、L1/L2 记录也 235/235 相同。没有要停下来问的情况。
- 另一个对照：训练角度 25° 也是补测角度，`e51_l2/l2_t25`（K = 3）的第 1 次尝试和 `e51_curve/l2_t25`（K = 1）的初始状态 0–34 210/210 相同。
- 场景哈希：每个格子里同一初始状态的各次尝试场景哈希和 reset 前 numpy 哈希都相同；跨格子，350 个（任务，初始状态）的 5,445 条记录（E5.1 全部格子 + E5.0 同任务的格子）每个只有一个哈希。TS2（libero_spatial 4，带开关类初始条件）的 `e51_l2` 6 个格子 210/210 个初始状态的 2–3 次尝试场景相同，`latent_m1.1` 的修正起作用。
- npz：2,695 个文件，每次尝试的数组形状、执行动作和策略输出及 θ 的关系、各次尝试第一个状态相同、初始状态等于 LIBERO 的，全部通过。另外在 scratch 里拿真实 npz 的拷贝做了反向测试：执行动作改 1e-6、第 2 次尝试的第一个状态改 1e-9、初始状态改 1e-9、删掉一个数组，四种改动都被查出来（L2 B0、L2 补偿、L1 各一个文件）。
- 专家 ≥ 85%：L1 bowl stove 70/70、cabinet 69/70、plate 70/70，switch stove 69/70、drawer 70/70；补偿专家 25° 413/420、28° 411/420、31° 413/420。
- 版本：所有结果都是 `e51_m1` + `demo_swap_m1`，不带 dirty。主机都是 d9r42，GPU 0–7 都用了（`CUDA_VISIBLE_DEVICES` = `MUJOCO_EGL_DEVICE_ID`，显存比例 0.18）。
- 测试场景：有初始状态 35–49 的格子共 24 个，全是 `e51_curve`。
- 结论：M2 通过。

## M3 索引和报告（19:28，`python -m e51_index`、`python -m e51_report`）

- `outputs/report/e51_index.json`：700 个场景（L1 70 = bowl 35 + switch 35，L2 630 = 3 个角度 × 6 个任务 × 35），划分只有 train / val，最大初始状态 34，`excluded_test_scenes` 为空。`outputs/report/e51_counts.json`：按划分、组 / 任务的计数，状态文件 507.8 MB（2,695 个 npz）。
- 主要计数（训练划分）：
  - L1：两组 5 种隐藏目标下，30 个训练场景全部至少有 1 个目标和 1 次失败（每场景目标 2 条，只有 bowl/cabinet 和 switch/stove 各有 1 个场景是 1 条）；bowl 每种隐藏目标下 30/30 个场景有 2 种不同候选的"完成了但选错"。L1 里没有一次尝试途中满足过别的候选（"不用"为 0）。
  - L2：180 个训练场景都有目标（每场景 1–2 条）；至少 1 次失败、两者都有的场景 25° 132、28° 143、31° 165。验证划分 30 个场景里两者都有的是 24、25、27。
- `outputs/report/REPORT_E51_DATA.md`（261 行）和 `numbers_e51_data.json` 由 `python -m e51_report` 生成，第 0 节逐条回答 3 个问题：训练角度 {25, 28, 31}；每个场景、每种隐藏目标的目标和失败数（表格和分布）；第 1 次尝试 235/235 和 E5.0 相同。生成前的断言全部通过：索引和计数和从结果文件重算的相同，16 组独立重数相同，71 个格子的成功数和结果文件相同，60 个曲线格子的数和 `e51_theta.json` 相同，规则重算 [25, 28, 31]，复现重做 235/235。每节写了来源文件；用时、占用、E5.0 的参照也写进了 `numbers_e51_data.json`。
- 结论：M3 通过。

## 收尾（19:30，d9r42）

- 只写了 `$E51`：共享的 `~/.cache/jax`（最新条目仍是 11:48）、`~/.nv`、`~/.cache`、`$LL/outputs/eval/e50`、`$ZW/icl/.cache/openpi`、`$ZW/.cache/huggingface`、`$CF` 下都没有 17:29 以后的新文件（`$CF/code/.git` 的目录时间戳见上文"第二阶段期间"一节）。`$LL` 和 `$CF/code` 都没有被推送任何东西，两个 clone 的 push 地址是 `DISABLED_no_push`。
- `$E51` 共 555 MB（10 GB 以内）。`$R` 工作区干净，`e51` 分支 HEAD 1c4479d，tag `e51_m1` 在 211aac4；`$R/code_cf` 是 `demo_swap_m1`。没有驱动、评测或测试进程在跑，8 张卡 3 MiB。
- 任务书第 6 节的验收：
  - M0：hostname d9r42；GPU 空闲；渲染 8/8 通过；`$R` 在 `e71_m1` 上开的 `e51` 分支，`$R/code_cf` 在 `demo_swap_m1`，工作区干净。通过。
  - M1：搬家提交 3f46592（43 个测试通过）；e51 代码和测试 211aac4（52 个通过），tag `e51_m1`。通过。
  - M2：35 + 36 个格子都有结果；`e51_theta.json` 按规则给出 {25, 28, 31}；175 + 60 个第 1 次尝试和 E5.0 相同，协议和场景哈希通过，专家 ≥ 85%，版本都是 `e51_m1`。通过。
  - M3：`e51_index.json`、`e51_counts.json`、`REPORT_E51_DATA.md`、`numbers_e51_data.json` 都已写好，计数和结果文件一致由脚本断言。通过。
