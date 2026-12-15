# layout_test 执行记录

任务书：`layout_test/GOAL.md`。时间都是 UTC。`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LT=$ZW/layout_test`。

## 2026-12-01 15:32 M0 环境（通过，t-20261129233922-d9r42-worker-0）

- `hostname`：t-20261129233922-d9r42-worker-0。
- GPU：8×H20，15:28 每张卡显存占用 3 MiB，利用率 0%，`nvidia-smi --query-compute-apps` 没有计算进程（`logs/m0/gpus_at_m0.txt`）。
  进程表里只有平台入口的 `keep_gpu_alive_8gpu.py --auto-pause`（检测到别的 GPU 进程会让开，最多占 2 GB），和 demo_swap 那台机器一样，不是实验，没有动。
  这台机器的 `ps` 坏了（`Signal 17 (CHLD) caught by ps`），进程表从 `/proc/<pid>/cmdline` 读。
- 渲染检查：`scripts/m0_egl.sh`（照 `$ZW/demo_swap/scripts/m0_egl.sh` 写，用 `code_cf` 里的 `contextflow.render_check --child`，判定脚本 `$ZW/video_icl/scripts_A/egl_ok.py` 只读调用）。
  每张卡同时起 4 个进程（`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，libero_spatial 任务 0，初始状态 0），32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173，和以前的自检值一致。8 张卡都可用。
  结果 `outputs/report/render_check_m0.json`、`logs/m0/egl_multi_<卡>_<序号>.txt`、`logs/m0/egl_good_gpus.txt`（`0 1 2 3 4 5 6 7`）。
- worktree（按第 3 节的命令，绝对路径）：
  - `$LT/code_cf`：detached HEAD 808064f（tag `demo_swap_m1`），`git describe` = `demo_swap_m1`；
  - `$LT/code_vid`：detached HEAD 05f398a（tag `video_icl_m2`），`git describe` = `video_icl_m2`。
  - `git worktree add` 会在 `$ZW/contextflow_pi05/code/.git/worktrees/` 下记两条 worktree 元数据，这是第 3 节要求的命令本身的效果，此外没有动 `contextflow_pi05`。
    原工作区仍在 `contextflow` 分支 ce84a63。两个 worktree 和原来的 checkout 文件列表一致（只少 `.pytest_cache`），不缺未跟踪的资源文件。
- 环境脚本：
  - `$LT/env_cf.sh`：照 `$ZW/contextflow_pi05/env.sh` 抄，只改 PYTHONPATH：第一项换成 `$LT/code_cf`，末尾加 `$LT/lib:$ZW/embodied_icl`。
  - `$LT/env_vid.sh`：照 `$ZW/video_icl/env.sh` 抄，只改 PYTHONPATH：第一项换成 `$LT/code_vid`；原来末尾已经是 `$ZW/embodied_icl`，所以把 `$LT/lib` 插在它前面，末尾同样是 `$LT/lib:$ZW/embodied_icl`，不重复列 embodied_icl。
  - `PYTHONDONTWRITEBYTECODE=1` 不写进环境脚本（第 3 节说只改两处），由每个驱动脚本自己设。
- `$LT` 用 `git init` 建成仓库（分支 master）。`.gitignore` 排除 `code_cf/`、`code_vid/`、`outputs/`、`logs/`、`GOAL.md`、`PROGRESS.md`，只跟踪 `lib/`、`scripts/`、`tests/` 和两个环境脚本，这样结果里记的 `git describe --dirty` 只随包装代码变。
- 只读目录快照：`logs/m0/readonly_snapshot_m0.tsv`（`contextflow_pi05`、`video_icl`、`demo_swap`、`icl`、`embodied_icl` 下 55890 个条目的路径、大小、修改时间），收尾时再比一次。

## 2026-12-01 16:48:49 M2 phase 1 (cf_a2) started (auto: scripts/run_cells.sh, t-20261129233922-d9r42-worker-0)
- 22 cells (models cf_a2), 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 processes per GPU; layout_eval layout_m1; results outputs/eval/, logs logs/eval/

## 2026-12-01 16:50 M1 代码（通过，t-20261129233922-d9r42-worker-0）

- 提交 5d22a59（`$LT` 仓库，分支 master），附注 tag `layout_m1` 指向它。M2 期间 HEAD 保持在 tag 上，不改已跟踪的文件，每个结果记的包装版本都是 `layout_m1`。
- `lib/layout_eval.py`：`python -m layout_eval --perturb <none|shift5|shift10|swap> <eval_libero 的参数>`。模型代码一行没改：
  1. 先调 `eicl.cf_colorspace_eval.patch_texture_colorspace()`（6 个任务、所有模型都用修正后的渲染）；
  2. 替换 `libero_icl.common.make_env`：在返回的 env 实例上包 `set_init_state`（原函数之后施加扰动：`set_joint_qpos` 改可移动物体自由关节的 xy，`sim.forward()`，再照 LIBERO 的 `regenerate_obs_from_state` 重新生成观测）、`step`（前后只读仿真，记录第 4 节的数据）、`reset`/`close`（收尾一次试验；`close` 时写 `task_XX.layout.json`）；
  3. 替换 `eval_libero.run_task`：先给 `args` 加 `perturb` 和 `layout_eval`（包装模块的 `git describe`），原脚本写的 `task_XX.json` 的 `args` 里就有这两项；
  4. 调 `libero_icl.eval_libero.main()`。
- 扰动规则（第 4 节），以及我做的决定：
  - 方向：8 个方向（每 45°），起始方向 `np.random.default_rng([0, 初始状态编号]).integers(8)`，按逆时针顺序找第一个满足条件的方向。不用全局 `np.random`：LIBERO 的 reset 用它摆放柜子、炉子这些固定物体（它们的位置不在初始状态里），动了它会改变场景。
  - 间距阈值按物体尺寸调整（任务书允许）：保留"物体中心到其他每个可移动物体中心不小于 8 cm"，另加"移动物体的水平外接框（碰撞几何体在 xy 平面的包围盒）和其他每个可移动物体、固定物体的外接框之间至少 1 cm"。原因：盘子直径约 14 cm、碗约 11 cm、篮子约 16×17 cm，只看 8 cm 中心距会让它们重叠。
  - "放置区域合起来的范围"：bddl 里工作面（桌子 / 地面）上所有放置区域的外接矩形，去掉用来放固定物体的区域（柜子、炉子）。Spatial：x∈[-0.21, 0.21]，y∈[-0.08, 0.33]；Object：x∈[-0.225, 0.175]，y∈[-0.265, 0.27]。只用本任务物体的初始区域时 S1 的 shift10 没有不碰到别的物体的方向（试算 0/50），所以用全部放置区域。
    Spatial 另要求外接框在桌面（1.0×1.2 m）内；Object 场景没有桌子，物体直接放在地面上，只用区域范围。
  - 落稳检查（新加的一条）：在仿真数据的副本上空跑 10 步等待（机械臂保持不动，env 自己的数据不碰），要求移动的物体落在"不扰动时落稳的位置 + 位移"的 1 cm 内、高度差小于 1 cm、转动小于 30°，没移动的物体落在不扰动时的位置 1 cm 内。
    原因：S2 有 13/50 个初始状态，不扰动时碗在 10 步等待里就被盘子推开 1.5–10.3 cm（盘子也动 3 cm），扰动不能改变这个推动。空跑和真实落稳的差别不到 0.01 mm（单元测试核对）。这条只在 S2 shift5 的 1 个初始状态里否决过 2 个方向。
  - 目标物体的"老位置"取不扰动时它落稳的位置（就是上面的空跑结果），"新位置"取它实际落稳的位置（第一个策略步之前）；`none` 时两者相同。对 S2 被推开的那些初始状态，用初始状态里的位置会差到 10 cm。
- 第 4 节的记录（`task_XX.layout.json`，每次试验一条，按初始状态编号）：位移和交换、方向和尝试次数、间距和落稳检查、扰动前 / 设定 / 落稳后每个物体的位置和朝向、夹爪第一次合上（步号、末端 xyz、到目标老位置和新位置的距离、当时离末端最近的物体、手指开度）、每个可移动物体的最大抬高和"抬起"（>5 cm）列表、每个物体的目标谓词（Object：在篮子里；Spatial：碗在盘子上）第一次成立的步号和结束时是否成立、`swap` 时换到老位置上的物体有没有放进篮子。
  - 夹爪"合上"的判断（先核对过）：robosuite 1.4.1 的 `PandaGripper.format_action` 只看 `sign(action[-1])`，正数合、负数开；仿真里连给 10 步 +1，手指开度从 0.072 m 降到 0.003 m，再给 -1 又张开（单元测试 `test_gripper_close_record`）。所以"合上"= 第一个夹爪指令 > 0、而上一步 ≤ 0 的策略步（10 步等待的指令是 -1）。末端位置取这一步动作执行前的 `site_xpos[grip_site]`（就是观测里的 `robot0_eef_pos`）。
  - 谓词写法（先核对过）：LIBERO 解析后谓词名是小写，`env.env._eval_predicate(["in", 物体, "basket_1_contain_region"])`；单元测试把交换的那个物体扔进篮子、把另一只碗扔到盘子上，60 步后谓词变成 True，目标物体的仍是 False。
  - 抬高：`body_xpos` 的 z，以第一个策略步之前（10 步等待之后）的高度为基准。
  - 渲染修正是否生效：每个 `layout.json` 记场景里纹理的 colorspace 统计。不修正时每个场景有 1–2 张 sRGB 纹理（地板 `texplane`，TO1/TO2 还有沙拉酱瓶），修正后为 0。code_cf 的 `task_XX.json` 另有原脚本记的 `render: colorspace_linear`；code_vid 的原脚本不记，以 `layout.json` 为准。
- CPU 单元测试 `tests/test_layout_eval.py`（`scripts/unit_tests.sh`，日志 `logs/m1/unit_tests.log`）：45 个全部通过，用时 53 秒（模拟用 47 个进程并行）。
  - `--perturb none`：6 个任务 × 50 个初始状态，`set_init_state` 之后的 qpos、qvel、整个仿真状态、模型里的 body_pos（固定物体的位置）、numpy 全局随机数状态、返回的观测，和不包装时逐位相同；每个任务前 4 次试验再走 10 步等待 + 30 步带开合夹爪的动作，每步也都逐位相同。
  - 6 个任务 50 个初始状态的位移全部算得出来，全部满足间距条件（50/50），没有用到"间距最大的方向"的退路（`logs/m1/unit_plan_stats.json`）。shift 的位移正好 5 / 10 cm；swap 的距离 O1 29.6–30.6 cm、O2 21.4–22.6 cm、TO1 16.4 cm、TO2 17.4–18.5 cm。
  - 扰动、落稳 10 步以后：移动的物体离新位置最多 0.04 cm，高度差最多 0.02 cm，没有物体掉下桌面或倒下（转动最多 24.7°，就是 S2 不扰动时也有的那次推动；其余任务不到 0.4°），没移动的物体离原位置最多 0.17 cm。
  - swap 之后两个物体各在对方原来的 xy 上（1 cm 内）。S1、S2 整体移动后碗和参照物的相对位置变化最多 0.04 cm，S1 的碗仍在饼干盒上（LIBERO `On` 谓词）。
  - 第一次跑时 S2 的 3 个测试没过（被盘子推开的碗离设定位置 3.8 cm），据此加了上面的落稳检查，并把"新位置"的标准改成"不扰动时落稳的位置 + 位移"，重跑全部通过。
- GPU 冒烟测试（`scripts/run_cells.sh`，`outputs/smoke/`，`logs/smoke/`，核对记录 `logs/smoke/smoke_check.txt`）：cf_a2 在 O2、S1 上 `none` 和 `shift10` 各 1 次，vid_a_robot 在 O2 上 `swap` 1 次，5 个格子 40 秒跑完。
  - 两种结果文件都有，都写了扰动名和包装版本，纹理没有 sRGB，code_cf 的 `render` 是 `colorspace_linear`。
  - cf_a2 `none` 的第 0 次试验和以前完全一样：O2 第 123 步成功（25 次推理），S1 第 130 步成功（27 次推理）。
  - 录像第一帧（`logs/smoke/frames/first_frames.png`、`O2_none_swap_shift10_zoom.png`）：shift10 时番茄酱罐挪开了 10 cm，swap 时牛奶和番茄酱罐互换了位置，S1 shift10 时碗和饼干盒一起挪了。
  - 有意思的现象：cf_a2 在 O2 shift10 时第一次合夹爪的位置离番茄酱罐老位置 10.3 cm、新位置 12.5 cm，抬起的是橙汁；vid_a_robot 在 O2 swap 时去了番茄酱罐的新位置（10.2 cm，老位置 15.2 cm）。都只是 1 次，结论看 M2。
- 驱动脚本：`scripts/eval_cell.sh`（一个评测格；CF 的参数同 `contextflow_pi05/logs/eval_cf.sh`，B0/B1 同 `eval_b1_paper.sh`，vid_a_robot 同 `vid_eval.py` 的 r4，全部加 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`、`MUJOCO_EGL_DEVICE_ID`=`CUDA_VISIBLE_DEVICES`），`scripts/run_cells.sh`（一个队列，每卡最多 3 个进程，`task_XX.json` 和 `layout.json` 都有才算做完，已做完的跳过，最多跑 3 遍）。

## 2026-12-01 17:04:01 M2 phase 1 (cf_a2) finished (auto: scripts/run_cells.sh, t-20261129233922-d9r42-worker-0)
- all 22 cells have task_XX.json and task_XX.layout.json under outputs/eval/

## 2026-12-01 17:04:01 M2 phase 2 (cf_a2_demo_siglip, b1, vid_a_robot, b0) started (auto: scripts/run_cells.sh, t-20261129233922-d9r42-worker-0)
- 66 cells (models cf_a2_demo_siglip b1 vid_a_robot b0), 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 processes per GPU; layout_eval layout_m1; results outputs/eval/, logs logs/eval/

## 2026-12-01 17:44:46 M2 phase 2 (cf_a2_demo_siglip, b1, vid_a_robot, b0) finished (auto: scripts/run_cells.sh, t-20261129233922-d9r42-worker-0)
- all 66 cells have task_XX.json and task_XX.layout.json under outputs/eval/

## 2026-12-01 17:50 M2 评测（通过，t-20261129233922-d9r42-worker-0）

- `scripts/run_cells.sh`（`setsid nohup`，日志 `logs/m2_run_cells.log`），分两段：第一段只跑 cf_a2 的 22 个格子（16:48:49–17:04:01），全部结束后第二段跑 cf_a2_demo_siglip、B1、vid_a_robot、B0 的 66 个格子（17:04:01–17:44:46，一个队列按这个顺序排）。每卡最多 3 个进程，8 张卡都用。没有格子失败，不用重跑。
  决定：任务书说"先跑 cf_a2，再跑其他模型"，我理解为 cf_a2 单独先跑完；其余 4 个模型放进一个队列，不再一个一个等，这样第二段只要 41 分钟。
- 结果 `outputs/eval/<模型>/<扰动>/<suite>/task_XX.json` 和 `task_XX.layout.json` 各 88 个，日志 `logs/eval/<模型>_<扰动>_<suite>_<XX>.log`。88 个 `layout.json` 记的包装版本都是 `layout_m1`（M2 期间 HEAD 没动；报告脚本在 M2 结束后才提交，提交 00ac1ef）。
- 核对：`python -m layout_report check` → 88/88 通过（`outputs/report/checks.json`）。逐个查了：50 次、初始状态 0–49、seed 7、replan 5、`exclude ""`、config 和 checkpoint、示范（CF 是本任务示范 `parts` 全为 task、LeRobot episode 对；vid_a_robot 是 robot_video、俯视相机、不给指令；B0/B1 没有示范）、指令（`no_prompt`）、扰动名（目录、`task_XX.json` 的 args、`layout.json`、命令行）、包装版本、模型代码版本（CF/B 是 demo_swap_m1，vid 是 video_icl_m2）、渲染修正（没有 sRGB 纹理；code_cf 另有 `render: colorspace_linear`）、`MUJOCO_EGL_DEVICE_ID`=`CUDA_VISIBLE_DEVICES`、两种文件的 50 次试验逐个对应（成功、步数）、每次扰动都满足间距和落稳条件、同一（任务，扰动，初始状态）所有模型拿到的位移逐个相同。
- 复现检查：`python -m layout_report repro`（`outputs/report/repro.json`；以前的结果和路径复制在 `outputs/report/previous_results.json`）。应该一致的全部逐个初始状态一致（成功与否和步数都一样）：
  - vid_a_robot 留出 4 个任务 83/200（31 + 1 + 22 + 29），和 `video_icl/outputs/eval/vid_a_robot/s42/held/r4/` 一样；训练任务 TO1、TO2 也和以前的 r4 一样（50、50）。
  - CF-A' O1 25、O2 48，cf_a2_demo_siglip O1 37、O2 48，和 `contextflow_pi05/outputs/eval/{cf_a2_19999,cf_a2_demo_siglip_19999}/task/` 一样。
  - B1 O1 49，和以前一样；O2（以前渲染方式没记录）45/50，也逐个初始状态一致，说明以前 O2 也用了渲染修正。
  - 不要求一致的：S1、S2 以前是原始渲染，这次不一样（CF-A' S1 35→33、S2 30→32；cf_a2_demo_siglip S1 19→9、S2 41→42；B1 S1 21→17、S2 50→50），以这次的 `none` 为基准。B0 的 TO1、TO2 以前也是原始渲染（`contextflow_pi05/PROGRESS.md`），48→48、46→47，不在任务书的复现清单里，只记下。
- 主要结果（留出 4 个任务合计，swap 只有 O1+O2）：

| 模型 | none | shift5 | shift10 | swap（O1+O2；none 时） |
| --- | --- | --- | --- | --- |
| CF-A' | 138/200 | 111/200 | 68/200 | 0/100（73/100） |
| cf_a2_demo_siglip | 136/200 | 99/200 | 48/200 | 0/100（85/100） |
| B1 | 161/200 | 145/200 | 127/200 | 14/100（94/100） |
| vid_a_robot | 83/200 | 62/200 | 45/200 | 14/100（51/100） |

  训练任务 TO1+TO2（100 次）：CF-A' 100 / 84 / 28 / 0，cf_a2_demo_siglip 98 / 82 / 10 / 0，vid_a_robot 100 / 83 / 25 / 0，B0 95 / 94 / 74 / 1（none / shift5 / shift10 / swap）。详细的表和"去了哪里"在 M3 报告里。
- 其他：输出目录里留着 eval_libero 写的 `task_XX.claim`（以前的运行也留着），没有删。评测结束后 8 张卡显存都回到 3 MiB。

## 2026-12-01 18:01 M3 报告（通过，t-20261129233922-d9r42-worker-0）

- `outputs/report/REPORT.md`，由 `python -m layout_report report` 生成（脚本 `lib/layout_report.py`、`lib/layout_report_md.py`、`lib/layout_conclusions.py`，提交 00ac1ef、1ea08dc、cc5675e、e60d758；报告头记了版本 layout_m1-4-ge60d758，生成时工作区干净）。
  所有数从 `outputs/eval/` 下的 176 个文件算出，汇总在 `outputs/report/numbers.json`；核对 `outputs/report/checks.json`，复现 `outputs/report/repro.json`，以前的结果复制在 `outputs/report/previous_results.json`（带原路径）。
- 按第 7 节：每个模型一张成功率表（合计带 Wilson 95% 区间，留出、训练分开，swap 另列 O1+O2 小计）；每个扰动对 `none` 的双侧精确 McNemar（按任务和初始状态配对，合计和每个任务）；"去了哪里"（每个模型、任务、扰动：离老位置更近 / 离新位置更近 / 没合上，抬起过的物体，swap 时换过去的物体被抬起、被放进篮子的次数）；方法对比；扰动统计；复现检查；结论逐条回答第 0 节的 5 个问题。
- 决定：
  - "去了哪里"另加两列：合上点到老、新位置的中位距离，以及合上时离末端最近的物体。只看"离哪边更近"会把两边都不靠的情形也算进去（例如 CF-A' 在 S2 挪 10 cm 时 44/49 次离老位置更近，但中位距离 14.5 / 23.1 cm，实际是去抓了另一只碗）。
  - 方法对比之外加了一张配对的去向表：不动时成功的试验，扰动后仍成功、失败且离老位置更近、失败且离新位置更近各多少。第 0 节问题 5 用它回答（"有多少成功变成去老位置而失败"），并拿 B1 对照，把"挪动后任务本身变难"的部分分开。
  - S2 不扰动时碗被盘子推开的次数（13/50，1.5–10.3 cm）在报告里从 `none` 的 `layout.json` 重新算（`numbers.json` 的 `native_settle`），不用 M1 探索时的数。
- 核对数字的出处（`logs/m3_number_check.txt`）：第 7 节的 70 个分数、40 个百分比、18 个 p 值、14 个小数、11 串成功次数，全部在第 0–6 节的表里出现。结论里的定性说法（"一半左右""只有 S1""只有 B1 在 O2 上"等）在 `layout_conclusions.py` 里都有 assert，数变了会报错。
- 结论摘要（详见报告第 7 节）：
  1. 留出 4 个任务：CF-A' 不动 138/200，挪 5 cm 111/200（p = 0.006），挪 10 cm 68/200（p = 9.1e-13），O1+O2 交换 0/100（不动 73/100）；cf_a2_demo_siglip 136 → 99 → 48，交换 0/100（不动 85/100）。只有 S1 不掉。
  2. 交换时两个模型 98/100、97/100 次去老位置，把换过去的物体放进篮子（O1 番茄酱罐 42/50、43/50，O2 牛奶 31/50、19/50），目标物体几乎没碰。挪 10 cm 时一半左右离老位置更近，S1 跟着碗走，S2 多半去抓另一只碗。
  3. 训练任务一样，挪 10 cm 掉得更多（CF-A' 100 → 28，cf_a2_demo_siglip 98 → 10），交换 0/100。不看示范的 B0 挪 10 cm 还有 74/100，跟着物体走（96/100 离新位置更近）；但交换时 B0 也失败（1/100），所以训练任务上交换分不出重放示范和记住训练位置，挪动分得出。
  4. 跟着物体走的是 B0 和 B1（挪 10 cm 离新位置更近 96/100、191/199）；看示范的 CF-A'、cf_a2_demo_siglip、vid_a_robot 只有一半左右。交换时所有方法都主要去老位置，只有 B1 在 O2 上例外。
  5. 留出任务上的成功大部分来自重放示范轨迹：挪 10 cm 后不动时成功的试验有 43%（CF-A'）到 61%（cf_a2_demo_siglip）变成去老位置而失败，B1 只有 4%；Object 任务交换后成功全部消失；稳定跟着物体走的只有 S1。
- 只读目录收尾检查（`logs/readonly_check_end.txt`）：`contextflow_pi05`、`video_icl`、`demo_swap`、`icl`、`embodied_icl` 下的条目数和 M0 一样（55890），没有文件被新建、删除或改内容。
  只有 3 条元数据变了：`contextflow_pi05/code/.git/worktrees/code_cf`、`code_vid` 两个目录的修改时间和 `code_vid/index` 的修改时间（大小不变）。这是第 3 节建的两个 worktree 自己的管理目录，`git describe --dirty` 刷新 worktree 的索引时写的。
- 收尾：没有遗留进程，8 张卡显存都是 3 MiB。`$LT` 仓库工作区干净，HEAD e60d758，tag `layout_m1` 在 5d22a59；包装模块、测试、驱动脚本、环境脚本从 tag 到 HEAD 没有改动。

## 验收（第 8 节）

- M0：hostname t-20261129233922-d9r42-worker-0；8 张卡显存 3 MiB、没有计算进程；每张卡 4 个渲染进程 32 帧全部等于自检值（50.26 / 63.29）；两个 worktree、两个环境脚本建好。通过。
- M1：单元测试 45 个通过，冒烟测试通过（`logs/smoke/smoke_check.txt`），tag `layout_m1`。通过。
- M2：88 个 `task_XX.json` 和 88 个 `task_XX.layout.json` 齐全，88/88 通过核对；复现检查做完，应该一致的 11 格逐个初始状态完全一致（vid_a_robot 留出 83/200）。通过。
- M3：`outputs/report/REPORT.md` 按第 7 节写完，逐条回答 5 个问题，每个数都能在 `outputs/` 下的文件里找到。通过。
