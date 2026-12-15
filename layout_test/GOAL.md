# 任务书：ContextFlow 是不是在重放示范轨迹？——改动物体位置的评测

给一台空闲的 8 卡机器上的 goal 会话使用，写于 2026-12-01。只做评测，不训练模型。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LT=$ZW/layout_test`（本任务的目录）。

## 0. 目标

`demo_swap` 实验（`$ZW/demo_swap/outputs/report/REPORT.md`）发现，CF-A' 和 `cf_a2_demo_siglip` 基本是照着示范的动作序列走：
- 示范图像几乎不起作用；
- 只换掉动作序列，成功率就降到 0–4/200；
- 换成配对任务的动作后，机器人会去示范里物体原来的位置，抓起那里的东西，不管它是什么。

这些模型在留出任务上能成功，很可能只是因为评测场景的摆放和示范几乎一样。本任务把评测场景里的目标物体挪开，或者和别的物体交换位置，示范保持不变，看成功率怎么变、机器人去了哪里。

论文的 ContextFlow 没有公开代码和权重，只能测我们的复现。CF-A'（`cf_a2`）是最接近论文设置的一版。

要回答的问题：
1. 目标物体挪开 5 cm、10 cm，或者和另一个物体交换位置以后，CF-A' 和 `cf_a2_demo_siglip` 在 4 个留出任务上的成功率分别是多少？
2. 机器人去的是示范里的老位置，还是物体现在的新位置？交换位置时，它是不是抓起了换到老位置上的那个物体？
3. 在训练过的任务上做同样的改动，结果一样吗？
4. 其他几种方法在同样的改动下表现如何：用这条示范微调 100 步的 B1（学习率 2.5e-6）、只给机器人视频的 `vid_a_robot`、只给指令的 B0（只测训练任务）。哪些方法会跟着物体走？
5. 结论：我们复现的 ContextFlow 在留出任务上的成功，有多少来自重放示范轨迹？

**完成标准**：
- 第 8 节的里程碑全部通过验收。
- `$LT/outputs/report/REPORT.md` 逐条回答上面 5 个问题。
- 每个数字都能追溯到 `$LT/outputs/` 下的文件。

## 1. 背景

**demo_swap 的结果**（每个模型 200 次，给指令）

| 条件 | cf_a2_demo_siglip 成功 | CF-A' 成功 |
| --- | --- | --- |
| 本任务示范 | 145 | 138 |
| 只换图像 | 141 | 131 |
| 只换状态 | 91 | 97 |
| 只换动作 | 0 | 4 |
| 三部分都换 | 0 | 0 |

换成配对任务的动作以后，在 O1 场景里抓起的是奶油奶酪（43–50/50），在 S2 场景里抓起的是饼干盒（14–38/50）。这两样东西，正好放在配对任务示范里目标物体原来的位置上，距离只有 0.1 cm（`$ZW/demo_swap/outputs/report/scene_layout.json`）。

**为什么能这样重放**：
- 示范的动作是逐步的末端位移，机器人每次又都从同一个姿态出发，所以照着这串位移走，就会重走示范的整条路线。
- LIBERO 同一个任务的初始摆放只在很小的范围内变化，所以示范和评测场景里的物体几乎在同一个位置。

**各场景的物体**（LIBERO 的 bddl 文件，`$ZW/../shared/libero/LIBERO/libero/libero/bddl_files/`）：

| 任务 | 目标物体 | 场景里的其他物体（可移动） |
| --- | --- | --- |
| S1（libero_spatial 3） | `akita_black_bowl_1`，放在 `cookies_1`（饼干盒）上 | `akita_black_bowl_2`（在柜子顶上）、`plate_1`、`glazed_rim_porcelain_ramekin_1` |
| S2（libero_spatial 8） | `akita_black_bowl_1`，在 `plate_1` 旁边 | `akita_black_bowl_2`（在 ramekin 旁边）、`cookies_1`、ramekin |
| O1（libero_object 7） | `milk_1` | `tomato_sauce_1`、`cream_cheese_1`、`butter_1`、`orange_juice_1`、`chocolate_pudding_1`、`basket_1` |
| O2（libero_object 5） | `tomato_sauce_1` | `milk_1`、`butter_1`、`orange_juice_1`、`chocolate_pudding_1`、`bbq_sauce_1`、`basket_1` |
| TO1（libero_object 9，训练任务） | `orange_juice_1` | `ketchup_1`、`butter_1`、`chocolate_pudding_1`、`bbq_sauce_1`、`salad_dressing_1`、`basket_1` |
| TO2（libero_object 4，训练任务） | `ketchup_1` | `milk_1`、`bbq_sauce_1`、`salad_dressing_1`、`alphabet_soup_1`、`cream_cheese_1`、`basket_1` |

## 2. 规则

- 只做评测，不训练、不微调任何模型。
- **不要修改** `$ZW/contextflow_pi05`、`$ZW/video_icl`、`$ZW/demo_swap`、`$ZW/icl`、`$ZW/embodied_icl` 下的任何文件。checkpoint、数据和已有结果只读。
- 不改动任何模型代码。扰动用一个外挂的包装模块实现，做法和 `$ZW/embodied_icl/eicl/cf_colorspace_eval.py` 一样：先打补丁，再调用原来的评测脚本。
- git 命令一律用绝对路径。
- 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。运行时设 `PYTHONDONTWRITEBYTECODE=1`，不往只读目录写 `__pycache__`。
- 执行记录只写 `$LT/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：一台空闲的 8×H20。M0 记下 `hostname`。
- **两套模型代码**：都从同一个仓库建只读的 worktree，用 detached HEAD。
  ```bash
  git -C /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code worktree add --detach /high_perf_store3/users/fuhu/zero-wam/layout_test/code_cf demo_swap_m1
  git -C /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code worktree add --detach /high_perf_store3/users/fuhu/zero-wam/layout_test/code_vid video_icl_m2
  ```
  - `code_cf`（tag `demo_swap_m1`）：跑 `cf_a2`、`cf_a2_demo_siglip`、`b0`（B0 和 B1 都用这个配置）。三个示范参数都用默认值，行为和原代码完全一样。
  - `code_vid`（tag `video_icl_m2`）：跑 `vid_a_robot`。
- **包装模块**：放在 `$LT/lib/layout_eval.py`。`$LT` 本身用 `git init` 建成仓库，提交 `lib/`、`scripts/` 和测试。
- **环境脚本**：`$LT/env_cf.sh` 和 `$LT/env_vid.sh`，分别照 `$ZW/contextflow_pi05/env.sh` 和 `$ZW/video_icl/env.sh` 抄。改两处：
  - PYTHONPATH 的第一项分别换成 `$LT/code_cf`、`$LT/code_vid`；
  - 末尾加上 `$LT/lib` 和 `$ZW/embodied_icl`。
- **checkpoint**（只读）：
  - `cf_a2`：`$ZW/contextflow_pi05/outputs/checkpoints/cf_a2/run/19999`
  - `cf_a2_demo_siglip`：`$ZW/contextflow_pi05/outputs/checkpoints/cf_a2_demo_siglip/run/19999`
  - B1（学习率 2.5e-6，每个留出任务一个）：`$ZW/contextflow_pi05/outputs/checkpoints/b1_paper/<S1|S2|O1|O2>/99`，配置用 `b0`，不给示范
  - B0：`$ZW/contextflow_pi05/outputs/checkpoints/b0/run/29999`，配置 `b0`
  - `vid_a_robot`：`$ZW/video_icl/outputs/checkpoints/vid_a_robot/s42/19999`
- **目录**：`$LT/GOAL.md`（本文件）、`$LT/PROGRESS.md`、`$LT/logs/`、`$LT/outputs/{eval,report}/`。
- **GPU 和渲染**：评测时 `MUJOCO_EGL_DEVICE_ID` 设成和 `CUDA_VISIBLE_DEVICES` 相同的卡号。M0 时每张卡同时起 4 个渲染进程检查画面，可以只读地用 `$ZW/demo_swap/scripts/m0_egl.sh` 的做法。

## 4. 扰动的定义

在每次试验 `env.set_init_state(初始状态)` 之后、10 步等待之前改动物体位置，然后 `sim.forward()`。10 步等待会让物体落稳。可移动物体的位置用 `env.env.sim.data.set_joint_qpos(env.env.objects_dict[名字].joints[-1], [x, y, z, 四元数])` 设置，这和 LIBERO 自己摆放物体的写法一样（`libero/libero/envs/bddl_base_domain.py` 约第 769 行）。

| 扰动 | Object 任务（O1、O2、TO1、TO2） | Spatial 任务（S1、S2） |
| --- | --- | --- |
| `none` | 不动 | 不动 |
| `shift5` | 目标物体水平移动 5 cm | 目标碗连同它的参照物一起水平移动 5 cm：S1 是碗和饼干盒，S2 是碗和盘子，两者相对位置不变，任务的意思也不变 |
| `shift10` | 同上，移动 10 cm | 同上，移动 10 cm |
| `swap` | 目标物体和指定物体交换水平位置，各自保留原来的高度和朝向：O1 是牛奶↔番茄酱，O2 是番茄酱↔牛奶，TO1 是橙汁↔番茄酱瓶（`ketchup_1`），TO2 是番茄酱瓶↔牛奶 | 不做 |

- **移动方向**：在 8 个水平方向（每 45° 一个）里选。起始方向由初始状态编号决定，用固定的随机数，按顺序找第一个满足下面条件的方向：
  - 移动后的物体中心，到其他每个可移动物体中心的距离不小于 8 cm；
  - 仍在桌面上，并且在 bddl 里各物体放置区域合起来的范围内。

  8 个方向都不满足时，用间距最大的那个方向，并记下实际间距。阈值可以按物体尺寸调整，调整后写进 PROGRESS.md 和报告。
- **每次试验额外记录**（写到和结果同目录的 `task_XX.layout.json`，按初始状态编号）：
  - 实际施加的位移和交换；
  - 扰动前后目标物体（交换时也包括另一个物体）的 xy；
  - 夹爪第一次合上时末端的 xy，以及它到目标物体老位置和新位置的距离。夹爪指令由开变合的那一步算"合上"，具体判断方法先核对；
  - 每个可移动物体在 episode 里最多抬高了多少（以 10 步等待之后的高度为基准，抬高 5 cm 以上算"抬起"）；
  - `swap` 时，换到老位置上的那个物体有没有被放进篮子（LIBERO 的 `env.env._eval_predicate(["in", 物体, "basket_1_contain_region"])`，谓词名的写法先核对）。
- **成功**仍按 LIBERO 本任务的目标判断，不改。

## 5. 代码（M1）

- `layout_eval.py` 的用法：`python -m layout_eval --perturb <none|shift5|shift10|swap> <和 libero_icl.eval_libero 相同的参数>`。
- 它先调用 `eicl.cf_colorspace_eval` 的纹理颜色修正补丁。本任务 6 个任务全部用修正后的渲染，所有模型都一样。
- 然后给 `libero_icl.common.make_env` 打补丁：在返回的环境上包一层 `set_init_state`，施加扰动；再包一层 `step`，记录第 4 节要求的数据。最后调用 `libero_icl.eval_libero.main()`。
- 主结果文件 `task_XX.json` 由原评测脚本照常写出，额外记录单独写进 `task_XX.layout.json`。两个文件里都要写明扰动名和包装模块的 git 版本。
- **CPU 单元测试**（`$LT/tests/`）：
  - `--perturb none` 时，`set_init_state` 之后的仿真状态（qpos、qvel）和不包装时逐位相同。
  - 6 个任务的 50 个初始状态，`shift5`、`shift10`、`swap` 都能算出位移，统计满足间距条件的比例。
  - 施加扰动、落稳 10 步以后，物体确实在新位置上（误差小于 1 cm），没有掉下桌面，没有倒下（朝向变化小于 30°）。
  - `swap` 之后两个物体各在对方原来的 xy 上。
  - S1、S2 的整体移动后，碗还在饼干盒上、还在盘子旁边：碗和参照物的相对位置不变，误差小于 1 cm。
- **GPU 冒烟测试**：`cf_a2` 在 O2、S1 上，`none` 和 `shift10` 各跑 1 次。`vid_a_robot` 在 O2 上 `swap` 跑 1 次。确认两种结果文件都写出来了，录像里物体确实被挪开了。
- 通过后在 `$LT` 仓库提交，打 tag `layout_m1`。

## 6. 评测（M2）

**模型和条件**

| 模型 | 代码 | 示范和指令 | 留出任务 S1 S2 O1 O2 | 训练任务 TO1 TO2 |
| --- | --- | --- | --- | --- |
| `cf_a2`（CF-A'） | code_cf | 本任务固定示范（`--demo task`），给指令 | 测 | 测 |
| `cf_a2_demo_siglip` | code_cf | 同上 | 测 | 测 |
| B1（`--config b0`，用每个任务自己的 `b1_paper/<任务>/99`） | code_cf | 只给指令 | 测 | 不测 |
| `vid_a_robot` | code_vid | 本任务的机器人俯视视频（`--demo robot_video`），不给指令（`--no_prompt 1`） | 测 | 测 |
| B0（`--config b0`，`b0/run/29999`） | code_cf | 只给指令 | 不测 | 测 |

- **扰动**：Object 任务做 `none`、`swap`、`shift5`、`shift10`；Spatial 任务做 `none`、`shift5`、`shift10`。
- **规模**：
  - 留出任务：4 个模型 × 14 个（任务, 扰动）= 56 个评测进程；
  - 训练任务：4 个模型 × 8 个 = 32 个评测进程；
  - 合计 88 个，每个 50 次。每张卡最多同时 3 个进程，已有结果的跳过。先跑 `cf_a2`，再跑其他模型。
- **协议**：
  - 参数：`--exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5`，每个进程设 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`；
  - CF 模型用 `--policy contextflow --config <cf_a2|cf_a2_demo_siglip> --demo task --no_prompt 0`；
  - B0、B1 用 `--policy contextflow --config b0`，参照 `$ZW/contextflow_pi05/logs/eval_b1_paper.sh`；
  - `vid_a_robot` 的参数参照 `$ZW/video_icl/code` 里 `contextflow/vid_eval.py` 对 r4 条件的写法。
- **结果**：`$LT/outputs/eval/<模型>/<扰动>/<suite>/task_XX.json`、`task_XX.layout.json`；日志 `$LT/logs/eval/`。
- **核对**：每个结果文件都要是 50 次、初始状态 0–49、seed 7、replan 5，config、checkpoint、示范、指令和扰动都要对，渲染修正要生效。
- **复现检查**：`none` 和以前同样协议的结果应该完全一致，逐个初始状态比较：
  - `vid_a_robot` 在 4 个留出任务上应是 83/200（`$ZW/video_icl/outputs/eval/vid_a_robot/s42/held/r4/`）；
  - CF-A' 和 `cf_a2_demo_siglip` 在 O1、O2 上应该和以前一样，因为以前 Object 也用了渲染修正（`$ZW/contextflow_pi05/logs/eval_cf.sh`；结果在 `$ZW/contextflow_pi05/outputs/eval/{cf_a2_19999,cf_a2_demo_siglip_19999}/task/`）。
  - B1 的 O1 以前也用了渲染修正（`eval_b1_paper.sh`），应该一致。O2 当时用的哪种渲染没有记录，对不上不算问题，在报告里写明。

  S1、S2 上以前的 CF 和 B1 结果是原始渲染，这次会不一样，以这次的 `none` 为基准。应该一致的地方对不上时，先排查包装模块在 `none` 下有没有改变行为。

## 7. 报告（M3）

写 `$LT/outputs/report/REPORT.md`：
- **成功率表**：每个模型一张，行是扰动，列是任务和合计（留出、训练分开）。合计给 Wilson 95% 区间。
- **配对检验**：每个扰动对 `none`，用双侧精确 McNemar，按（任务，初始状态）配对。
- **去了哪里**：每个（模型，任务，扰动），统计夹爪第一次合上的位置：离老位置更近、离新位置更近，或者没合上，各占多少次；再加上抬起过哪些物体。`swap` 时单列"把换到老位置上的物体放进了篮子"的次数。
- **方法对比**：同一扰动下，各模型的成功率下降了多少，以及"去老位置"的比例。
- **扰动统计**：每种扰动实际的位移大小，以及满足间距条件的比例。
- **复现检查**的结果。
- **结论**：逐条回答第 0 节的 5 个问题，每个数字都要能在上面的表里找到。

## 8. 里程碑和验收

- **M0 环境**：
  - 记下 `hostname`；
  - 8 张卡空闲，每张显存占用低于 4 GB，没有别的计算进程；
  - 每张卡同时起 4 个渲染进程，画面都和以前的自检值一致（俯视标准差 50.26、腕部 63.29），只用画面正常的卡；
  - 两个 worktree 和两个环境脚本建好。
- **M1 代码**：第 5 节的单元测试和冒烟测试通过，打好 tag `layout_m1`。
- **M2 评测**：88 个结果文件和对应的 `layout.json` 齐全，全部通过核对，复现检查做完。
- **M3 报告**：REPORT.md 按第 7 节写完。

预计用时：M0 约 15 分钟，M1 约 1–2 小时，M2 约 1 小时，M3 约 30 分钟。

## 9. 什么时候停下来问我

- GPU 被别的任务占着，或者所有卡的渲染都不正常。
- 要完成任务就必须改模型代码，或者改第 2 节列出的目录里的文件。
- `--perturb none` 时包装模块改变了仿真状态，而且修不好。
- 某个任务超过 20% 的初始状态找不到满足条件的位移。
- 复现检查对不上，而且找不到原因。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- 训练或微调任何模型。
- 改示范本身，比如换示范、剪示范；这部分 demo_swap 已经做过。
- 除了第 6 节列出的模型以外的模型，比如人手视频的 vid_a、vid_b。
- 不给指令的 CF 条件。

## 附：goal 文本

在要用的机器上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/layout_test/GOAL.md 在本机完成"改动物体位置"的评测：M0 环境检查（8 张卡空闲、渲染正常、两个只读 worktree 和环境脚本）；M1 写包装模块 layout_test/lib/layout_eval.py（不改模型代码）和单元测试，冒烟测试通过后打 tag layout_m1；M2 按第 6 节跑 88 个评测（CF-A'、cf_a2_demo_siglip、B1、vid_a_robot、B0 × 扰动 none/shift5/shift10/swap × 留出和训练任务）；M3 写 layout_test/outputs/report/REPORT.md。完成标准：第 8 节的里程碑全部通过验收，REPORT.md 逐条回答第 0 节的 5 个问题，每个数字都能追溯到 layout_test/outputs/ 下的文件。执行记录只写 layout_test/PROGRESS.md。不要修改 contextflow_pi05、video_icl、demo_swap、icl、embodied_icl 下的任何文件，不训练模型。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
