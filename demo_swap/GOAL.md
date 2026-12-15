# 任务书：示范成分替换实验（cf_a2_demo_siglip 和 CF-A'），在 qkjhj 上做

给 t-20261126001512-qkjhj-worker-0 上的 goal 会话使用，写于 2026-12-01。只做评测，不训练模型。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$SW=$ZW/demo_swap`（本任务的目录）。

## 0. 目标

ContextFlow 的示范由三部分组成：图像、状态序列、动作序列。本任务把这三部分分别换成配对任务的，看闭环成功率怎么变，以及机器人是不是改去做了示范所属的那个任务。两个模型都测：

- `cf_a2_demo_siglip`：CF-A' 加上示范帧专用的独立 SigLIP（commit ce84a63）。
- `cf_a2`（CF-A'）：示范帧和当前图像共用 SigLIP，示范这一路截断梯度。

要回答的问题：
1. 对 `cf_a2_demo_siglip`：只换图像、只换状态、只换动作、同时换状态和动作，闭环成功率分别变成多少？
2. 换掉某一部分以后，机器人是不是照着被换掉的那部分去做了：Object 任务里把配对任务的物体放进篮子，Spatial 任务里把另一只碗放到盘子上？
3. 状态序列和动作序列，哪一个起决定作用？还是有其中一个就够？
4. CF-A' 的结果和 `cf_a2_demo_siglip` 有什么不同？离线探针显示 CF-A' 不读示范图像。
5. 闭环结果和离线探针一致吗？
6. 附带：给本任务示范时（`all_task`），失败的 episode 里，有多少是抓错了东西，多少是抓对了但没放好，多少是什么都没抓起来？

**完成标准**：
- 第 8 节的里程碑全部通过验收。
- `$SW/outputs/report/REPORT.md` 逐条回答上面 6 个问题。
- 每个数字都能追溯到 `$SW/outputs/` 下的文件。

## 1. 背景

- 两个模型的结构见 `$ZW/contextflow_pi05/code/contextflow/model.py`，配置名分别是 `cf_a2_demo_siglip` 和 `cf_a2`（`contextflow/config.py`）。
- 示范是同一任务的另一条机器人示范，压成 128 个 token：
  - 图像：两路相机各 8 帧，压成 64 个 token；
  - 状态：128 步 × 8 维（末端位置 3、朝向 3、夹爪 2），压成 32 个 token；
  - 动作：128 步 × 7 维，压成 32 个 token。
- 评测时每个留出任务固定用一条示范，即 LeRobot 里该任务 episode 编号最小的那条：S1 用 1278，S2 用 1280，O1 用 814，O2 用 821（`$ZW/contextflow_pi05/data/splits.json`）。配对关系：S1↔S2，O1↔O2。
- **已有的闭环结果**（每个任务 50 次）：

| 模型 | 条件 | S1 | S2 | O1 | O2 | 合计 | 结果目录（`$ZW/contextflow_pi05/outputs/eval/` 下） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cf_a2_demo_siglip | 本任务示范 | 19 | 41 | 37 | 48 | 145/200 | `cf_a2_demo_siglip_19999/task` |
| cf_a2_demo_siglip | 不给示范 | 7 | 0 | 0 | 0 | 7/200 | `cf_a2_demo_siglip_19999/none` |
| cf_a2_demo_siglip | 三部分都换成配对任务的 | 0 | 0 | 0 | 0 | 0/200 | `cf_a2_demo_siglip_19999/mismatch` |
| cf_a2 | 本任务示范 | 35 | 30 | 25 | 48 | 138/200 | `cf_a2_19999/task` |

- **已有的离线探针**（前 5 步预测动作的平均变化）：
  - cf_a2_demo_siglip：换图像 0.0014–0.0056，状态和动作一起换 0.045–0.107，去掉示范 0.133–0.144。结果在 `$ZW/contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt`，只做了 O2、S1、O1 三个任务。
  - cf_a2：换图像 0.0003–0.0006；S1 上状态和动作一起换是 0.114。结果在 `$ZW/contextflow_pi05/outputs/report/CFA2.md`。
- **每个场景里有什么**（LIBERO 的 bddl 文件，`$ZW/../shared/libero/LIBERO/libero/libero/bddl_files/`）：
  - S1：目标碗 `akita_black_bowl_1` 在饼干盒上，另一只碗 `akita_black_bowl_2` 在柜子顶上，目标是 `(On akita_black_bowl_1 plate_1)`。
  - S2：目标碗 `akita_black_bowl_1` 在盘子旁边，另一只碗 `akita_black_bowl_2` 在 ramekin 旁边，目标同上。
  - O1：场景里有 `milk_1`、`tomato_sauce_1` 等，目标是 `(In milk_1 basket_1_contain_region)`。
  - O2：场景里有 `tomato_sauce_1`、`milk_1` 等，目标是 `(In tomato_sauce_1 basket_1_contain_region)`。

## 2. 规则

- 只做评测和离线探针，不训练、不微调任何模型。
- **不要修改** `$ZW/contextflow_pi05`（代码、输出、日志、PROGRESS.md）、`$ZW/video_icl`、`$ZW/icl`、`$ZW/embodied_icl` 下的任何文件。checkpoint 和数据只读。
- 代码改动只放在第 3 节的新 worktree 里。不要在 `$ZW/contextflow_pi05/code` 原工作区切换分支或提交。
- git 命令一律用绝对路径。以前有一次用了相对路径，worktree 被建到了错误的位置。
- 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。
- 执行记录只写 `$SW/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：t-20261126001512-qkjhj-worker-0，8×H20。M0 先用 `hostname` 核对。
- **代码**：从 `contextflow` 分支当前的 HEAD ce84a63 建 worktree：
  ```bash
  git -C /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code worktree add /high_perf_store3/users/fuhu/zero-wam/demo_swap/code -b demo_swap ce84a63
  ```
- **环境脚本** `$SW/env.sh`：照 `$ZW/contextflow_pi05/env.sh` 抄，改三处：
  - PYTHONPATH 的第一项换成 `$SW/code`；
  - 末尾加上 `$ZW/embodied_icl`，用于调用渲染修正 `eicl.cf_colorspace_eval`。这个模块会 import `libero_icl.eval_libero`，所以它会用到 `$SW/code` 里改过的评测循环；
  - 加一行 `export SW_ROOT=$ZW/demo_swap`。
- **checkpoint**（只读）：
  - `$ZW/contextflow_pi05/outputs/checkpoints/cf_a2_demo_siglip/run/19999`
  - `$ZW/contextflow_pi05/outputs/checkpoints/cf_a2/run/19999`
- **目录**：`$SW/GOAL.md`（本文件）、`$SW/PROGRESS.md`、`$SW/logs/`、`$SW/outputs/{eval,probe,report}/`。
- **GPU 和渲染**：这台机器上 EGL 设备的顺序和 CUDA 不一样（`$ZW/video_icl/outputs/report/egl_map_A.json`）。以前 A 评测前做过检查：每张卡同时起 4 个渲染进程，看画面是否都正常（`$ZW/video_icl/scripts_A/egl_ok.py`，可以只读地拿来用）。评测时 `MUJOCO_EGL_DEVICE_ID` 设成和 `CUDA_VISIBLE_DEVICES` 相同的卡号。

## 4. 代码（M1）

都在 `$SW/code` 的 `demo_swap` 分支上改。

**示范成分替换**（`contextflow/policy.py`、`libero_icl/eval_libero.py`）
- 新增三个命令行参数：`--demo_images`、`--demo_state`、`--demo_actions`，取值 `task` 或 `mismatch`，默认都是 `task`。只在 `--demo task` 时生效。
- `ContextFlowPolicy.set_task` 里分别取本任务的示范和配对任务的示范，各自调用 `_data.demo_arrays`：
  - `demo_images` 取自 `--demo_images` 指定的那一条；
  - `demo_state` 取自 `--demo_state` 指定的那一条；
  - `demo_actions` 取自 `--demo_actions` 指定的那一条；
  - `demo_mask` 为 True。

  每一部分各自按原来的规则下采样（8 帧 / 128 步），两条示范长度不同也没关系。
- 结果 json 的 `demo` 字段记下每一部分来自哪条 LeRobot episode。
- 三个参数都是默认值时，行为必须和原来完全一样。

**每次试验多记几项**（`libero_icl/eval_libero.py` 的 episode 循环）
- `other_success`：配对任务的目标是否在任何一步成立过。判断方法见第 1 节"每个场景里有什么"：
  - S1、S2 场景：`(On akita_black_bowl_2 plate_1)`，即另一只碗被放到了盘子上；
  - O1 场景：`(In tomato_sauce_1 basket_1_contain_region)`；
  - O2 场景：`(In milk_1 basket_1_contain_region)`。

  可以用 LIBERO 自己的判断函数：`env.env._eval_predicate([谓词, 物体1, 物体2])`，见 `libero/libero/envs/problems/libero_*_manipulation.py`。谓词名的大小写按 LIBERO 解析后的写法，先核对。
- `other_success_step`：配对任务的目标第一次成立时是第几步，没成立就记 null。
- `max_lift_target`、`max_lift_other`：目标物体和"另一个"物体（S1/S2 是另一只碗，O1 是番茄酱，O2 是牛奶）在 episode 里比初始高度最多高出多少米。物体位置从仿真里读，例如 `env.env.sim.data.body_xpos[...]`，具体写法先核对。
- 原来的 `success` 不变：本任务的目标成立就算成功，episode 结束。

**离线探针**（第 6 节）：把 `$ZW/embodied_icl/outputs/cf_check/demo_probe_a2.py` 复制到 `$SW/code/contextflow/demo_probe_swap.py` 再改，不要改原文件。

**CPU 单元测试**（新文件 `contextflow/tests/test_demo_swap.py`）
- 三个参数都是默认值时，组出来的示范数组和原来逐位相同。
- 只换图像时，`demo_images` 等于配对任务示范的图像，`demo_state` 和 `demo_actions` 等于本任务的；只换状态、只换动作时同理。
- 四个场景里，`other_success` 用到的物体名和区域名都存在（解析 bddl 文件核对）。
- 原有的测试（`pytest contextflow/tests`，CPU 上约 11 分钟）仍然全部通过。

**GPU 冒烟测试**：`cf_a2_demo_siglip` 在 S1 和 O1 上，每个条件跑 1 次。确认结果 json 里有新加的字段，`demo` 字段记的 episode 和条件对得上。

全部通过后提交，打 tag `demo_swap_m1`，之后评测都用这个 tag 的代码。

## 5. 闭环评测（M3）

**条件**（都给指令，`--no_prompt 0`；两个模型训练时一直有指令）

| 目录名 | `--demo_images` | `--demo_state` | `--demo_actions` | 说明 |
| --- | --- | --- | --- | --- |
| `all_task` | task | task | task | 本任务示范，重跑已有的 c1，补上新记录的几项 |
| `img_mm` | mismatch | task | task | 只换图像 |
| `state_mm` | task | mismatch | task | 只换状态 |
| `act_mm` | task | task | mismatch | 只换动作 |
| `state_act_mm` | task | mismatch | mismatch | 状态和动作一起换 |
| `all_mm` | mismatch | mismatch | mismatch | 三部分都换，重跑已有的 c3，补上新记录的几项 |

- **模型**：`cf_a2_demo_siglip` 和 `cf_a2`，都用第 19999 步。
- **任务**：S1（libero_spatial 3）、S2（libero_spatial 8）、O1（libero_object 7）、O2（libero_object 5）。
- **协议**：和 `$ZW/contextflow_pi05/logs/eval_cf.sh` 相同，这样能和已有结果对比。
  - 参数：`--policy contextflow --config <模型> --checkpoint <ckpt> --suite <suite> --task_ids <id> --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --demo task --no_prompt 0`，再加上表里的三个参数。
  - Spatial 两个任务用 `python -m libero_icl.eval_libero`（原始渲染），Object 两个任务用 `python -m eicl.cf_colorspace_eval`（纹理颜色修正）。
  - 每个进程设 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`。
- **规模**：2 个模型 × 6 个条件 × 4 个任务 = 48 个评测进程，每个 50 次。每张卡最多同时跑 3 个进程，已经有结果的跳过。先跑完 `cf_a2_demo_siglip`，再跑 `cf_a2`。
- **结果**：`$SW/outputs/eval/<模型>/<条件>/<suite>/task_XX.json`；日志 `$SW/logs/eval/<模型>_<条件>_<suite>_<id>.log`。
- **核对**：每个结果文件都要是 50 次、初始状态 0–49、seed 7、replan 5，config、checkpoint 和三个示范参数要和目录名对应，渲染方式要对。
- **复现检查**：新跑的 `all_task` 和已有的 c1（145/200、138/200）逐个初始状态对比。合计差距超过 10 次时，先确认默认路径的示范数组和原来逐位相同。确认没问题就照常往下做：后面所有比较以新跑的 `all_task` 为基准，报告里写明两次的差别。

## 6. 离线探针（M2）

- 在 `demo_probe_swap.py` 里，对每个查询帧比较以下示范：本任务示范、只换图像、只换状态、只换动作、状态和动作一起换、去掉示范。
- 记录前 5 步预测动作和真实动作的 MAE，以及相对"本任务示范"的平均变化。用同一个噪声。
- 两个模型都做，4 个留出任务都做。原脚本只做了 O2、S1、O1，这次补上 S2。
- 查询帧沿用原脚本的做法。结果写 `$SW/outputs/probe/<模型>.json` 和 `.txt`。
- 只用 1–2 张卡，几分钟就能跑完。可以在 M3 之前做，作为闭环结果的预期。

## 7. 报告（M4）

写 `$SW/outputs/report/REPORT.md`：
- **结果表**：每个模型一张，行是 6 个条件，列是 4 个任务和合计。每格写"成功 x/50，做了别的任务 y/50"。合计另给 Wilson 95% 区间。
- **配对检验**：每个条件对 `all_task`，用双侧精确 McNemar，按（任务，初始状态）配对，200 对。另外做两组：`state_mm` 对 `act_mm`，以及两个模型在同一条件下的对比。
- **失败分类**：`all_task` 的失败按抬起高度分成三类：只抬起过目标物体、抬起过另一个物体、什么都没抬起来。抬起的阈值先用 5 cm，阈值和理由写进报告。其他条件也列出同样的分类。
- **探针表**和闭环结果并排放。
- **复现检查**的结果（第 5 节）。
- **结论**：逐条回答第 0 节的 6 个问题，每个数字都要能在上面的表里找到。

## 8. 里程碑和验收

- **M0 环境**：
  - `hostname` 是 t-20261126001512-qkjhj-worker-0；
  - 8 张卡空闲，每张显存占用低于 4 GB，没有别的计算进程；
  - 渲染检查：每张卡同时起 4 个渲染进程，画面都和以前的自检值一致（俯视标准差 50.26、腕部 63.29）。只用画面正常的卡；
  - 结果写进 PROGRESS.md。
- **M1 代码**：第 4 节的单元测试和原有测试全部通过，冒烟测试通过，打好 tag `demo_swap_m1`。
- **M2 探针**：两个模型、4 个任务的探针结果都写好。
- **M3 评测**：48 个结果文件齐全，全部通过第 5 节的核对，复现检查做完。
- **M4 报告**：REPORT.md 按第 7 节写完。

预计用时：M0 约 15 分钟，M1 约 1–2 小时，M2 不到 30 分钟，M3 约 1 小时，M4 约 30 分钟。

## 9. 什么时候停下来问我

- `hostname` 不对，或者 GPU 被别的任务占着。
- 所有卡的渲染都不正常。
- 要完成任务就必须改 `$ZW/contextflow_pi05` 或其他目录里已有的文件。
- 单元测试失败，而且找不到原因。
- 默认路径（三部分都是 `task`）组出来的示范和原来不一样，而且修不好。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- 训练或微调任何模型。
- video_icl 里的视频模型（vid_*）。
- 不给指令的条件。
- 换示范的其他方式，比如屏蔽某一部分、换成同任务的另一条示范。

## 附：goal 文本

在 qkjhj 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/demo_swap/GOAL.md 在本机（t-20261126001512-qkjhj）完成示范成分替换实验：M0 环境检查；M1 在新 worktree demo_swap/code 里加示范成分替换和"做了别的任务"等记录，测试通过后打 tag demo_swap_m1；M2 离线探针；M3 两个模型（cf_a2_demo_siglip、cf_a2）× 6 个条件 × 4 个留出任务的闭环评测；M4 写 demo_swap/outputs/report/REPORT.md。完成标准：第 8 节的里程碑全部通过验收，REPORT.md 逐条回答第 0 节的 6 个问题，每个数字都能追溯到 demo_swap/outputs/ 下的文件。执行记录只写 demo_swap/PROGRESS.md。不要修改 contextflow_pi05、video_icl、icl、embodied_icl 下的任何文件，不训练模型。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
