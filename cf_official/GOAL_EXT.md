# 任务书（扩展）：官方 ContextFlow 怎样使用示范——平移后的示范、去掉指令或示范、换一条示范、离线探针

给 t-20261126001512-qkjhj 上的 goal 会话使用，写于 2026-12-02，同日改写。只做评测，不训练模型。

本任务是同目录 `GOAL.md`（主任务）的扩展。两份任务书在同一台机器上，由同一个会话先后做：
- 官方代码、各个 Python 环境、权重和基础外挂模块都由主任务建好，本任务只读使用。
- 主任务 M1 写出 `READY_M1.json` 以后，X0、X1 的代码和单元测试就可以做，可以趁主任务 M2 跑评测的时候写。
- 本任务的 GPU 评测格子（X2）等主任务 M2 的评测全部跑完再开始，不和它抢卡。

本文件没写到的协议细节，照 `GOAL.md` 做。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$CO=$ZW/cf_official`（主任务目录），`$EXT=$CO/ext`（本任务目录）。

## 0. 目标

主任务回答"官方模型在挪动、交换物体，以及替换示范组成部分时表现如何"。本任务补上 CF\* 做过、主任务没做的几项检验：
1. **平移后的示范**：把示范的末端轨迹按物体的实际位移平移过去（relayout 的 R7 做法，位移从仿真器读取），官方模型会不会跟着走？挪动和交换后的成功率能恢复多少？和 CF\* 做同一实验的结果（relayout 的 `cf_a2_rt`）比怎样？
2. **不给指令**（示范照常）：成功率还剩多少？示范本身能不能说明要做哪个任务？
3. **去掉示范**（只给指令）：成功率还剩多少？
4. **换一条示范**：用同一任务的第 2、第 3 条示范，成功率波动多大？
5. **离线探针**：把示范的图像、状态、动作分别换成配对任务的，或者去掉示范、去掉指令，官方模型预测的动作会变多少？和 CF\* 的探针比怎样？
6. **结论**：把这些结果和主任务的结论放在一起，官方模型是怎样使用示范的？

**完成标准**：
- 第 6 节的里程碑全部通过验收。
- `$CO/outputs/report/REPORT_EXT.md` 逐条回答上面 6 个问题。
- 每个数字都能追溯到 `$CO/outputs/eval/ext/` 下的文件，或者主任务、已有项目的结果文件。

## 1. 背景

### 1.1 主任务提供的东西

主任务 M1 完成后会写 `$CO/READY_M1.json`。里面有：
- tag `official_m1` 的提交号；
- 三个环境（官方服务端、官方客户端、我们的客户端）的路径和环境脚本。官方客户端没有单独的环境，在我们的环境里跑；
- 服务端、客户端的启动命令模板；
- checkpoint 路径和 MANIFEST 哈希；
- 请求字段说明，以及两个扩展点：服务端构造示范的函数 `build_demo(task_index, request)`，客户端构造请求的函数；
- 实测的显存和耗时。

主任务的外挂模块在 `$CO/lib/`：
- `serve_official.py`：服务端，支持请求字段 `demo_parts`，也就是图像、状态、动作分别取自哪个 LeRobot episode；
- `official_client.py`：客户端策略 `OfficialPolicy`；
- `official_eval.py`：入口，接颜色修正和 `layout_eval`。

主任务的评测结果在 `$CO/outputs/eval/official/`，本任务做配对比较时要用。

### 1.2 要对比的已有结果（只读）

- **CF\* 的平移后示范**（relayout R7，`$ZW/relayout/outputs/eval/cf_a2_rt/`，表在 `$ZW/relayout/outputs/report/LAYOUT_R7.md`），4 个留出任务合计：

  | | 不动 | 挪 5 cm | 挪 10 cm | 交换（O1+O2） |
  | --- | --- | --- | --- | --- |
  | CF\* | 138/200 | 111/200 | 68/200 | 0/100 |
  | CF\* + 平移后的示范 | 135/200 | 122/200 | 99/200 | 48/100（O1 0、O2 48） |

  "不动"那一列也不完全一样（135 对 138）。原因是即使不扰动，当前初始状态里物体的位置和示范场景也差几厘米，平移会按这几厘米修正示范。
- **不给指令、去掉示范**（`$ZW/contextflow_pi05/outputs/eval/`，4 个留出任务合计，/200）：
  - CF-R：c2（无示范）0，c4（不给指令）38；
  - CF-P：c2 43，c4 45；
  - CF\*+DS：无示范 7（`cf_a2_demo_siglip_19999/none`）。
  - CF\* 本身没有测过这两项。注意这些结果的 S1、S2 是原始渲染。
- **CF\* 的离线探针**（`$ZW/demo_swap/outputs/probe/cf_a2.json` 和 `.txt`）：前 5 步动作的平均绝对变化，S1 / S2 / O1 / O2：
  - 换图像 .0006 / .0005 / .0004 / .0005；
  - 换状态 .0241 / .0129 / .0306 / .0258；
  - 换动作 .1056 / .1010 / .0255 / .0245；
  - 状态和动作都换 .1142 / .1106 / .0522 / .0460；
  - 全换 .1142 / .1105 / .0521 / .0460；
  - 去掉示范 .1191 / .1469 / .0936 / .0968。

  `cf_a2_demo_siglip.json` 是 CF\*+DS 的同样结果。

### 1.3 平移后示范的做法（照 relayout R7）

- **代码**：`$ZW/relayout/code/relayout/retarget.py`（提交 f7a82b9），函数 `retarget_arrays(state, actions, d_t, d_p)`。它依赖 `relayout/gen.py` 里的 `phases`、`offset_schedule` 和 `G_STEADY`。
  - 偏移曲线 o(t)：接近目标时从 0 渐变到目标物体的位移 d_T；抓取和抬起时保持 d_T；运送途中从 d_T 渐变到放置物的位移 d_P；松开以后保持 d_P。
  - 状态的末端位置加 o(t)。动作的位置部分加 (o(t+1) − o(t)) / G，并截到 [−1, 1]。
  - 示范图像不动。
- **位移**：每次试验在第一次推理时（10 步等待之后）从仿真器读取，等于"当前落稳的位置"减去"在示范自己的场景里的位置"。
  - 示范场景的位置在 `$ZW/relayout/outputs/retarget/demo_sources.json` 里。A8 示范对应的 HDF5 原始示范是：S1 demo_1、S2 demo_7、O1 demo_32、O2 demo_11。
  - 目标物体和放置物（relayout 的 `SPEC`）：S1、S2 是 `akita_black_bowl_1` 和 `plate_1`；O1 是 `milk_1` 和 `basket_1`；O2 是 `tomato_sauce_1` 和 `basket_1`。
- **官方模型的不同之处**：官方服务端从 LeRobot 数据集自己取示范，然后取帧、归一化。所以本任务把平移后的完整状态序列和动作序列放进请求发给服务端，由服务端按官方的方法取帧、归一化，图像仍从数据集取。

## 2. 规则

- 只做评测，不训练、不微调任何模型。
- **只写自己的地盘**：`$EXT/`、`$CO/PROGRESS_EXT.md`、`$CO/logs/ext/`、`$CO/outputs/eval/ext/`、`$CO/outputs/report/REPORT_EXT.md`。
- **不写**：主任务的文件（`$CO/lib`、`$CO/scripts`、`$CO/tests`、`$CO/code_*`、`$CO/layout_lib`、`$CO/checkpoints`、`$CO/outputs/eval/official`、环境目录、`READY_M1.json`、`GOAL*.md`、`PROGRESS.md`），以及 `GOAL.md` 第 2 节列出的只读目录。
- **主任务的代码用 tag 固定的版本**：`git clone $CO $EXT/core`，然后 detached 到 `official_m1`，只读导入。主任务在 M1 之后还会继续提交，不要直接导入 `$CO/lib`。
- **不改官方代码，也不改主任务的模块。** 需要的新功能在 `$EXT/lib/` 里包一层，用主任务留的两个扩展点。
- `$EXT` 本身 `git init` 成独立的仓库，跟踪 `lib/`、`scripts/`、`tests/`。`.gitignore` 排除 `core/`、`relayout_code/`、`.cache/`。
- JAX 编译缓存放 `$EXT/.cache/jax/<hostname>`。临时文件也放 `$EXT/.cache/`。
- git 命令一律用绝对路径。后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。运行时设 `PYTHONDONTWRITEBYTECODE=1`。
- 凭据不写进任何文件和日志。
- 执行记录只写 `$CO/PROGRESS_EXT.md`，按里程碑写，带 UTC 时间和主机名。

## 3. 环境和目录

- **机器**：t-20261126001512-qkjhj，8×H20，和主任务同一台。GPU 的检查以主任务 M0 为准；X2 开始前再看一次，确认主任务的评测进程都已经结束。
- **环境**：全部用主任务建好的，路径以 `READY_M1.json` 为准，只读。
- **代码**：
  ```bash
  git clone /high_perf_store3/users/fuhu/zero-wam/relayout/code /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/relayout_code
  git -C /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/relayout_code checkout --detach f7a82b9
  # READY_M1.json 出现以后：
  git clone /high_perf_store3/users/fuhu/zero-wam/cf_official /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/core
  git -C /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/core checkout --detach official_m1
  ```
  - `relayout_code` 里也有一个 `contextflow` 包。PYTHONPATH 里把它放在主任务的 `code_cf` 后面，保证 `contextflow` 仍然来自 `code_cf`，只从它导入 `relayout.retarget` 和 `relayout.gen`。
  - 如果导入有冲突，就把 `retarget_arrays`、`phases`、`offset_schedule`、`G_STEADY` 原样复制到 `$EXT/lib/retarget_copy.py`，注明来源文件和提交号，并用单元测试核对输出和原函数逐位相同。
- **环境脚本**：`$EXT/env_ext.sh`，在主任务的客户端环境脚本基础上改 PYTHONPATH，依次是 `$EXT/lib`、`$EXT/core/lib`、主任务原有的各项、`$EXT/relayout_code`（放最后）。
- **数据**（只读）：LeRobot 数据集、分词器和主任务相同；`$ZW/relayout/outputs/retarget/demo_sources.json`；`$ZW/demo_swap/outputs/probe/cf_a2.json`（探针的查询帧）。

## 4. 评测条件

协议和主任务的 M2b 相同：
- 我们的客户端，颜色修正，`layout_eval`（tag `layout_m1`）；
- 50 个初始状态、seed 7、每 5 步重新规划；
- 除"不给指令"以外都给真实指令。

| 组 | 名字 | 内容 | 任务 | 格子数 |
| --- | --- | --- | --- | --- |
| 平移后的示范 | `rt_none`、`rt_shift5`、`rt_shift10` | 扰动分别是 `none`、`shift5`、`shift10`，示范按位移平移 | S1 S2 O1 O2 | 12 |
| | `rt_swap` | 扰动 `swap`，示范按位移平移 | O1 O2 | 2 |
| 等价检查 | `arrays_identity` | 扰动 `none`，把数据集里原样的状态和动作通过新请求字段发过去 | O2 | 1 |
| 指令和示范 | `no_prompt` | 指令为空字符串，示范照常 | S1 S2 O1 O2 | 4 |
| | `no_demo` | 示范全部屏蔽，给指令 | S1 S2 O1 O2 | 4 |
| 换一条示范 | `demo_ep2`、`demo_ep3` | 三个部分都用这个任务在 LeRobot 数据集里按 episode 编号排第 2、第 3 的那条 | S1 S2 O1 O2 | 8 |

合计 31 个格子，每格 50 次。另做离线探针，不用仿真器（见第 5 节）。

- 平移格子的扰动、方向和位移，和主任务、layout_test 的同一格逐次相同，要核对。
- `arrays_identity` 必须和主任务的 `none` O2 格逐个初始状态完全一致（成功与否和步数都一样）。对不上时先停下来排查，不跑别的平移格子。

## 5. 代码

- **`$EXT/lib/serve_ext.py`**（包住主任务的服务端）：在 `build_demo` 外面包一层，增加两个请求字段。
  - `demo_arrays`：完整长度的状态序列（T×8）和动作序列（T×7）。用它替换从数据集读到的那两样，再按官方的方法取帧、归一化。图像不变。
  - `demo_off`：把示范图像、状态、动作的掩码全部设成 False。官方模型的压缩器读这些掩码（`incontext_image_masks`、`incontext_state_masks`、`incontext_action_masks`）。
  - 示范缓存的键要包含这两个字段。请求里没有这两个字段时，直接调用主任务原来的 `build_demo`。
- **`$EXT/lib/ext_eval.py`**（包住主任务的入口）：增加 `--retarget`、`--no_prompt`、`--demo_off`、`--demo_episode <k>`、`--arrays_identity` 几个选项。
  - `--retarget`：策略要能拿到环境（照 relayout `RetargetPolicy.attach_env` 的写法）。每次试验第一次推理时读出 d_T、d_P，用 `retarget_arrays` 改写 A8 示范的完整状态和动作，通过 `demo_arrays` 发出去。
  - 改写的基础数组从 LeRobot 数据集 `physical-intelligence/libero` 读，和官方服务端读的是同一处。还要核对它和 relayout 用的数组（`contextflow_pi05/data/libero4` 里同一条 episode）是否一致，写下最大差值。
  - 每次试验记录 d_T、d_P 和改写后数组的哈希，写进结果文件。
  - 结果文件格式和主任务相同，另外写明条件名和 `$EXT` 仓库的 git 版本。
- **`$EXT/lib/probe_official.py`**（离线探针，在官方服务端环境里直接加载策略，不起服务）：
  - 查询帧照搬 `demo_swap/outputs/probe/cf_a2.json` 的 `tasks.<任务>.query_frames`：每个留出任务 24 帧，取自 3 条不是测试示范的 episode。观测（两路图像、状态）和真值动作从 LeRobot 数据集的同一帧取。
  - 变体：本任务示范、只换图像、只换状态、只换动作、状态和动作都换、全换（以上照 demo_swap 的配对）、去掉示范、去掉指令。
  - 指标和 demo_swap 一样：前 5 步预测动作（7 维，环境单位）的 `mae` = 平均 |预测 − 真值|，`change` = 平均 |预测 − 本任务示范时的预测|。同一查询帧的所有变体用同一个噪声。
  - 结果写 `$CO/outputs/eval/ext/probe/official.json` 和 `.txt`。
- **单元测试**（`$EXT/tests/`）：
  - 不需要权重的先做：`retarget_arrays` 的导入版本和复制版本（如果复制了）逐位相同；d_T = d_P = 0 时改写前后的数组相同；查询帧列表和 demo_swap 的一致。
  - 需要权重的：
    - `demo_arrays` 发原样数组时，服务端拼出的示范和不发时逐位相同，同一随机数下动作也逐位相同；
    - `demo_off` 时，换掉示范内容，输出完全不变，而且和不屏蔽时不同；
    - 空指令能正常推理。
- **GPU 冒烟测试**：`rt_shift10` 在 O2 上 2 次；`no_prompt`、`no_demo`、`demo_ep2` 各 1 次。确认结果文件、录像、服务端日志里的示范来源都对。
- 通过后在 `$EXT` 仓库提交，打 tag `ext_m1`。

## 6. 里程碑和验收

- **X0 准备**（在主任务 M2 跑评测时做，不占 GPU）：
  - 建 `$EXT` 仓库，克隆 `relayout_code`；读懂官方的 `custom_dataset.py`、`transforms.py` 里的 `InjectDemoFromCustomDataset`、`models/contextflow.py` 里掩码的用法；
  - 写好第 5 节的代码和不需要权重的单元测试。
- **X1 代码**：克隆 `core`（主任务 M1 之后 `READY_M1.json` 已经在了），跑完第 5 节的全部单元测试。冒烟测试要用 GPU，等主任务 M2 的评测跑完再做。通过后打 tag `ext_m1`。
- **X2 评测**：先跑 `arrays_identity`，通过后再跑其余 30 个格子；离线探针跑完；全部结果文件通过核对。核对内容：50 次、初始状态 0–49、seed 7、replan 5，条件名、示范来源和版本都对，平移格子的位移和 layout_test 一致。
- **X3 报告**：写 `$CO/outputs/report/REPORT_EXT.md`，内容如下：
  - **设置**：版本，和主任务的关系，各条件的定义。
  - **平移后的示范**：
    - 成功率表；
    - 和官方模型在同一扰动下不平移的结果（主任务）逐个初始状态配对比较；
    - 和 CF\* 的同一实验（relayout `cf_a2_rt`）并排比较；
    - 第一次合上离老、新位置更近的次数；
    - 挪 10 cm 时"不动时成功、变成去老位置而失败"的比例。
  - **指令和示范的对照**、**换一条示范**：每个任务的成功次数，和主任务的 `none` 配对比较；CF-R、CF-P、CF\*+DS 的同类结果列在旁边，注明渲染不同。
  - **离线探针**：和 CF\*、CF\*+DS 的探针表并排。
  - **结论**：逐条回答第 0 节的 6 个问题。第 6 个问题要结合主任务的 REPORT.md。

  如果写报告时主任务的 REPORT.md 还没写完，先把它写完，再写本报告。

预计用时：X0 2–3 小时（主要是读代码、写代码，和主任务 M2 同时进行）；X1 约 1 小时；X2 约 1–1.5 小时；X3 约 1 小时。

## 7. 什么时候停下来问我

- 主任务的模块没有留扩展点，不改 `$CO/lib` 就做不了第 5 节的功能。
- `arrays_identity` 和主任务的 `none` 对不上，或者 `demo_off` 的单元测试不通过，而且找不到原因。
- 要完成任务就必须改官方代码、主任务的文件，或者往只读目录里写文件。
- GPU 被别的任务占着，或者所有卡的渲染都不正常。

其他决定自己做，写进 PROGRESS_EXT.md。

## 8. 不在本任务范围内

- 主任务的内容：官方流程复现、改动位置的 22 个格子、渲染对照、示范组成部分替换。
- 训练或微调任何模型。
- DINOv2 跟踪、人手视频、官方另外 4 个留出任务。
- 修改任何论文稿。

## 附：goal 文本

正常情况下不单独开会话：`GOAL.md` 附录里的 goal 已经包括本任务，主任务做完后在同一个会话里接着做。只有主任务的会话中断了，才在 qkjhj 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cf_official/GOAL_EXT.md 在本机做官方 ContextFlow 的扩展评测（主任务 GOAL.md 已在本机做完 M1，READY_M1.json 已经写好）：X0 建 cf_official/ext 仓库，克隆 relayout 代码到 ext/relayout_code 并切到 f7a82b9，读懂官方的示范构造和掩码，写好 ext/lib 的服务端外挂 serve_ext.py、入口 ext_eval.py、离线探针 probe_official.py 和不需要权重的单元测试；X1 把主任务代码按 tag official_m1 克隆到 ext/core，主任务 M2 的评测跑完后跑全部单元测试和冒烟测试，打 tag ext_m1；X2 先跑 arrays_identity 等价检查，通过后跑其余 30 个格子（平移后的示范 14 个、不给指令 4 个、去掉示范 4 个、换第 2/3 条示范 8 个）和离线探针；X3 写 cf_official/outputs/report/REPORT_EXT.md，和主任务、relayout 的 cf_a2_rt、demo_swap 的探针逐个配对比较。完成标准：第 6 节的里程碑全部通过验收，REPORT_EXT.md 逐条回答第 0 节的 6 个问题，每个数字都能追溯到结果文件。执行记录只写 cf_official/PROGRESS_EXT.md。只写 cf_official/ext、cf_official/logs/ext、cf_official/outputs/eval/ext、REPORT_EXT.md 和 PROGRESS_EXT.md；不改官方代码和主任务的文件，不往 contextflow_pi05、layout_test、demo_swap、relayout、video_icl、icl、embodied_icl、paper_icml2027、shared 和 LeRobot 缓存目录里写任何文件；不训练模型；凭据不写进文件和日志。遇到第 7 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
