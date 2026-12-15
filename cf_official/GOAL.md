# 任务书：测官方 ContextFlow 权重——复现留出任务的成功率，并检查它是不是也在重放示范轨迹

给 t-20261126001512-qkjhj 上的 goal 会话使用，2026-12-02 改写。只做评测，不训练模型。

- 本文件是主任务。扩展任务 `GOAL_EXT.md` 也在 qkjhj 上做，由同一个会话在主任务之后接着做；扩展的 X0（写代码）可以在主任务 M2 跑评测的时候做。
- **和上一版的区别**：
  - 准备工作已经在我的机器上做完：官方代码、三个 run 的权重、服务端环境、CPU 上的加载和推理检查（第 3 节）。M0 只做核对。
  - 官方客户端的 Python 3.8 环境不建，M2a 在我们的环境里跑官方客户端。
  - M2a 测三个 run。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$CO=$ZW/cf_official`（本任务的目录）。

## 0. 目标

我们原以为 ContextFlow（arXiv:2609.06852）没有公开代码和权重，所以 `demo_swap`、`layout_test`、`relayout` 测的都是我们在 π0.5 上的复现 CF\*（配置 `cf_a2`）。结论是：CF\* 在留出任务上的成功，大部分来自重放示范轨迹，它没有看物体现在在哪。

实际上官方已经公开了代码（https://github.com/dingjiansw101/ContextFlow ，提交 `c6dee891f0afd520aec5a8869891e9b06b99f856`）和三次训练的权重（Google Drive）。本任务用同样的工具直接测官方模型。

要回答的问题：
1. 用官方的评测流程（官方的策略服务端和评测客户端），三个 run 在 4 个留出任务（S1、S2、O1、O2）上的成功率各是多少？和论文的 86 / 42 / 76 / 90%（平均 73.5%）对得上吗？
2. 换成我们的评测协议（我们的 LIBERO 环境、纹理颜色修正、同一条固定示范、50 个初始状态、seed 7、每 5 步重新规划），run1 的成功率是多少？和 CF\* 的 138/200 比怎样（按任务和初始状态配对）？
3. 把目标物体挪开 5 cm、10 cm，或者和另一个物体交换位置（和 `layout_test` 完全相同的扰动），官方模型的成功率怎么变？机器人去的是老位置还是新位置？和 CF\*、B1、开环重放示范比怎样？
4. 把示范的图像、状态、动作分别换成配对任务示范的（和 `demo_swap` 相同的条件），官方模型的成功率怎么变？它会不会去完成配对任务？
5. 不扰动时，官方模型和"开环照抄示范动作"（`relayout` 的 `replay_open`）分不分得出来？
6. 结论：官方的 ContextFlow 是不是也在重放示范轨迹？

**完成标准**：
- 第 8 节的 T1 里程碑全部通过验收。
- `$CO/outputs/report/REPORT.md` 逐条回答上面 6 个问题。
- 每个数字都能追溯到 `$CO/outputs/` 下的文件。

## 1. 背景

### 1.1 官方发布的内容（已核实）

- **代码**：openpi 的 fork，JAX 实现。
  - 模型在 `src/openpi/models/contextflow.py`；
  - 训练配置在 `src/openpi/training/config_libero.py`，名字是 `ContextFlow`；
  - 评测客户端是 `examples/libero/main_incontext.py`，说明在 `examples/libero/LIBERO_README.md`。
- **权重**：Google Drive 文件夹 `ContextFlow_Data`（id `1Bf5j90lifJ9kPy2YSQG1bp5FKWZwzTES`）里有三次训练：`ContextFlow/ContextFlow_run{1,2,3}/19999`。README 的评测命令用的是 run1。
- **配置 `ContextFlow`**：
  - 从 π0 base 初始化，不是 π0.5；
  - 上下文专家是 `gemma_300m_v2`：宽 2048、18 层、MLP 4096，和 CF\* 的上下文专家相同；动作专家 `gemma_300m_lora`；
  - 示范取 8 帧、128 步状态和动作；
  - 20k 步，batch 32，seed 42。
- **训练任务**：训练时去掉了 `LIBERO_UNSEEN_TASKS` 里的 8 个任务，所以训练用 32 个任务。去掉的 8 个是：
  - libero_spatial：S1、S2；
  - libero_object：O1（牛奶）、O2（番茄酱罐）；
  - libero_goal："put the bowl on the plate"、"put the bowl on the stove"；
  - libero_10："put the white mug on the plate and put the chocolate pudding to the right of the plate"、"put both the alphabet soup and the tomato sauce in the basket"。

  CF\* 用的是 36 个训练任务，比官方多后面 4 个，其中最后一个要拿番茄酱罐，也就是 O2 的目标物体。TO1、TO2 两个训练任务在两边都是训练任务。

### 1.2 官方的评测流程

- **分成服务端和客户端**：
  - 服务端：`scripts/serve_policy.py policy:checkpoint --policy.config=ContextFlow --policy.dir=<checkpoint> --policy.inference_dtype=float32`，环境变量 `JAX_DEFAULT_MATMUL_PRECISION=float32`。README 说上下文模型要用 float32 推理。
  - 客户端：`main_incontext.py --task-suite-name <libero_spatial|libero_object> --num-trials-per-task 50`。默认只测留出任务，seed 7，等待 10 步，每 5 步重新规划，图像旋转 180° 后补边缩放到 224，最大步数 Spatial 220、Object 280。
- **示范由服务端自己取，客户端不发示范**：
  - 客户端只发当前观测、指令、`task_index`（从 `$LEROBOT_HOME/physical-intelligence/libero/meta/tasks.jsonl` 查）和 `"split": "test"`。
  - 服务端的 `InjectDemoFromCustomDataset`（`src/openpi/transforms.py`）从 LeRobot 数据集 `physical-intelligence/libero` 里取示范。`split == "test"` 时不随机，取这个任务的第一条（`select_incontext_episode` 返回 `other_episodes[0]`），并且按 `task_index` 缓存。
  - 帧和动作的取法是 `np.linspace(0, num_frames - 1, num=…, dtype=int)`，向下取整。CF\* 用的是四舍五入，所以取到的帧可能差一帧。
- **示范应该就是我们的 A8 示范。** 各任务编号最小的 episode 如下，和 CF\* 用的示范相同：

  | 任务 | LIBERO | task_index | 第一条 episode（长度） |
  | --- | --- | --- | --- |
  | S1 | libero_spatial 3 | 35 | 1278（101 步） |
  | S2 | libero_spatial 8 | 36 | 1280（107 步） |
  | O1 | libero_object 7 | 25 | 814（175 步） |
  | O2 | libero_object 5 | 28 | 821（132 步） |
  | TO1 | libero_object 9（橙汁） | 20 | 807（143 步） |
  | TO2 | libero_object 4（番茄酱瓶） | 21 | 808（148 步） |

  服务端每个任务第一次取示范时会打日志 `[InjectDemoFromCustomDataset] Test task: '…' (index=…), demo episode(s): […]`，M2 要核对。我在 CPU 上检查时，S1 打出的是 `[1278]`。
- **版本**：
  - 官方服务端：Python 3.11，jax 0.5.0，flax 0.10.2，lerobot @ 6674e368（`uv.lock`）。
  - 官方客户端：Python 3.8，mujoco 3.2.3，robosuite 1.4.1（`examples/libero/requirements.txt`）。LIBERO 是子模块 `third_party/libero`（f78abd6）。
  - 我们的环境 `$ZW/conda_envs/openpi`：Python 3.11.16，mujoco 3.8.1，robosuite 1.4.1，jax 0.5.3，flax 0.10.2。
  - 我们的 mujoco 比官方客户端新，会按 sRGB 处理部分纹理，所以要用 `eicl.cf_colorspace_eval` 的纹理颜色修正，画面才和训练数据一致。

### 1.3 要对比的已有结果（只读）

- **CF\* 的改动位置评测**（`$ZW/layout_test/outputs/eval/cf_a2/`，报告 `$ZW/layout_test/outputs/report/REPORT.md`）。协议：包装模块 `layout_eval`（tag `layout_m1`），6 个任务都用颜色修正。

  | | 不动 | 挪 5 cm | 挪 10 cm | 交换 |
  | --- | --- | --- | --- | --- |
  | CF\* 留出 4 个任务 | 138/200 | 111/200 | 68/200 | 0/100（O1+O2 不动时 73/100） |
  | CF\* 训练 TO1+TO2 | 100/100 | 84/100 | 28/100 | 0/100 |
  | B1（用示范微调 100 步）留出 | 161/200 | 145/200 | 127/200 | 14/100（不动时 94/100） |

  同一目录下还有 `cf_a2_demo_siglip`、`b1`、`vid_a_robot`、`b0` 的结果。
- **开环照抄示范**（`$ZW/relayout/outputs/eval/replay_open/` 和 `replay_state/`，同一个包装模块、同样的协议、同样的 A8 示范）：留出任务不动 142/200，挪 5 cm 25/200，挪 10 cm 0/200，交换 0/100。CF\* 和它不动时配对比较，p = 0.74。
- **CF\* 的示范组成部分替换**（`$ZW/demo_swap/outputs/eval/cf_a2/<条件>/`，报告 `$ZW/demo_swap/outputs/report/REPORT.md`）：本任务示范 138，只换图像 131，只换状态 97，只换动作 4，状态和动作都换 0，全换 0（/200）。
  - 注意：demo_swap 里 S1、S2 是原始渲染，O1、O2 是颜色修正后的渲染。和本任务比较时，S1、S2 只能作参考，O1、O2 可以逐个初始状态配对。
- **论文的数**：S1 86%、S2 42%、O1 76%、O2 90%，即 43、21、38、45 次（/50），合计 147/200。论文没写是哪个 run，还是几个 run 的平均。

## 2. 规则

- 只做评测，不训练、不微调任何模型。
- **只读**：
  - `$ZW/contextflow_pi05`、`$ZW/layout_test`、`$ZW/demo_swap`、`$ZW/relayout`、`$ZW/video_icl`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/paper_icml2027`、`/high_perf_store3/users/fuhu/shared`，以及 `/high_perf_store3/users/fuhu/.cache/huggingface/lerobot`。它是软链接，实际指向 `shared/datasets/libero_lerobot`。
  - 不要往这些地方写任何文件，包括 `__pycache__`、数据集缓存和 git worktree 元数据。需要它们的代码时用 `git clone` 到 `$CO` 下。
- **我准备好的东西只用不改**：`$CO/code_official`、`$CO/checkpoints`、`$CO/tools`、`$CO/scripts/prep`、`$CO/logs/prep`。缓存 `$CO/.cache/lerobot` 和 `$CO/.cache/hf_datasets` 可以读，HF datasets 往里写锁文件也可以，但不要删改里面的数据。
- **不改官方代码。** 需要的改动（服务端离线读数据、指定示范、我们的客户端）都写成 `$CO/lib/` 下的外挂模块，在进程里替换官方对象或配置，不改 `code_official` 里的文件。
  - 不带新字段的请求，外挂服务端的行为必须和官方服务端完全一样：同样的输入和随机数种子，输出的动作逐位相同。
- **不往 `$ZW/conda_envs` 和 `$CO/tools/fallback_env` 里装包。** 缺包时在 `$CO/envs/` 下另建 `--system-site-packages` 的 overlay venv，版本写进 PROGRESS.md。
- **工程约定**：
  - git 命令一律用绝对路径。
  - 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。
  - 运行时设 `PYTHONDONTWRITEBYTECODE=1`。
- **缓存和临时文件**：根目录的 `/tmp` 可能快满了。`XDG_CACHE_HOME`、`TMPDIR` 和 JAX 编译缓存都放在 `$CO/.cache/` 下。JAX 编译缓存按主机分目录：`$CO/.cache/jax/<hostname>`。
- **凭据**：任何 token、密码、OAuth 凭据都不能写进被 git 跟踪的文件、日志或 PROGRESS.md。
- 执行记录只写 `$CO/PROGRESS.md`，按里程碑写，带 UTC 时间和主机名。
- **扩展任务的地盘**：`$CO/ext/`、`$CO/PROGRESS_EXT.md`、`$CO/logs/ext/`、`$CO/outputs/eval/ext/`、`$CO/outputs/report/REPORT_EXT.md` 属于扩展任务，主任务阶段不写。`$CO` 仓库的 `.gitignore` 要排除 `ext/`。

## 3. 环境和目录

### 3.1 已经准备好的（2026-12-02，在我的机器上做的）

- **官方代码**：`$CO/code_official`，提交 c6dee89，LIBERO 子模块 `third_party/libero` 在 f78abd6，已拉取，带 405 MB 的 assets。
- **权重**：`$CO/checkpoints/ContextFlow/ContextFlow_run{1,2,3}/19999`。
  - 每个约 6.9 GiB，都有 `params/` 和 `assets/physical-intelligence/libero/norm_stats.json`。
  - 清单在 `$CO/checkpoints/MANIFEST_ContextFlow_run{1,2,3}.txt`，每行是相对路径、大小和 sha256。
- **服务端环境**：`$CO/tools/fallback_env`。
  - 这是 `--system-site-packages` 的 venv，底座是 `$ZW/conda_envs/openpi`。没用 `uv sync`，因为走代理的 PyPI 太慢。
  - 额外装了：
    - s3fs 2024.9.0 和 types-boto3[boto3,s3] 1.35.81，来自阿里云镜像；
    - lerobot @ 6674e368，即 `uv.lock` 里的版本，用 GitHub 源码包加 `--no-deps` 装。底座环境里的 lerobot 也叫 0.1.0，但是另一个提交，`LeRobotDatasetMetadata` 没有官方代码要用的 `local_files_only` 参数。
  - 和 `uv.lock` 不同的版本：jax 0.5.3（lock 0.5.0）、orbax-checkpoint 0.11.13（0.11.1）、transformers 4.53.2（4.48.1）。
- **CPU 检查**：脚本 `$CO/scripts/prep/cpu_load_test.{sh,py}`，结果在 `$CO/logs/prep/cpu_load_test.{json,log}`。
  - 做法：按 `serve_policy.py` 的方式建策略（`create_trained_policy_incontext`，float32），对一个 S1 请求推理一次。
  - 结果：三个 run 都能加载（run1 150 s，包括第一次生成数据集缓存；run2、run3 各 11 s），每次推理 77–79 s，动作 50×7、全部有限；服务端日志里的示范都是 episode 1278。
  - 检查前后 shared 里数据集的 `meta/` 没有变化。GPU 上要重新检查。
- **LeRobot 数据**：
  - 私有根目录 `$CO/.cache/lerobot/physical-intelligence/libero`：`meta/` 是从 shared 复制的，`data/` 是指向 `shared/datasets/libero_lerobot/data` 的软链接。这样 lerobot 不会往 shared 里写东西。
  - HF datasets 的 arrow 缓存已经在 `$CO/.cache/hf_datasets` 生成好，33 GB。用同样的路径就能直接复用。

### 3.2 服务端必须的设置

照 `$CO/scripts/prep/cpu_load_test.sh` 抄，在 GPU 上去掉 `JAX_PLATFORMS=cpu` 和 `CUDA_VISIBLE_DEVICES=`。具体是：
- `PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src`，不要放我们的 openpi。
- `HF_LEROBOT_HOME=$CO/.cache/lerobot`、`HF_DATASETS_CACHE=$CO/.cache/hf_datasets`、`HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`。
- **服务端进程里不能设 `LEROBOT_HOME`**：这个版本的 lerobot 看到它会直接报错。
- `OPENPI_DATA_HOME=$ZW/icl/.cache/openpi`，里面有分词器。如果代码要往这里写东西，就复制到 `$CO/.cache/openpi/` 再用。
- `JAX_DEFAULT_MATMUL_PRECISION=float32`，`inference_dtype=float32`。
- **`policy_local_files_only=True`**：官方配置默认是 False，会去 HF hub 查数据集版本，离线时报错。
  - 外挂服务端里用 `dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, policy_local_files_only=True))` 改配置对象，CPU 检查就是这样做的。
  - 这是环境上的必要改动，不影响模型和示范。报告里注明，M2a 也同样这样做。

### 3.3 客户端

- **官方客户端**（M2a）：不建 Python 3.8 环境，在 `$ZW/conda_envs/openpi` 里跑 `code_official/examples/libero/main_incontext.py`。
  - PYTHONPATH 照 LIBERO_README 第 4 节：`code_official/src`、`code_official/third_party/libero`、`code_official/packages/openpi-client/src`。
  - `LEROBOT_HOME=$CO/.cache/lerobot`。客户端只用这个变量找 `tasks.jsonl`，不 import lerobot。
  - 官方 LIBERO 子模块第一次 import 时会要 `config.yaml`。用 `LIBERO_CONFIG_PATH` 指到 `$CO/.cache/libero_config_official/`，里面的路径都指向子模块，不能交互。
  - mujoco 是 3.8.1，不是官方的 3.2.3。所以每个 run 都开颜色修正跑；run1 另外不开修正再跑一遍。
  - 颜色修正的做法：在同一个进程里先调用 `eicl.cf_colorspace_eval.patch_texture_colorspace()`，再用 `runpy` 运行 `main_incontext.py`，不改官方文件。报告里写明 M2a 只是近似官方流程。
- **我们的客户端**（M2b）：`$CO/env_client.sh`，照 `$ZW/layout_test/env_cf.sh` 抄。
  - PYTHONPATH 依次是 `$CO/code_cf`、我们的 openpi（同 env_cf.sh）、`$CO/layout_lib/lib`、`$CO/lib`、`$ZW/embodied_icl`。
  - `HF_HUB_OFFLINE=1`。

### 3.4 要克隆的代码（只读的克隆，detached HEAD）

```bash
git clone /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code /high_perf_store3/users/fuhu/zero-wam/cf_official/code_cf
git -C /high_perf_store3/users/fuhu/zero-wam/cf_official/code_cf checkout --detach demo_swap_m1
git clone /high_perf_store3/users/fuhu/zero-wam/layout_test /high_perf_store3/users/fuhu/zero-wam/cf_official/layout_lib
git -C /high_perf_store3/users/fuhu/zero-wam/cf_official/layout_lib checkout --detach layout_m1
```
- `code_cf` 提供 `libero_icl.eval_libero`（评测循环和结果格式）和 `libero_icl.common`。
- `layout_lib/lib` 提供 `layout_eval`（扰动、逐次记录）。评测一律用 tag `layout_m1` 的版本。
- 报告可以复用 layout_test 仓库 HEAD（e60d758）的 `layout_report`：复制到 `$CO/lib/` 再按需要改，在 PROGRESS.md 里写明来源版本。

### 3.5 目录、GPU 和渲染

- **机器**：t-20261126001512-qkjhj，8×H20。
  - M0 记下 `hostname`，确认 8 张卡空闲：每张显存占用低于 4 GB，没有别的计算进程。
  - 这台机器上 libero_latent 的格子 12-02 11:15 已经全部跑完，那个会话在等回复。本任务跑完之前，不会让它再用这台机器的 GPU。M0 仍要实际检查。
- **目录**：
  - `$CO/GOAL.md`（本文件）、`$CO/PROGRESS.md`；
  - `$CO/code_official/`、`$CO/code_cf/`、`$CO/layout_lib/`；
  - `$CO/lib/`、`$CO/scripts/`、`$CO/tests/`；
  - `$CO/checkpoints/`、`$CO/logs/`、`$CO/outputs/{eval,report}/`。
- **git**：`$CO` 本身用 `git init` 建成仓库，跟踪 `lib/`、`scripts/`、`tests/` 和环境脚本。`scripts/prep/` 是我的，可以照原样提交，不要改。`.gitignore` 排除 `code_*/`、`layout_lib/`、`checkpoints/`、`tools/`、`envs/`、`outputs/`、`logs/`、`.cache/`、`.secrets/`、`ext/`、`GOAL*.md`、`PROGRESS*.md`、`READY_M1.json`。
- **GPU 和渲染**：
  - 评测时 `MUJOCO_EGL_DEVICE_ID` 设成和 `CUDA_VISIBLE_DEVICES` 相同的卡号。
  - M0 时每张卡同时起 4 个渲染进程检查画面，可以只读地照 `$ZW/demo_swap/scripts/m0_egl.sh` 的做法。
  - 每个评测客户端配一个自己的服务端进程，各用一个端口，这样服务端的示范缓存不会被别的任务打乱。每张卡最多 3 对，服务端设 `XLA_PYTHON_CLIENT_MEM_FRACTION`，具体值由 M1 实测显存决定。

## 4. 评测条件

### 4.1 M2a：官方流程

- 官方服务端（只加第 3.2 节的离线设置）加官方客户端，测 libero_spatial 和 libero_object 的留出任务 S1、S2、O1、O2，每个任务 50 次。
- 跑这些：run1、run2、run3 各一遍，都开颜色修正；run1 再不开修正跑一遍。合计 4 × 200 次。
- 记下：每个任务的成功次数、服务端日志里的示范 episode 编号、客户端结果 JSON。录像每个任务留前 5 次。
- **确定性**：run1 的 O2（开修正）再完整跑一次。两次的结果逐个初始状态一致吗？

### 4.2 M2b：我们的协议（run1）

客户端用我们的评测循环 `libero_icl.eval_libero.run_task`，结果文件格式和 `layout_test` 相同（`task_XX.json` 加 `task_XX.layout.json`），这样能逐个初始状态和 CF\* 配对。参数和 layout_test 相同：`--num_trials 50 --init_offset 0 --seed 7 --replan_steps 5`，给真实指令。

| 组 | 条件 | 任务 | 格子数 |
| --- | --- | --- | --- |
| 扰动 | `none`、`shift5`、`shift10` 用 6 个任务；`swap` 只用 O1、O2、TO1、TO2 | S1 S2 O1 O2 TO1 TO2 | 22 |
| 渲染对照 | `none`，不加颜色修正 | S1 S2 O1 O2 | 4 |
| 示范替换 | 只换图像、只换状态、只换动作、状态和动作都换、全换（= 用配对任务的整条示范） | S1 S2 O1 O2 | 20 |

- 扰动的定义、方向、间距条件、落稳检查和每次试验的记录，全部用 `layout_eval`（tag `layout_m1`），和 layout_test 逐次相同。同一（任务，扰动，初始状态）的位移必须和 layout_test 的 `layout.json` 一样，M2 要核对。
- 除"渲染对照"以外，所有格子都用颜色修正。
- **示范替换**：配对关系和 demo_swap 一样，S1↔S2（1278↔1280），O1↔O2（814↔821）。
  - 被换的部分取配对任务示范的同一部分，取帧和取步的方法不变。
  - 要记录是否完成了配对任务，`eval_libero` 的 `OTHER_TASK` 已经有这些谓词。
- 合计 46 个格子，每格 50 次。

### 4.3 T2：另外两个 run

扩展任务做完以后，run2、run3 各跑一遍第 4.2 节"扰动"那一组的 22 个格子，用来看 run1 的结论是否稳定。

## 5. 代码（M1）

- **`$CO/lib/serve_official.py`**（服务端外挂）：
  - 在服务端环境里导入官方的 `openpi`，按 `scripts/serve_policy.py policy:checkpoint` 的方式建策略：同样的配置名、checkpoint、`inference_dtype=float32`、`JAX_DEFAULT_MATMUL_PRECISION=float32`，再加上第 3.2 节的 `policy_local_files_only=True`。`--run` 选 run1、run2 或 run3。
  - 请求里有可选字段 `demo_parts` 时（例如 `{"images": 1280, "states": 1278, "actions": 1278}`，值是 LeRobot episode 编号），三个部分分别从指定的 episode 取。
    - 做法：读懂 `src/openpi/training/custom_dataset.py` 里的 `load_incontext_demonstration`。临时替换 `select_incontext_episode` 的返回值，分别取出三个部分再拼起来，这样取帧方法和官方完全一样。
    - 示范缓存的键改成（`task_index`，`demo_parts`）。
  - 返回结果里加一个字段，写明这次实际用的三个部分各来自哪个 episode。
  - 启动时把官方代码的提交号、checkpoint 的 MANIFEST 哈希、所有相关环境变量写进日志。
  - **留出扩展点**：把"按请求构造示范"写成一个可以替换的函数，例如 `build_demo(task_index, request)`，返回官方变换需要的示范字段。默认实现只处理 `demo_parts`。扩展任务会在它外面包一层，增加别的请求字段，不改 `$CO/lib`。
- **`$CO/lib/official_client.py`**（客户端外挂）：
  - `OfficialPolicy` 类，接口和 `libero_icl.eval_libero` 里的策略一样：`set_task(suite, task_id)`；`infer(image, wrist, state, language)` 返回 `(actions, info)`；另有 `demo_info` 属性写进结果。
  - 请求字段和 `main_incontext.py` 完全一样：`observation/image`、`observation/wrist_image`、`observation/state`（末端位置、轴角、两个手指位置，共 8 维）、`prompt`、`task_index`、`"split": "test"`。需要替换示范时再加 `demo_parts`。
  - websocket 客户端用 `code_official/packages/openpi-client`。
  - 请求的构造也写成一个可以替换的函数，扩展任务要在里面加字段，比如不给指令、平移后的示范。
- **`$CO/lib/official_eval.py`**（入口）：
  - 用法：`python -m official_eval --perturb <none|shift5|shift10|swap> --demo_parts <task|images|states|actions|states_actions|all> --render <colorspace_linear|default> --port <端口> <和 eval_libero 相同的评测参数>`。
  - 先按 `--render` 决定是否打颜色修正补丁，再用 `layout_eval.install` 打扰动补丁，然后用 `OfficialPolicy` 调用 `libero_icl.eval_libero.run_task`。
  - 结果文件里写明：扰动名、示范替换、渲染方式、端口、run、官方代码提交号、checkpoint 哈希、`$CO` 仓库和 `layout_lib` 的 git 版本。
- **单元测试**（`$CO/tests/`，能用 CPU 的就用 CPU）：
  - **服务端**：
    - `demo_parts` 全部指向本任务自己的示范时，拼出的示范数组和不带这个字段时逐位相同，同一随机数下输出的动作也逐位相同；
    - 指向配对任务时，被换的部分等于配对 episode 的那一部分，没换的部分不变；
    - 取帧和取步的下标和官方函数一致。
  - **客户端**：拿一个真实的仿真观测，`OfficialPolicy` 发出的请求和 `main_incontext.py` 对同一观测会发出的请求相同：图像逐位相同，状态数值相同，`task_index` 相同。
  - **扰动**：`--perturb none` 时，`set_init_state` 之后的仿真状态和不包装时逐位相同，可以复用 layout_lib 里的测试。
- **GPU 冒烟测试**：
  - 官方服务端加官方客户端，O2 跑 2 次；
  - 我们的客户端在 O2、S1 上 `none` 各 2 次，O2 的 `shift10`、`swap`、只换动作各 1 次。
  - 确认结果文件都写出来了，服务端日志里的示范 episode 对，录像里物体确实被挪开了。
  - 实测每对服务端加客户端的显存和每次试验的耗时，定下每张卡放几对。
- 通过后在 `$CO` 仓库提交，打 tag `official_m1`，然后写 `$CO/READY_M1.json`（第 8 节），扩展任务要用。

## 6. 评测（M2）

- 先跑 M2a，再跑 M2b 的 46 个格子。
- 驱动脚本 `$CO/scripts/run_cells.sh`：一个队列，按卡分配服务端和客户端，已有结果的格子跳过，失败的格子最多重跑 2 次。写法参照 `$ZW/layout_test/scripts/run_cells.sh`。
- 结果放在：
  - M2a：`$CO/outputs/eval/m2a/<run>_<render>/<suite>.json`、服务端日志、录像；
  - M2b：`$CO/outputs/eval/official/<条件>/<suite>/task_XX.json`，扰动格子另有 `task_XX.layout.json`；T2 放 `$CO/outputs/eval/official_<run>/`；
  - 日志：`$CO/logs/`。
- **核对**：
  - 每个结果文件都是 50 次、初始状态 0–49、seed 7、replan 5；
  - 扰动名、示范替换、渲染方式、run、端口和版本都对；
  - 服务端实际用的示范 episode 符合预期：本任务示范，或者替换条件下指定的部分；
  - 扰动格子的位移和 layout_test 的同一格逐次相同。
- **确定性检查**：M2b 的 O2 `none` 再完整跑一次，逐个初始状态比较成功与否和步数。

## 7. 报告（M3）

写 `$CO/outputs/report/REPORT.md`：
- **设置**：
  - 版本、checkpoint 哈希、各环境的关键包版本和来源（第 3 节），以及和 `uv.lock` 的差别；
  - 离线设置（`policy_local_files_only=True`）、示范 episode；
  - 和 CF\* 的已知差别：π0 对 π0.5，32 对 36 个训练任务，取帧向下取整对四舍五入。
- **M2a 对论文**：三个 run 每个任务的成功次数，加 Wilson 95% 区间，和论文的 43 / 21 / 38 / 45 并排；三个 run 的平均和极差；run1 开修正和不开修正的对比。
- **协议对照**：M2a、M2b 开修正、M2b 不开修正三者的 `none`，逐个任务比较。
- **改动位置**：照 layout_test 报告第 1–5 节的格式，包括：
  - 成功率表；
  - 每个扰动对 `none` 的配对 McNemar；
  - 去了哪里：第一次合上时离老位置更近、离新位置更近，还是没合上；抬起的物体；交换时换过去的物体有没有被放进篮子；
  - "不动时成功的试验扰动后怎样了"那张表。
- **和其他方法比**：同一协议下，官方模型对 CF\*、CF\*+DS、B1、V-R、B0（layout_test），以及 `replay_open`、`replay_state`（relayout），每个格子按（任务，初始状态）做配对 McNemar。重点是：
  - 官方对 CF\*；
  - 不动时官方对 `replay_open`；
  - 挪 10 cm 时"不动时成功、变成去老位置而失败"的比例。
- **示范替换**：成功和完成配对任务的次数，和 demo_swap 的 CF\* 并排。O1、O2 做配对检验；S1、S2 因为 demo_swap 用的是原始渲染，只并排列出。
- **结论**：逐条回答第 0 节的 6 个问题，每个数字都能在上面的表里找到。
- T2 做完后补一节：run2、run3 的扰动结果，和 run1 并排。

## 8. 里程碑和验收

- **M0 核对**（约 1 小时）：
  - 记下 `hostname`；8 张卡空闲，每张显存占用低于 4 GB，没有别的计算进程；
  - 每张卡同时起 4 个渲染进程，画面都和以前的自检值一致（俯视标准差 50.26、腕部 63.29），只用画面正常的卡；
  - `code_official` 在提交 c6dee89，子模块在 f78abd6；
  - 三个 run 的每个文件，大小和 sha256 都和 MANIFEST 一致；
  - 服务端环境能 import 官方代码，`lerobot` 来自 `fallback_env`（@6674e368）；
  - 在 GPU 上，三个 run 都能加载，用一个真实的 S1 请求推理出 50×7 的有限动作，服务端日志里的示范是 1278；
  - `code_cf` 在 `demo_swap_m1`，`layout_lib` 在 `layout_m1`；
  - 渲染一致性：在 O2 第 0 个初始状态上，分别用官方 LIBERO 子模块不修正、我们的环境不修正、我们的环境修正，渲染第一帧俯视图，和 LeRobot 数据集 episode 821 的第 0 帧比平均像素差（/255）。
- **M1 代码**：第 5 节的单元测试和冒烟测试通过，打好 tag `official_m1`，写 `$CO/READY_M1.json`。文件里写：
  - tag `official_m1` 对应的提交号，`code_official`、`code_cf`、`layout_lib` 的版本；
  - 各环境的 Python 路径和环境脚本；
  - 服务端和客户端的启动命令模板，包括端口、`XLA_PYTHON_CLIENT_MEM_FRACTION`、float32 设置和离线设置；
  - checkpoint 路径和 MANIFEST 的 sha256；
  - 请求字段说明，以及两个扩展点（`build_demo` 和请求构造函数）的位置和签名；
  - 实测每对服务端加客户端的显存、每张卡放几对、每次试验的耗时。
- **M2 评测**：M2a 的 4 × 200 次和确定性检查；M2b 的 46 个格子齐全，全部通过核对；M2b 的确定性检查做完。
- **M3 报告**：REPORT.md 按第 7 节写完。
- **之后**：
  1. 按 `GOAL_EXT.md` 做扩展任务（X0–X3）。
  2. 再做第 4.3 节的 T2，补进 REPORT.md。

预计用时：M0 约 1 小时，M1 2–3 小时，M2 2–3 小时，M3 约 1 小时。之后扩展任务约 3 小时，T2 约 1 小时。

## 9. 什么时候停下来问我

- 第 3.1 节准备好的东西有问题：MANIFEST 对不上、服务端环境 import 失败，或者 GPU 上加载不了 checkpoint，而且查不出原因。
- 服务端取的示范不是第 1.2 节表里的 episode。
- M2a 的结果和论文差得多：三个 run 里，每个 run 都有 2 个以上任务的论文值落在我们的 95% 区间之外，而且查不出原因。
- 外挂服务端在不带 `demo_parts` 时和官方服务端的输出不一致，而且修不好。
- 要完成任务就必须改官方代码，或者往第 2 节列出的只读目录里写文件。
- GPU 被别的任务占着，或者所有卡的渲染都不正常。

其他决定自己做，写进 PROGRESS.md。

## 10. 不在本任务范围内

- 训练、微调或改写官方模型，包括移植到 π0.5。
- 官方另外 4 个留出任务（libero_goal 2 个、libero_10 2 个）。
- 平移后的示范、不给指令、去掉示范、换别的示范、离线探针：在 `GOAL_EXT.md` 里，主任务做完后做。
- DINOv2 跟踪、人手视频。
- 修改任何论文稿。

## 附：goal 文本

在 qkjhj 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cf_official/GOAL.md 在本机测官方 ContextFlow 权重，做完以后接着按同目录的 GOAL_EXT.md 做扩展评测。主任务：M0 核对（8 张卡空闲、渲染正常；官方代码、三个 run 的权重和 MANIFEST、服务端环境 tools/fallback_env 都已经准备好，只核对，GPU 上三个 run 都能加载并推理；只读克隆我们的代码和 layout_test）；M1 写外挂模块 cf_official/lib/（服务端离线读数据 policy_local_files_only=True、按 demo_parts 取示范，客户端对接我们的评测循环和 layout_eval，不改官方代码，留出 build_demo 和请求构造两个扩展点）和单元测试，冒烟测试通过后打 tag official_m1 并写 READY_M1.json；M2 跑官方流程（三个 run 开颜色修正、run1 另外不开修正，各 4 个留出任务 × 50）和我们协议下 run1 的 46 个格子（改动位置 22 个、渲染对照 4 个、示范替换 20 个）；M3 写 cf_official/outputs/report/REPORT.md，和 CF*、B1、开环重放等已有结果逐个初始状态配对比较。然后按 GOAL_EXT.md 做 X0–X3（扩展的代码可以在 M2 跑评测时先写），最后做 GOAL.md 第 4.3 节的 T2（run2、run3 的 22 个扰动格子）并补进报告。完成标准：两份任务书各自的里程碑全部通过验收，REPORT.md 和 REPORT_EXT.md 逐条回答各自第 0 节的问题，每个数字都能追溯到 cf_official/outputs/ 下的文件。执行记录分别写 cf_official/PROGRESS.md 和 PROGRESS_EXT.md。不训练模型，不改官方代码，不改我准备好的 code_official、checkpoints、tools、scripts/prep，不往 conda_envs 装包，不要往 contextflow_pi05、layout_test、demo_swap、relayout、video_icl、icl、embodied_icl、paper_icml2027、shared 和 LeRobot 缓存目录里写任何文件。凭据不写进文件和日志。遇到任务书里"停下来问我"的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
