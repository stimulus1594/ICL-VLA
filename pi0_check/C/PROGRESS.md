# pi0_check C：执行记录（r5hcz）

任务书 `$PC/GOAL_C.md`。时间都是 UTC，主机 `t-20261202200040-r5hcz-worker-0`（下称 r5hcz）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$PC=$ZW/pi0_check`，`$PA=$PC/A`，`$PB=$PC/B`，`$PCC=$PC/C`，`$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`。

## M0 环境检查（2026-12-07 06:45 – 08:33）

**机器**
- `hostname`：`t-20261202200040-r5hcz-worker-0`（和任务书相同）。8 张 NVIDIA H20（97,871 MiB），驱动 535.261.03。CPU 180 核，内存 1.8 TB。
- GPU 空闲：06:45:06 和 08:32:18（`logs/m0_gpus.log`）两次 `nvidia-smi`，每张卡 3 MiB、利用率 0%，`--query-compute-apps` 没有进程。
- 容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 735，`--auto-pause --process-scope nvml`）在跑：别的 GPU 进程出现时它停掉占卡。和 B 在 p5wsv 上记的一样（`$PB/PROGRESS.md` M0），不算"GPU 被别的任务占着"。
- 本机另有一个 kiro-cli 会话（tmux `icl`，pid 1935434，3 天前启动）；它没有 GPU 进程。

**渲染自检**
- 用克隆里的 `contextflow/render_check.py`（`$PCC/code`，tag `pc_b_m1`）：`python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $PCC/outputs/report/render_check.json`（日志 `logs/render_check.log`，08:32）。
- 8 张卡都是 `top_sum` 17989059、`wrist_sum` 18617173（top_std 50.26、wrist_std 63.29，均值 119.51 / 123.68），`all GPUs rendered identical frames: True`；和 r5hcz 以前的值（`$ZW/cappro/PROGRESS.md` 第 60 行，17989059 / 18617173）逐项相同。

**版本和文件**
- `$PB/code` 的 tag `pc_b_m1` 是 c000691（`git --no-optional-locks rev-parse pc_b_m1^{commit}` = c000691d02ef6924f2125df334a1bff38c0127e8）。
- `shared/models/pi05_base/params` 存在：20 个文件，共 12,441,742,411 字节（`find -type f | wc -l`，`du -sb`；12 GB）。
- `$CF/data/libero4` 存在（40 个 `task_1xx` 目录加 `suite_map.json`）；`$CF/data/norm_stats.json` 存在（1632 字节，sha256 f5ef7c63eadb3271e152789aa51bf8aad4700049380658086cd60530e39fd735）。
- B0 检查点 `$CF/outputs/checkpoints/b0/run/{10000,20000,29999}` 存在。
- `du -sh $PC`（06:45）：**418G**（和任务书写的 2026-12-07 的 418 GB 相同）。
- Python 环境（`$ZW/conda_envs/openpi`，只用不改）：Python 3.11.16，jax / jaxlib 0.5.3，flax 0.10.2，numpy 1.26.4，mujoco 3.8.1，optax 0.2.8，orbax 0.11.13。openpi 来自 `$ZW/icl/openpi/src`（215abfb，工作区干净），`contextflow` 来自 `$PCC/code`，`layout_eval` 来自 `$PCC/layout_lib/lib`。
- conda env 里的 `numpydantic/ndarray.pyi`：mtime 2026-12-06 01:09:44，612 字节（本会话开始前别的会话改的；本会话的进程都带 `lib/pb_site` 替身，之后再查）。

**M0 验收**：主机对、8 卡空闲、8 张卡渲染和预期值相同、`pc_b_m1` = c000691、pi05_base / 数据 / 统计量都在、`$PC` 418 GB。

## M1 代码和复核（2026-12-07 06:45 – 09:16）

### 3.1 目录和代码

```bash
git init $PCC                    # .gitignore: code/ layout_lib/ outputs/ logs/ .cache/ envs/ PROGRESS.md __pycache__/
git clone --no-hardlinks $PB/code $PCC/code
git -C $PCC/code remote set-url --push origin DISABLED_no_push
git -C $PCC/code checkout -b pi0_check_c pc_b_m1
git clone --no-hardlinks $LT $PCC/layout_lib
git -C $PCC/layout_lib checkout --detach layout_m1
```
- `$PCC/code`：分支 `pi0_check_c`，起点 c000691（tag `pc_b_m1`）；`git remote -v` 的 push 地址是 `DISABLED_no_push`。克隆里有 `ce84a63`（`test_b0_unchanged` 要用）和 tag `pc_b_m1`。
- `$PCC/layout_lib`：detached HEAD 5d22a59（tag `layout_m1`），只读使用。
- `$PCC/env.sh`：照 `$PB/env.sh` 抄，改动：`PB_ROOT=$PCC`（contextflow 的默认输出根，也是 `pc_b0_32` 读 `data/splits.json` 的地方）、`ICL_ROOT=$PCC`；`PYTHONPATH` = `$PCC/code`、`$PCC/lib/pb_site`、`$ZW/icl/openpi/src`、`$ZW/icl/openpi/packages/openpi-client/src`、shared 的 LIBERO、`$PCC/layout_lib/lib`、`$ZW/embodied_icl`；缓存（`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、`JAX_COMPILATION_CACHE_DIR=$PCC/.cache/jax/<hostname>`）在 `$PCC/.cache/` 下；`CF_ROOT` 仍是 `$CF`，只读数据、统计量和 B0 检查点。
- `lib/pb_site/sitecustomize.py` 从 `$PB/lib/pb_site` 复制（`cmp` 相同）：numpydantic 的替身，防止 import 时改写 conda env 里的 `ndarray.pyi`。
- `$PCC/data/splits.json` 复制 `$PB/data/splits.json`，`cmp` 逐字节相同，sha256 **365d943058c58bffb689391394ef950b47b1f06de578716f312229486c7a3033**（两边相同）。`official32_train_task_indices` 32 项；和 text 划分比少 1、5、10、17。
- 脚本：复制时 `$PB` 仓库的提交是 **f091566**（工作区干净）。复制了 `eval_cell.sh`、`run_cells.sh`、`cells.py`、`check_cells.py`、`recheck.py`、`train.sh`、`train_monitor.py`、`progress_loss.py`、`pcstats.py`，另把 `$PB/tests/official_pi0_sample.py` 复制到 `$PCC/tests/`（`test_pi0_check.py` 的官方 fork 测试按 `PB_ROOT` 找它）。先原样提交（`$PCC` 仓库 63d91a5），再改路径，改动见 git diff：
  - `eval_cell.sh`：模型 `b0_32` → `--config pc_b0_32 --checkpoint $PCC/outputs/checkpoints/pc_b0_32/run/<步数>`；`b0h_recheck` → `--config b0 --checkpoint $CF/outputs/checkpoints/b0/run/<步数>`；`b0_32_speed`（只用于测速后的冒烟）。结果写 `$PCC/outputs/eval/<模型>/<步数>/<指令>/<suite>/`，日志 `$PCC/logs/eval/`。其余参数和 B 的相同（b0h 那一行）。
  - `cells.py`：`recheck`（b0h_recheck 的 S2、O2）和 `b0_32` / `m3`（第 3.5 节 B0-32 的 20 格）。
  - `check_cells.py`：模型和检查点换成 C 的；代码版本要求干净、在 `pi0_check_c` 分支上、包含 `pc_b0_32` 配置的提交 8e0ce34（复核格子只要求包含 `--instruction` 的 6934a19）。
  - `train.sh`：照 B0 的启动方式（`$CF/code/contextflow/pipeline.py` 第 392–394 行）：`--fsdp_devices <卡数> --resume`，`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`（B 的是 0.9）。
  - `train_monitor.py`、`progress_loss.py`（加了 B0 一列，从 `$CF/logs/train_b0.log` 按同样方法算）、`recheck.py`、`run_cells.sh`：只改路径。新写 `m2_m3.sh`（从 B 的改成一次 8 卡训练）。
- **写文件的默认路径**（`grep -rn "PB_ROOT\|CF_ROOT\|ICL_ROOT\|contextflow_pi05\|pi0_check/B\|expanduser"`，再 `source env.sh` 后在 Python 里求值）：
  - 检查点：19 个配置的 `checkpoint_base_dir` 都是 `$PCC/outputs/checkpoints`（来自 `PB_ROOT`）；`pipeline.py`、`report.py`、`summarize.py`、`ema_report.py` 的输出根（日志、评测、报告）是 `PB_ROOT` = `$PCC`；`openpi_icl` 的 `ICL_ROOT` = `$PCC`；JAX 编译缓存 `$JAX_COMPILATION_CACHE_DIR` = `$PCC/.cache/jax/<host>`。
  - 评测结果、录像、claim 文件写 `--out_dir`（必填），`render_check`、`latency`、`offline_eval` 写 `--out`，`prep_data` 写 `--data_dir`（必填，本任务不跑）。
  - 剩下的 `CF_ROOT` 都是读（`data/libero4`、`data/norm_stats.json`、`data/splits.json`、B0 检查点、旧报告读 `$CF/logs`）。
  - 代码里 `os.environ.get("PB_ROOT", ".../pi0_check/B")` 的字面默认值（`config.py`、`pipeline.py`、`report.py`、`summarize.py`）只在没 source env.sh 时生效。任务书第 3.2 节要求 `config.py` 只加一项，所以没改它；本任务的脚本都先 `source $PCC/env.sh`，`test_pi0_check_c.py` 里断言 `PB_ROOT == $PCC`。没有一处默认写进 `$CF` 或 `$PB`。

### 3.2 配置（`$PCC/code` 提交 8e0ce34）

`contextflow/config.py` 只加了 `pc_b0_32`（照任务书原文）：`TrainConfig("pc_b0_32", _B0_MODEL, PI05_BASE, num_train_steps=30_000, lr_schedule=_B0_SCHEDULE, split="official32", splits_path=f"{PB_ROOT}/data/splits.json")`。检查点目录 `$PCC/outputs/checkpoints/pc_b0_32/run`，`save_interval` 2000、`keep_period` 10000（和 b0 相同，保留第 10000、20000、29999 步）。

### 3.3 测试（CPU，`$PCC/code/contextflow/tests/test_pi0_check_c.py`，提交 f3a6e90）

运行：`source $PCC/env.sh; cd $PCC/code; JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s -v contextflow/tests/test_pi0_check_c.py`，然后 `... contextflow/tests/test_pi0_check.py -k b0_unchanged`（驱动 `logs/run_tests_c.sh`，日志 `outputs/report/tests_c.log`、`outputs/report/tests_b0_unchanged.log`）。

结果（09:02–09:06 那一轮）：**`test_pi0_check_c.py` 5 passed，`test_pi0_check.py -k b0_unchanged` 1 passed**。
- **配置只差训练任务**（`test_config_differs_only_in_training_tasks`）：`TrainConfig` 25 个字段逐个比，不同的只有 `name`（b0 → pc_b0_32）、`split`（text → official32）、`splits_path`（`$CF/data/splits.json` → `$PCC/data/splits.json`）；相同的 22 个：`model`、`init_params`、`data_dir`、`norm_stats_dir`、`asset_id`、`exp_name`、`checkpoint_base_dir`、`batch_size`、`num_train_steps`、`lr_schedule`、`optimizer`、`ema_decay`、`fsdp_devices`、`seed`、`num_workers`、`log_interval`、`save_interval`、`keep_period`、`overwrite`、`resume`、`task_limit`、`b1_task`。`ContextFlowConfig` 逐字段相同（就是同一个 `_B0_MODEL`）。另外逐项断言了 B0 的配方：pi05_base、30k 步、batch 32、seed 42、无 EMA、cosine（1000 / 2.5e-5 / 30k / 2.5e-6）、AdamW 默认、`$CF/data/libero4`、`$CF/data` 的统计量；模型 π0.5、无示范、状态离散进提示词（`discrete_state_input=True`，最长 128）、`loss_dims=7`、H = 50、gemma_300m、SigLIP 也训练。
- **数据正好是 32 个任务**（`test_training_data_is_official32`）：用训练的代码路径 `train.CFDataLoader`（只把 torch 的 loader 换成替身，截下它拿到的数据集）。`pc_b0_32`：32 个任务、**1350 条示范、223,060 帧**；`pc_b32` 相同；`b0` 36 个任务、1516 条、251,068 帧。任务集合 = `official32_train_task_indices`；每个任务的指令和 `pc_b32` 训练数据集的逐字相同，也等于 LeRobot 40 个任务去掉官方 `LIBERO_UNSEEN_TASKS`（用 ast 读 `cf_official/code_official/.../config_libero.py`，不 import）的 8 条；去掉的 4 个是 task_index 1、5、10、17（两个 LIBERO-10、两个 LIBERO-Goal，指令和任务书第 1.2 节相同）。这 32 个任务的示范和帧（索引）就是 b0 数据集里这 32 个任务的那些，抽 5 个样本逐位相同。归一化统计量：`norm_stats_dir` 和 b0 相同（`$CF/data/norm_stats.json`，sha256 f5ef7c63…），数组逐位相同，存进检查点 `assets` 的那份也相同。
- **B0 不变**：`pytest contextflow/tests/test_pi0_check.py -k b0_unchanged` 在克隆里通过（b0 的配置、数据集样本、真实尺寸模型带增强的 loss 和 `sample_actions` 和 ce84a63 逐位相同；loss 2.155407）。
- **同一批数据第 0 步一样**（`test_step0_same_loss`）：b0 和 pc_b0_32 各换成 dummy 尺寸（真实 SigLIP），`init_params=None`，用训练的 `train.init_train_state`（seed 42 的 init_rng）得到同一份随机参数（51 个数组逐位相同）；同一批 4 个训练帧（两个配置各自的数据集和变换造出来的，逐位相同）；各跑一次 jit 的 `train.train_step`（同一个 rng，所以噪声、时间、图像增强都相同）：loss 2.137645、梯度范数、更新后的参数和优化器状态全部逐位相同。
- **推理**（`test_policy_inputs_equal_training_inputs_pc_b0_32` 和 `test_checkpoint_loads_with_pc_b0_32`）：
  - 替身模型截下 `ContextFlowPolicy("pc_b0_32", …)` 发给模型的观测：4 个训练帧（任务 100、112、127、131，其中 127 是 libero_object 6，即 `butter` 的那个任务，它的训练指令就是 `BUTTER_INSTRUCTION`），图像、带离散状态的 token、mask 和训练数据集同一帧的样本逐位相同，没有连续状态；也和 `--config b0` 的策略输入逐位相同。
  - 真实检查点：`ContextFlowPolicy("pc_b0_32", $CF/outputs/checkpoints/b0/run/29999)` 在 CPU 上加载（同一个架构；B0 的检查点只读），检查点 51 个数组的名字和形状和模型完全相同；对任务 127 的一个训练帧给出 (50, 7) 的有限动作，和 `--config b0` 加载同一检查点的输出逐位相同。用 `pc_b0_32` 自己的检查点加载见下面的测速冒烟。
- 过程中的一个发现（记下，测试代码已处理）：第一轮（08:42）`test_step0_same_loss` 在整个文件一起跑时失败（两次 loss 2.1376 对 2.1900），单独跑却通过。查到原因是 JAX 的持久编译缓存（env.sh 设了 `JAX_COMPILATION_CACHE_DIR`）：两个配置的训练步是同一个程序，第二个从缓存加载；jax 0.5.3 在 **CPU** 上从缓存加载的可执行文件算 `jax.random.beta`（flow matching 的时间）和新编译的不一样。`tests/jax_cache_probe.py`（结果 `outputs/report/jax_cache_probe.log`）：CPU 上 `jax.random.beta` 新编译对缓存加载差 0.2455，`normal`、`uniform`、`split`、`fold_in` 都相同；**GPU 上五个函数新编译和缓存加载全部逐位相同**。关掉缓存（`JAX_ENABLE_COMPILATION_CACHE=false`）两次都新编译时逐位相同。所以 `test_pi0_check_c.py` 开头 `jax.config.update("jax_enable_compilation_cache", False)`，第三轮全部通过。这只影响 CPU 上的逐位比较；训练和评测在 GPU 上，探针显示 GPU 上缓存加载和新编译一致。第一、二轮的日志留在 `outputs/report/tests_c_first_run.log`、`tests_c_second_run.log`（第二轮多加的 HLO 比较触发了 openpi 的类型检查，去掉了）。

### 协议复核（第 3.5 节，08:38–08:50）

- `scripts/run_cells.sh`（`logs/run_recheck.log`）：`b0h_recheck` = `--config b0 --checkpoint $CF/outputs/checkpoints/b0/run/29999`，S2（libero_spatial 8）在 GPU 0，O2（libero_object 5）在 GPU 1，每卡一个进程；代码 `pc_b_m1-1-g8e0ce34`（干净，只比 `pc_b_m1` 多 `pc_b0_32` 配置那一个提交，b0 路径不变）。
- `python3 scripts/recheck.py`（`outputs/report/protocol_recheck.json`）逐次对照 `$RL/outputs/eval/b0h/none/` 的同一格：
  - **S2：14/50 对 14/50；O2：4/50 对 4/50。差 0 次。**
  - 两格各 50 次试验全部逐次相同：成败 50/50、步数 50/50、第一次合夹爪的步数 50/50、合夹爪时最近的物体 50/50、末端 xyz 相同。
  - b0h 是 t-20261129224425-xl5lq 上用 relayout 代码 f6ca429 跑的；这次是 r5hcz，`$PCC/code` 8e0ce34，`--instruction true`。
- `python3 scripts/check_cells.py recheck`（`outputs/report/cells_check_recheck.json`）：2/2 通过。

### 测速（09:06–09:16）

- `scripts/train.sh pc_b0_32 0,1,2,3,4,5,6,7 speed --num_train_steps 200`（日志 `logs/speed_pc_b0_32.log`，显存采样 `logs/speed_gpu.csv`，15 s 一次）。8 张卡，FSDP 8，`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`；代码 `pc_b_m1-2-gf3a6e90`（= 后来的 `pc_c_m1`）。
  - 数据集：1350 条、223,060 帧、32 个任务（训练日志第 20 行）。
  - 启动：09:06:50 开始，09:08:33 第一批数据就绪（约 1.6 分钟），09:08:58 训练状态初始化完（pi05_base 装好），09:09:50 第 11 步（编译约 50 s）。从启动到开始稳定训练约 3 分钟。
  - 速度：tqdm 中位 **1.0 s/步**（21 个采样，稳定后都是 1.0–1.1 s/步；最后一个 4.6 s/步含存检查点）。第 100 步 09:11:25 到第 191 步 09:12:59，91 步 94 s，1.03 s/步。和 B0 的中位 1.00 s/步相同。
  - 第 0 步 loss **0.3574**（梯度范数 2.030）；B0 的第 0 步是 0.3163（第一批数据不同：数据集不同，shuffle 出来的第一批也不同）。每 50 步的平均：0.357 → 0.286 → 0.204 → 0.165（第 0、50、100、150 步）。
  - 显存：每张卡峰值 36,685 MiB。
  - 第 199 步的检查点 31 GB（`params`、`train_state`、`assets`）。
- 预计：30k 步 × 1.0 s ≈ 8.3 小时，加 15 次存检查点，约 8.5–9 小时。不到 16 小时，不用停。
- 环境里有两个从 `/root/.bashrc` 继承的变量：`XLA_PYTHON_CLIENT_PREALLOCATE=false`（train.sh 也显式设了）、`XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`。B 在 p5wsv 上也是这样，B0 的 `$CF/PROGRESS.md` 记过 autotune 开关速度相同。照旧，不改（train.sh 把 `XLA_FLAGS` 写进训练日志第 1 行）。
- 冒烟（09:14–09:15，`logs/smoke/`，结果 `outputs/eval_smoke/b0_32_speed/199/`）：第 199 步检查点，各 2 次：O2 `true`（GPU 0）、O1 `butter`（GPU 1）、S1 `empty`（GPU 2）。`--policy contextflow --config pc_b0_32` 能加载 `pc_b0_32` 自己的检查点；结果文件、`.layout.json`、录像都写出来了；`instruction.model_prompts` 分别是任务指令、`pick up the butter and place it in the basket`、空串；代码版本 `pc_b_m1-2-gf3a6e90`；纹理颜色空间 `{auto: 2, linear: 12}`（object）/ `{auto: 2, linear: 14}`（spatial），和 b0h 的相同。
- 测速的检查点用完删掉了（`outputs/checkpoints/pc_b0_32/speed`，31 GB）。GPU 采样进程按 PID 停掉。

### tag

- 09:16 在 f3a6e90 上打 tag **`pc_c_m1`**（`git -C $PCC/code tag -a pc_c_m1`）。它只比 `pc_b_m1` 多两个提交：`pc_b0_32` 配置（8e0ce34）和测试文件（f3a6e90）。协议复核用的 8e0ce34 是它的父提交（只差测试文件），测速用的就是 f3a6e90。训练和 M3 的评测都用这个 tag。
- `$PCC` 仓库：63d91a5（原样复制的脚本）、d0f4f7a（改成 C 的脚本，加 `m2_m3.sh`、`tests/jax_cache_probe.py`）。

### M1 验收

- 第 3.1–3.3 节做完：克隆、分支、env.sh、划分（sha256 相同）、脚本；配置只差 `name`、`split`、`splits_path`；数据正好 32 个任务、1350 条、223,060 帧，统计量是 b0 的那份；`test_b0_unchanged` 通过；第 0 步逐位相同；推理输入和训练相同，检查点能用 `--config pc_b0_32` 加载。`test_pi0_check_c.py` 5 passed。
- 协议复核：S2 14/14、O2 4/4，100 次逐次相同（差 0 次）。
- 测速：1.0 s/步，预计约 9 小时。
- tag `pc_c_m1`（f3a6e90）。

## M2 训练（2026-12-07 09:16 – 18:03）

- 09:16:37 启动 `scripts/m2_m3.sh`（日志 `logs/m2_m3.log`）：`pc_b0_32`，`exp_name=run`，GPU 0–7，FSDP 8，`--resume`；没到第 29999 步就退出的最多再起两次，有 NaN / 发散告警（`logs/ALERT_pc_b0_32_*`）就不再起；训练完、三个检查点都在以后自动开始 M3 的 20 格（8 张卡、每卡 3 个进程）并跑 `check_cells.py m3`。训练日志 `logs/train_pc_b0_32.log`，代码 `pc_c_m1`。
- 同时启动 `scripts/train_monitor.py --loop 300 --stop_on_nan`（pid 3213320，日志 `logs/train_monitor.log`）：每 5 分钟解析训练日志写 `logs/train_monitor.json`；loss 或梯度范数出现 NaN/inf 就 SIGTERM 训练并写 `logs/ALERT_pc_b0_32_nan`；第 2000 步以后某 1000 步的平均 loss 高于第一个 1000 步就写 `logs/ALERT_pc_b0_32_diverged`。
- 09:37 启动 `scripts/after_m2.sh 3213324`（日志 `logs/after_m2.log`；3213324 是 `m2_m3.sh` 的 bash 进程，`setsid` 另起了一个进程，所以和启动时 `$!` 打印的 3213321 不同）：等 `m2_m3.sh` 退出以后更新本文件的 loss 表、跑 `check_cells.py m3` 和 `make_report_c.py`。`make_report_c.py` 只在 B0-32 过了训练门槛、M3 的核对全部通过时才写 `DONE_C.json`（第 4、7 节：门槛以下要停下来问）。不占 GPU。
- 第一个检查点（第 2000 步，09:5x）：有 `params`、`train_state`、`assets/libero4/norm_stats.json`，31 GB；`norm_stats.json` 和 B0 检查点（`$CF/outputs/checkpoints/b0/run/29999/assets/libero4/`）里的那份逐字节相同（`cmp`）；训练日志里没有 Traceback、`FileExistsError` 或 orbax 的 "Removing existing directory"。10:02 到第 2490 步，1.0 s/步，预计还要 7.9 小时；`nvidia-smi` 每张卡 36.7 GB、利用率 99–100%。
- **M2 做完**：`train.sh` 18:03:15 退出（rc 0；09:16:37 起，**8.78 小时**），第一次启动就跑完，没有重启。`m2_m3.sh` 随即在 18:03:15 开始 M3。
  - 第 10000、20000、29999 步的检查点都在（每个有 `params`、`train_state`、`assets/libero4/norm_stats.json`，各 31 GB；三份 `norm_stats.json` 都和 B0 检查点里的逐字节相同），中间的 2000 步检查点按 `keep_period` 删掉了。
  - loss：第 0 步 0.3574，第 29950 步的记录 0.0228，最后 1000 步平均 0.0251（B0 同一段 0.0275，第 29950 步 0.0255）。整个过程中 loss 和梯度范数都是有限值，没有 NaN（`train_monitor.json` 的 `nan` False），没有发散标记，没有 `logs/ALERT_*`；日志里没有 Traceback、`FileExistsError` 或 orbax 的 "Removing existing directory"。中位 1.0 s/步，和 B0 相同。
  - 每 1000 步的平均 loss 和 B0 并排见本文件末尾的表（`scripts/progress_loss.py`）：前 9000 步两条曲线几乎重合（例如 8000–8999 步 0.0686 对 0.0691），之后 B0-32 略低（训练任务少了 4 个）。

### 报告脚本（M2 期间写好，09:20–09:33）

- `scripts/make_report_c.py`（`$PCC` 提交 45c1073）：从结果文件算出 `outputs/report/REPORT_C.md`、`REPORT_C_inline.md`（图内嵌 base64）、`numbers_c.json`、`figures/`（`c_checkpoints.png`、`c_nearest.png`、`c_train_loss.png`）、`train_logs_c.json`（训练、测速和 B0 的训练日志解析后的数）和 `outputs/DONE_C.json`。判定规则用 `pcstats.py`（从 B 复制，第 4 节的规则和 `$PC/GOAL.md` 第 6 节相同）。
- 已有模型的数和合并报告对照：脚本读 B0、B32、B36、A32 的格子以后，和 `$PC/report/numbers.json` 的 80 格（成功次数和文件路径）、B0 和 B32 的 12 张去向表、A 的 `DONE_A.json` 的 20 格逐项比较，不同就写进报告。
- 在 mock 数据上测过（`--mock`：B32 的格子代替 B0-32，输出写到 `.cache/tmp/report_mock/`，看完删掉）：7 节都写出来了，对照全部相同；修了两处文字（论文出处的写法、墙钟两位小数）。

### 只读目录核对（09:34）

`find -newermt "2026-12-07 06:44"`（本会话开始以前）：`$PA`、`$PC/report`、`$PC/GOAL.md`、`$PC/GOAL_C.md`、`$CF`、`$RL`、`$LT`、`cf_official/code_official`、`cf_official/tools`、`embodied_icl`、`icl/openpi`、`icl/.cache`、`icl/libero_config`、`reports`、`paper_icml2027`、`shared/models/pi05_base`、`shared/libero`、`shared/datasets/libero_lerobot`、`conda_envs/openpi` 都是 0 个；`~/.cache`（三层以内）0 个；conda env 里的 `numpydantic/ndarray.pyi` 仍是 12-06 01:09:44。
- `$PB` 下有 1 项：`$PB/layout_lib/.git` 目录本身的 mtime 是 06:45:45。那是 M0 查版本时我跑的 `git --no-optional-locks -C $PB/layout_lib describe --tags --always --dirty`：git 2.25 的 `describe --dirty` 不管 `--no-optional-locks`，会建 `index.lock` 去刷新索引，没有变化就删掉。`index` 文件本身没变（mtime 仍是 12-05 05:55:40），目录里也没有留下文件，只是目录的 mtime 变了。这算往只读目录里写过一个临时锁文件，记下；以后对只读仓库不再用 `--dirty`（本任务的脚本只对 `$PCC/code`、`$PCC/layout_lib` 用）。

## M3 评测（2026-12-07 18:03–18:22）

- `m2_m3.sh` 18:03:15 开始 M3（`logs/run_m3.log`）：`scripts/cells.py m3` 的 20 格，8 张卡、每卡最多 3 个进程（24 个位置，20 格同时开始），代码 `pc_c_m1`。18:21:58 全部做完，没有失败、没有重跑（只用了第 1 轮）。
- `python3 scripts/check_cells.py m3`（`outputs/report/cells_check_m3.json`）：**20/20 格通过**（50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置 `pc_b0_32` 和对应步数的检查点路径、指令条件和实际发给模型的指令、颜色修正、代码版本 `pc_c_m1`）。加上 M1 的协议复核 2 格（`cells_check_recheck.json` 2/2），第 3.5 节的格子齐了：B0-32 1000 次，协议复核 100 次，合计 1100 次。
- 结果直接从 20 个 `task_XX.json` 的逐次记录重数了一遍，和 `num_success`、报告里的数都相同。
- 留出任务，`true`（/50）：

  | B0-32 检查点 | S1 | S2 | O1 | O2 | Spatial | Object |
  |---|---|---|---|---|---|---|
  | 10000 | 3 | 16 | 37 | 0 | 19 | 37 |
  | 20000 | 4 | 26 | 6 | 4 | 30 | 10 |
  | 29999 | 2 | 14 | 3 | 0 | 16 | 3 |

- 训练门槛（第 29999 步）：TS1 50、TS2 50、TO1 50、TO2 48，**198/200**，过了 140。
- 换指令（第 29999 步，原任务成功 / 50）：O1 `butter` 0、`empty` 2；O2 `butter` 0、`empty` 46。

## M4 报告（2026-12-07 18:23）

- `after_m2.sh` 18:23:20 看到 `m2_m3.sh` 退出，更新了本文件的 loss 表，再跑 `check_cells.py m3`（20/20）和 `make_report_c.py`，18:23:29 写出：`outputs/report/REPORT_C.md`、`REPORT_C_inline.md`（3 张 PNG 内嵌 base64，没有剩下相对路径）、`numbers_c.json`（100 个格子，每格带文件路径）、`figures/`（`c_checkpoints.png`、`c_nearest.png`、`c_train_loss.png`）、`train_logs_c.json`，以及 `outputs/DONE_C.json`（22 格：20 格 B0-32 加 2 格复核，每格带路径、模型、配置、检查点路径和步数、代码版本、完成时间、核对结果；`checks_all_ok: true`）。
- 已有模型的数和合并报告逐项对照（80 格、12 张去向表、A 的 20 格）：全部相同。
- 第 4 节的判定（第 29999 步，Object 100 对）：
  - 问题 1 B0-32 对 B0：3 对 4，差 -1，不一致 7 对（3 / 4），p = 1：**没有明显差别**。
  - 问题 2 B0-32 对 B32：3 对 47，差 -44，不一致 46 对（1 / 45），p = 1.3e-12：**低于**。
  - 合起来：第 4 节的表第 4 行，“**换成官方划分对 π0.5 不起作用，和 π0 不同**”。
  - 问题 3：B0-32 的 Object 3/100，Wilson [1%, 8%]，论文 63/100：**低于论文**；O1 3/50 对 23/50、O2 0/50 对 40/50 都低于论文（补充：S1 2/50 低于论文，S2 14/50 高于论文）。
  - 问题 4：O1、O2 都是“其他”。`true` 时 O1 最常去奶油奶酪（39/50，离牛奶 6/50），O2 最常去牛奶（38/50，离番茄酱罐 2/50），和 B0 一样（B0：奶油奶酪 50/50、牛奶 46/50）；`butter` 时 B0-32 去黄油（O1 36/50、O2 44/50；B32 两格都是牛奶 50/50，B0 是 14/50、18/50 去黄油）；`empty` 时 O1 去奶油奶酪 48/50，O2 去番茄酱罐 48/50（原任务成功 46/50）。三种指令下最常去的物体都变了。
  - 问题 5（补充）：第 10000 步 Object 37/100（O1 37/50），第 20000 步 10/100，第 29999 步 3/100。
- McNemar 的两个 p 值另用公式重算过（1.0、1.34e-12），和报告相同。看到结果以后没有改任何代码、配置或规则。

## 收尾核对（2026-12-07 18:26–18:30）

- 进程：本任务的进程都已退出（`train_monitor.py` 在训练结束后自己退出）；8 张卡各 3 MiB、0%。
- 磁盘：`du -sh $PC` **508G**（< 900 GB），其中 `$PCC` 91 GB（主要是三个检查点，`du -sh` 各 31 GB；测速检查点已删）。
- 只读目录（`find -newermt "2026-12-07 06:44"`）：`$PA`、`$PC/report`、`$PC/GOAL.md`、`$PC/GOAL_C.md`、`$CF`、`$RL`、`$LT`、`cf_official`、`embodied_icl`、`icl`、`reports`、`paper_icml2027`、`conda_envs/openpi`、`shared/models/pi05_base`、`shared/datasets/libero_lerobot` 都是 0 个；`numpydantic/ndarray.pyi` 仍是 12-06 01:09:44。
  - `$PB`：只有 `$PB/layout_lib/.git` 目录的 mtime（06:45:45），是 M0 那次 `git describe --dirty`（见 M2 一节的说明）。
  - `shared/libero`：`LIBERO/libero/libero/benchmark/__pycache__/libero_suite_task_map.cpython-310.pyc` 在 09:59:32 写出（09:34 那次核对时还没有）。这是 **Python 3.10** 的字节码；本任务 import LIBERO 的进程都是 conda env 的 Python 3.11，而且都带 `PYTHONDONTWRITEBYTECODE=1`（env.sh）；09:59 本会话只有训练（3.11）、等待脚本和每 5 分钟一次、不 import LIBERO 的监控（09:56:38、10:01:38）在跑。`shared` 是多台机器共用的目录，不是本会话写的。
  - `~/.cache`：`pip/http/...` 和 `pip/selfcheck/...` 共 10 项，11:41:56 写出。本会话没有运行过 pip（那时只在等训练）；HOME 是多台机器、多个会话共用的，不是本会话写的。
- 第 7 节的情况一个都没有出现：GPU 空闲、渲染和预期值相同、不用往只读目录写文件、第 3.3 节的测试都过了、协议复核差 0 次、loss 没有 NaN 或发散、测速 1.0 s/步（约 9 小时 < 16 小时）、训练门槛 198/200、`$PC` 508 GB。

## 第 6 节的验收

- **M0**：主机 r5hcz；8 张卡空闲（3 MiB，没有计算进程）；8 张卡渲染都是 17989059 / 18617173；`pc_b_m1` = c000691；pi05_base 20 个文件、12,441,742,411 字节；`$CF/data/libero4`、`norm_stats.json` 在；`du -sh $PC` 418G。
- **M1**：第 3.1–3.3 节做完，`test_pi0_check_c.py` 5 passed、`test_b0_unchanged` passed；协议复核 S2 14/14、O2 4/4，100 次逐次相同；测速 1.0 s/步；tag `pc_c_m1`（f3a6e90）。
- **M2**：30k 步跑完（8.78 小时，一次跑完），第 10000、20000、29999 步都在，没有 NaN。
- **M3**：第 3.5 节的 20 格加复核 2 格全部齐全，`check_cells` 20/20、2/2。
- **M4**：`REPORT_C.md`、`REPORT_C_inline.md`、`numbers_c.json`、`DONE_C.json` 都写好了；数字都由脚本从 `$PCC/outputs/` 和第 1.5 节的已有结果文件算出（文件路径在 `numbers_c.json`）。

<!-- loss table start -->

（`logs/train_monitor.json`，2026-12-07 18:23:20 UTC；每格是该 1000 步里每 50 步一次的 loss 记录的平均，括号里是梯度范数；B0 一列由本脚本用同样的方法从 B0 的训练日志算出）

| 步 | pc_b0_32 | b0（B0，`$CF/logs/train_b0.log`） |
|---|---|---|
| 0-999 | 0.1452（0.638） | 0.1426（0.622） |
| 1000-1999 | 0.1031（0.266） | 0.1027（0.265） |
| 2000-2999 | 0.0941（0.231） | 0.0947（0.234） |
| 3000-3999 | 0.0891（0.224） | 0.0888（0.222） |
| 4000-4999 | 0.0841（0.222） | 0.0839（0.221） |
| 5000-5999 | 0.0798（0.224） | 0.0808（0.222） |
| 6000-6999 | 0.0756（0.227） | 0.0766（0.227） |
| 7000-7999 | 0.0715（0.229） | 0.0735（0.228） |
| 8000-8999 | 0.0686（0.230） | 0.0691（0.230） |
| 9000-9999 | 0.0648（0.224） | 0.0662（0.231） |
| 10000-10999 | 0.0616（0.228） | 0.0631（0.230） |
| 11000-11999 | 0.0591（0.225） | 0.0606（0.230） |
| 12000-12999 | 0.0565（0.228） | 0.0579（0.230） |
| 13000-13999 | 0.0543（0.226） | 0.0560（0.227） |
| 14000-14999 | 0.0502（0.220） | 0.0534（0.225） |
| 15000-15999 | 0.0485（0.217） | 0.0513（0.223） |
| 16000-16999 | 0.0457（0.213） | 0.0471（0.220） |
| 17000-17999 | 0.0430（0.214） | 0.0445（0.220） |
| 18000-18999 | 0.0415（0.214） | 0.0431（0.219） |
| 19000-19999 | 0.0401（0.215） | 0.0415（0.216） |
| 20000-20999 | 0.0381（0.215） | 0.0398（0.221） |
| 21000-21999 | 0.0343（0.211） | 0.0374（0.221） |
| 22000-22999 | 0.0333（0.213） | 0.0363（0.221） |
| 23000-23999 | 0.0318（0.214） | 0.0339（0.220） |
| 24000-24999 | 0.0305（0.216） | 0.0316（0.221） |
| 25000-25999 | 0.0292（0.214） | 0.0306（0.221） |
| 26000-26999 | 0.0285（0.220） | 0.0303（0.227） |
| 27000-27999 | 0.0273（0.218） | 0.0284（0.226） |
| 28000-28999 | 0.0258（0.221） | 0.0282（0.230） |
| 29000-29999 | 0.0251（0.223） | 0.0275（0.232） |

- pc_b0_32：最后记录第 29950 步，最近中位 1.0 s/步，预计还要 0.01 小时，检查点 [10000, 20000, 29999]，NaN False，发散标记 False

<!-- loss table end -->
