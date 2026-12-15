# ctx_index：执行记录（p5wsv）

任务书 `$CI/GOAL.md`。时间都是 UTC，主机 `t-20261203020019-p5wsv-worker-0`（下称 p5wsv）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$CI=$ZW/ctx_index`，`$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`，`$SH=/high_perf_store3/evad-autolabeling/fuhu/shared`。

## M0 环境检查（2026-12-08 08:43 – 09:15）

开始时间戳文件 `$CI/.stamps/m0_start`（08:43:27）。

**机器**（`logs/m0/gpus.txt`、`logs/m0/df.txt`）
- `hostname`：`t-20261203020019-p5wsv-worker-0`。8 张 NVIDIA H20（97,871 MiB），驱动 535.261.03，CPU 180 核，内存 1.8 TB。
- GPU 空闲：08:43 和 09:14 两次 `nvidia-smi`，每张卡 3 MiB、利用率 0%，`--query-compute-apps` 没有进程。容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 743，`--auto-pause --process-scope nvml`）在，不算占用。别的进程：`tmux`、kiro-cli、`codex-proxy.py`，都不用 GPU。
- 磁盘：`/high_perf_store3/users`（vePFS）9.7 PB，剩 2.3 PB；根目录 overlay 剩 845 GB。

**克隆**（08:45，`logs/m0/clones.txt`，`GIT_OPTIONAL_LOCKS=0`）
```bash
/usr/bin/git clone --no-hardlinks $RL/code $CI/code && git -C $CI/code checkout -b ctx_index 91e63f02c82c
/usr/bin/git clone --no-hardlinks $LT $CI/layout_lib && git -C $CI/layout_lib checkout --detach layout_m1
# 两个克隆的 push 地址都改成 DISABLED_no_push
```
- `code`：91e63f02c82c49e6262b5ee8c6ffdb7882d7e5b7（分支 relayout 的最新提交），新分支 `ctx_index`；`layout_lib`：5d22a59d36930b696377c75496705edb6e49cf4c（tag `layout_m1`，标签对象 3751a485a677）。两个工作区克隆后都干净。
- 克隆前后 `$RL/code/.git`、`$LT/.git` 和它们的 `index` 的 mtime 不变，`find .git -newer <克隆开始>` 都是 0 个。
- `contextflow/render_check.py` 从 `$LT/code_cf/contextflow/render_check.py`（code_cf 在 808064f）复制进来，sha256 `0a192244…` 和源文件相同，提交 4524c69。
- `eicl/cf_colorspace_eval.py`（`$ZW/embodied_icl`，只读，放在 PYTHONPATH 上导入）的 sha256：`dd6fe411f23235d125c10258f711144a0d0082f37ca5ba706c7f59aff7b4e19d`（`logs/m0/eicl_sha256.txt`）。

**环境脚本 `$CI/env.sh`**（照 `$RL/env.sh` 写）
- `SHARED_ROOT=$SH`；PYTHONPATH：`$CI/code`、`$CI/code/ci_site`、`$ZW/icl/openpi/src`、`$ZW/icl/openpi/packages/openpi-client/src`、`$SH/libero/LIBERO`、`$CI/layout_lib/lib`、`$ZW/embodied_icl`，按这个顺序。
- `LIBERO_CONFIG_PATH=$CI/libero_config`：`config.yaml` 自己写，5 个键（`benchmark_root`、`bddl_files`、`init_states`、`datasets`、`assets`）指向 `$SH/libero/LIBERO/libero/libero/` 下的 `benchmark`、`bddl_files`、`init_files`、`datasets`、`assets`（`datasets` 不存在，照写，LIBERO 只打一行警告）。
- `ICL_ROOT=$CI`；`CF_ROOT=$CF`、`RL_ROOT=$RL` 只用来读。
- `OPENPI_DATA_HOME=$CI/.cache/openpi`、`TORCH_HOME=$CI/.cache/torch`：从 `$ZW/icl/.cache` 复制（`tar`，不带 `__pycache__`），206 个文件的 sha256 逐个和源相同（`logs/m0/cache_src.sha256` = `cache_dst.sha256`）；tokenizer `8986bb4f…`，DINOv2 权重 `dinov2_vitb14_pretrain.pth` `0b8b82f8…`。
- 缓存都在 `$CI/.cache/`：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`HF_LEROBOT_HOME`（`$CI/.cache/huggingface/lerobot`，不存在，所以不会用到 `~/.cache/huggingface/lerobot` 的软链接）、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、`TRITON_CACHE_DIR`、`PIP_CACHE_DIR`、`JAX_COMPILATION_CACHE_DIR=$CI/.cache/jax/<hostname>`；`PYTHONDONTWRITEBYTECODE=1`。
- `ci_site/sitecustomize.py`（在 `$CI/code` 里，提交 d9a06a7、6ea16c1）：
  1. numpydantic 的替身 `numpydantic.meta`：`openpi.shared.normalize` 会 import numpydantic，而它每次 import 都改写 conda env 里的 `numpydantic/ndarray.pyi`（pi0_check B 的 PROGRESS 第 45 行记过）。照 `vlm_critic/A/code/va_site/sitecustomize.py` 抄（复制，不 import）。核对：import numpydantic 以后 `ndarray.pyi` 的 mtime 仍是 12-06 01:09:44。
  2. 打开文件审计（`CI_AUDIT_OPEN=$CI/logs/audit`，env.sh 设）：`sys.addaudithook` 看每个 Python 层的 `open()`/`os.open()`，打开旧 shared 目录或 `~/.cache/huggingface/lerobot` 下的文件（按路径和解析后的真实路径判断）、以写方式打开 `$CI` 以外的文件，就记到 `logs/audit/audit_<host>_<pid>.log`；没有命中就不写。C 代码直接打开的文件（MuJoCo、XLA）看不到，由 `scripts/proc_watch.py` 补。
- 克隆里写死旧路径的地方（提交 d9a06a7）：`contextflow/policy.py` 的 `ROOT` → `$SH/datasets/libero_lerobot`；`contextflow/config.py` 和 `openpi_icl/config.py` 的 `SHARED_ROOT` 默认值 → `$SH`；克隆自带的 `libero_config/config.yaml` → `$SH`（和 `$CI/libero_config/config.yaml` 逐字相同）；`contextflow/train.py` 的 JAX 编译缓存从 `~/.cache/jax` 改成 `$JAX_COMPILATION_CACHE_DIR`（默认 `$CI/.cache/jax/<hostname>`）。
- 没改、也不导入、不运行的写着旧路径的文件：`contextflow/prep_data.py`、`relayout/gen.py`、`relayout/gen_same.py`、`relayout/shapes.py`、`relayout/replay_ratio.py`、`libero_icl/report.py`、`libero_icl/check_openpi_policy.py`、`libero_icl/convert_lerobot.py`、`scripts/pipeline.sh`、`scripts/v2_jobs.sh`、克隆自带的 `code/env.sh`；`layout_lib` 的 `env_cf.sh`、`env_vid.sh`（`scripts/eval_cell.sh` 只 source `$LT/env_cf.sh`，也不用）。`openpi_icl/train.py` 第 171 行也写着 `~/.cache/jax`，不导入。`grep -rl /high_perf_store3/users/fuhu/shared` 在 `$CI` 的代码、配置、环境脚本里只找到上面这些文件。
- conda env 的 editable 安装：`libero`、`robomimic` 的 finder 指向 `/high_perf_store2/.../spatialforcing_openpi_sf_offline/shared/...`（这个路径不存在）；PYTHONPATH 上的 `$SH/libero/LIBERO` 排在前面，LIBERO 从 `$SH` 导入（见下面的打开文件检查）。robomimic 只有 `libero/lifelong` 用，本任务不导入。

**渲染自检**（08:51，`scripts/m0_render.sh`，`logs/m0/render_check.log`，`outputs/m0/render_check.json`）
- 克隆里的 `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7`（8 个子进程同时启动，`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`）：8 张卡都是 `top_sum` 17989059、`wrist_sum` 18617173（std 50.26 / 63.29，均值 119.51 / 123.68），`all_identical: true`。
- 同时用 `scripts/proc_watch.py` 每 0.2 s 读渲染进程的 `/proc/<pid>/maps` 和 `/proc/<pid>/fd`（`logs/m0/proc_render.json`）：9 个进程、291 个路径，LIBERO 的素材从 `$SH/libero/LIBERO/libero/libero/assets/...` 打开，旧 shared 目录和 `~/.cache/huggingface/lerobot` 下的 0 个，`$CI` 以外以写方式打开的 0 个。

**写入检查**（`scripts/find_writes.sh $CI/.stamps/m0_start`，09:10 做完，`logs/m0/find_writes.txt`）：`find -newer` 在 `$CF`、`$RL`、`$LT`、`$ZW/cf_official`、`$ZW/demo_swap`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/critic`、`$ZW/reports`、`$ZW/paper_icml2027`、`$ZW/conda_envs`、`$SH`、`~/.cache`、`~/.nv`、`~/.triton` 下都是 0 个。
- `$ZW/vlm_critic` 4 个：都在 `vlm_critic/B` 下（`B/logs/m5/...`、`B/vc_code/.git`、`B/.cache/tmp`），是 vlm_critic B 会话写的，本会话没有碰 `vlm_critic`。
- `$ZW/ici_vla` 147,411 个：r5hcz 上的 ICI-VLA 复现在写，本会话没有碰。
- `/tmp`：只有目录本身的 mtime 变了，没有新文件（bash 的 here-document 临时文件建了又删；之后的命令都先设 `TMPDIR=$CI/.cache/tmp`）。

**记一笔**：
- 08:47 我为了确认旧目录还在，跑过一次 `ls -la /high_perf_store3/users/fuhu/shared | head -3` 和 `readlink -f`（只列目录，没有读里面的文件）。以后不再碰它。
- 09:00 测审计钩子时故意 `open()` 了一次旧目录下一个不存在的文件名（`__ci_audit_probe_nonexistent__`，返回 FileNotFoundError，钩子记下了它）；目录里没有这个文件，什么也没读到。

**M0 验收**：主机名含 p5wsv；8 卡空闲；渲染 8 卡都是 17989059 / 18617173；`$SH` 能读（LIBERO 素材从 `$SH` 打开），渲染进程没有打开旧目录下的文件；克隆的提交号见上。没有第 9 节的情况。

## M1 代码、单元测试、核对、门槛、冒烟（2026-12-08 09:15 – 17:40）

时间戳文件 `$CI/.stamps/m1_start`（09:16）。代码都在 `$CI/code` 的 `ctx_index` 分支，tag `ci_m1` = aed57aa（17:18 打）。

### 代码（提交 eb9b19a、aed57aa）
- `contextflow/ctx_index.py`（新）：四种索引（`frame_indices` / `step_indices` / `key_frames` / `index_arrays`，两端以外图像、状态重复端点，动作换成"不动 + 最近一端的夹爪指令"）；切换去抖 `switches`（新符号保持 3 步，切换时刻是新符号第一步，起始符号 −1 = 开）、示范分段 `segment_demo`（每一步的状态）、本回合因果阶段 `rollout_phase`（网格状态，判定在 ≥ o+3 的第一个网格点，抓空退回 2k 且起始时刻不变）、对齐位置 `phase_position`、训练用 `train_alignment` + `jitter`（±8，截断）、测试用 `PhaseTracker`（记实际执行的前 5 步和每次推理的状态）、`state` 规则 `state_position`（照 `relayout/replay_policy.py`）、换部分时的 `map_phase`。训练和测试调同一个 `rollout_phase`。
- `contextflow/data.py`：`demo_arrays(..., index, j, seg)`，索引 U 走原来的代码（逐字节不变）；`index_demo`；`CFDataset(demo_index, align_jitter)` 初始化时算好所有回合的分段，`__getitem__` 用取示范的同一个 rng 抽抖动（U 不多抽）。`relayout/data.py` 的 `LayoutPairDataset` 同样改。
- `contextflow/config.py`：`TrainConfig.demo_index`、`align_jitter`、`task_ids`（只给冒烟用）；配置 `ci_u`、`ci_k`、`ci_l`、`ci_gl`（`demo_frames=12, demo_steps=192`）、`ci_v9_k`、`ci_v9_l`、`ci_v9_gl`，`checkpoint_base_dir = $CI/outputs/checkpoints`。CPU 上 `get_config` 逐字段比：和 `cf_a2`（v9 的和 `rl_mate_nat_shf`）只差名字、检查点目录、索引、抖动和 GL 的帧数 / 步数（`logs` 见本节核对）。种子 43 用 `--seed 43 --exp_name s43`（relayout 的做法）。
- `contextflow/policy.py`：`CtxIndexPolicy(ContextFlowPolicy)`：U、K 每个任务算一次缓存（`force_recompute` 时每次推理重取数组、重算缓存，给 G2），L、GL 每次推理按 j 重取数组、`_demo_cache` 重算缓存再传给 `_sample(..., cache=...)`；`--align phase|time|state|vis`（vis 用 `libero_icl/dinov2.py` 原函数，示范帧特征在 `set_task` 算一次）；`reset()` 只清历史，不动 `_rng`；示范部分替换（被换的部分各自按自己那条回合取：U 均匀、K 自己的关键帧、L/GL 用同样的 (q, t − τ_q) 映到自己的分段，只配 phase）。每次推理在 info 里记 `t_pol`、`q`、`tau`、`j`、`j_phase`、刚执行的 5 个夹爪符号 `g`、末端位置 `eef`、手指开度 `grip`、`infer_ms`、`cache_ms`（eval_libero 存进 `trials[i].retrieval`）。`ContextFlowPolicy` 本身没改。
- `libero_icl/eval_libero.py`：`--policy ctxindex`（加进"每个进程只建一次策略"的名单）、`--align`、`--force_recompute`、`--demo_images/--demo_state/--demo_actions`、`--replay_mode phase`；结果里加 `code_version`（git describe）。`relayout/replay_policy.py`：`phase` 模式（按第 3.2 节的 j 执行示范动作）。
- `contextflow/ctx_stats.py`（第 1.4 节的数）、`contextflow/ctx_check.py`（不用模型的核对）、`contextflow/ctx_diag.py`（事后 DTW 的 j\*，只做诊断）。
- 自己定的细节（任务书没写死的地方）：
  - 示范最后一次合上以后再没有松开（无法判定）时，照第 3 条规则留在阶段 2K+1，所以分段边界里有它（B = [0, …, c_K, L]），但它不算搬运（K 关键帧和第 1.4 节的搬运次数都不算它）。训练任务里这样的回合 139 条（任务 9 有 40 条、16 有 46 条、1 有 28 条等）。
  - 训练帧不在网格上时，切换已确认但第一个 ≥ o+3 的网格点还没到，就还没判定，阶段保持 2k+1（和测试时上一次推理看到的一致）。
  - K 的 ±8 候选按时间排序；最大空档相同时取最早的；中点四舍五入取 (a+b+1)//2。
  - 夹爪符号：动作第 7 维 > 0 为合，否则为开（和 `layout_eval` 记第一次合上的规则一样）。
  - 评测驱动 `scripts/eval_cell.sh`、`scripts/run_cells.sh` 照 `$RL/scripts` 抄（只用 `cat` 读过，没有调用或 source），根目录、日志换成 `$CI`；格子清单 `scripts/cells.py`；训练 `scripts/train.sh`。
- `env.sh` 补了 `NUMBA_CACHE_DIR=$CI/.cache/numba`：第一次 G1/G2 时打开文件审计发现 robosuite 的 numba 函数（`cache=True`）每个进程 12 次以写方式探测 `conda_envs/.../robosuite/utils/__pycache__`（`tempfile` 的 O_TMPFILE 匿名文件，目录里没有新文件，目录和 `.nbi/.nbc` 的 mtime 仍是 11-23）。改了以后 numba 的缓存建在 `$CI/.cache/numba`，审计不再命中；同一个 LIBERO 场景 15 步以后的末端位置和改之前逐位相同。这 30 个进程的审计记录移到 `logs/m1/audit_numba_probe/`。

### 单元测试
- `contextflow/tests/test_ctx_index.py` 20 个（CPU）：U 和 91e63f02c82c 的 `demo_arrays` 逐字节相同（6 条 A8 示范 + 训练回合，经 `demo_arrays` 和经 `index_arrays` 两条路）；`CFDataset` 索引 U 时同一次抽样的输出不变；6 条 A8 示范的分段（S1 46/96 … TO2 51/131，和第 1.4 节相同）；K 的例子（S1 [0,19,38,46,54,88,96,100]、S2 [0,24,48,56,64,92,100,106]、O1 [0,47,55,63,153,161,169,174]、无搬运 = U、两次搬运）；L、GL 的帧号步号和两端填充；去抖、抓空退回、判定用网格状态、阶段超过示范、末尾只合不松；数据集和 tracker 的 j 相同；示范喂给自己；抖动范围；`CFDataset` 的 L 窗口；策略 `reset()` 和连续两个试验互不影响；重算缓存和 `set_task` 的逐位相同；换部分；`state` 规则和 `ReplayPolicy` 一致；`replay_phase`；DINOv2 特征和原函数一致。
- 加上已有的 `contextflow/tests/test_contextflow.py`、`relayout/tests/test_data.py`：46 个全过（09:28–09:43，eb9b19a，`logs/m1/unit_tests_existing.log`）；在 `ci_m1` 上又跑一遍（`logs/m1/final/unit_tests.log`，结果见下）。

### 第 1.4 节的数（`python -m contextflow.ctx_stats --v9`，`outputs/m1/gripper_stats.json`，只读 36 个训练任务）
| 量 | 本次 | 第 1.4 节 |
|---|---|---|
| 切换次数等于众数的回合 / 同任务回合对次数相同 | 91.69% / 85.37% | 91.7% / 85.4% |
| 搬运次数（每一步版本） | 97.43% / 95.66% | 97.4% / 95.7% |
| 搬运次数（网格版本） | 97.49% / 95.78% | 97.5% / 95.8% |
| 网格点在回合结束以后的最后一次松开 | 86 次 | 86 次 |
| Goal/Object/Spatial 两次夹持的第一次净位移中位数 | 2.5 cm（56 次） | 2.5 cm（56 次） |
| 一次就成功的搬运 中位数 / 1% 分位 | 28.79 / 7.83 cm（944 次） | 28.8 / 7.8 cm（944 次） |
| 没有搬运的任务（task_index） | 9、15、16、19 | 9、15、16、19 |

1,516 条回合，63,396 个有序回合对。每一步版本和网格版本都和第 1.4 节差 < 0.05 个百分点；网格版本 97.49% ≥ 95%、95.78% ≥ 93%，没有第 9 节第 5 条的情况。"一次就成功"按"只有一对合-松、松开以后没再合上"算（先按"只有一对合-松"算是 947 次，多出的 3 条以合上结束，和"只算以松开结束的"不符，改了定义；阈值和规则没动）。
v9 的三个数据目录（只报告）：`relayout_v1` 2,529 条：网格版本 97.98% / 96.18%；`relayout_mate_nat_v1` 1,940 条：97.73% / 95.35%；`relayout_shuffle_v1` 982 条：98.57% / 97.22%。

### 不用模型的核对（`python -m contextflow.ctx_check`，`outputs/m1/align_check.json`）
- 6 条 A8 示范喂给自己：每个网格点 j = t，只在切换后的第一个网格点差 1–2 步（S1、S2、O1、O2、TO1 各 1–2 处，TO2 0 处）。
- 1,516 条训练回合各配同任务另一条作示范，49,295 个网格点上数据集的 `train_alignment` 和测试时的 `PhaseTracker` 算出的 j 0 处不同。
- 训练回合喂给自己：94.6% 的网格点 j = t；差 > 8 步的 132 条回合里 129 条只在抓空期间（合上以后、判定之前按 2k+1 算，j 先跳到示范真正那次夹持的段里，判定为抓空后退回），3 条是每一步版本和网格版本判定不同（6 cm 附近）。都是第 3.2 节规则本身的行为。

### 门槛 G1、G2 和 `replay_phase`
- 第一次（09:18–09:34，代码 eb9b19a，`env.sh` 还没有 `NUMBA_CACHE_DIR`；结果移到 `outputs/m1/pre_tag_eval/`）：G1、G2 都和 `$LT/outputs/eval/cf_a2/none/` 的 200 次逐次相同（`outputs/m1/gate_g1.json`、`gate_g2.json`）。
- 打 tag 以后在最终环境里重跑（17:19–17:35，代码 `ci_m1`，结果 `outputs/eval/{g1_cf_a2,g2_cf_a2,replay_phase}/`，日志 `logs/m1/final/`）：
  - **G1**（`--policy contextflow --config cf_a2`，原来的 `ContextFlowPolicy`，`$SH` 路径）：S1 33、S2 32、O1 25、O2 48，共 138/200，**200 次的成功与否和步数都和 `$LT` 相同**（`outputs/m1/gate_g1_final.json`）。
  - **G2**（`--policy ctxindex --config cf_a2 --force_recompute 1`：索引 U，每次推理重取示范数组、重算示范缓存）：同样 138/200，**200 次逐次相同**（`outputs/m1/gate_g2_final.json`）。
  - **`replay_phase` 的 G22**（不用模型，按第 3.2 节的 j 执行示范动作）：留出 不动 S1 29、S2 35、O1 34、O2 46 = 144/200，挪 5 cm 22/200，挪 10 cm 0/200，交换 0/100；训练 不动 81/100，挪 5 / 10 cm 0，交换 0。和第一次的 1,100 次逐次相同。
- 每格 50 次、初始状态 0–49、seed 7、replan 5、`--exclude ""`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`、`MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES`、`--save_retrieval 1`，每个进程只跑一个任务（`scripts/eval_cell.sh`、`scripts/run_cells.sh`）。

### GPU 冒烟（09:39–10:55，`scripts/m1_smoke.sh`，日志 `logs/m1/smoke.log`、`logs/train_<配置>_smoke.log`）
每个新配置 300 步（batch 32，4 卡 FSDP，cf_a2 的余弦学习率的前 300 步），两个一组同时跑（GPU 0–3、4–7）；CFDataset 的配置用任务 101、120，v9 的用 120、121（有重排、外观组、打乱场景的回合，`relayout dataset` 日志里 503 / 317 / … 条都读到了）。

| 配置 | 每步秒数（第 50–290 步） | loss 第 0 → 250 步 |
|---|---|---|
| `ci_l` | 1.81 | 0.612 → 0.159 |
| `ci_gl` | 2.30 | 0.639 → 0.160 |
| `ci_k` | 1.92 | 0.630 → 0.172 |
| `ci_u` | 1.90 | 0.626 → 0.166 |
| `ci_v9_l` | 1.87 | 0.677 → 0.141 |
| `ci_v9_gl` | 2.27 | 0.651 → 0.145 |
| `ci_v9_k` | 1.88 | 0.655 → 0.157 |

- loss 都在下降，没有 NaN；都 < 3 s/步。GL 比 L 慢 27%（任务书估计 10–20%），20k 步约 12.8 h，第 1 轮约 12.8 h 训练 + 评测，仍在 30 h 门槛以内。
- 闭环（每个冒烟检查点 TO1 不动 3 次，每卡 1 个进程，`outputs/smoke/eval/`）：7 个都跑通（300 步的模型都失败，只看代码路径和延迟）。每次推理的用时（中位数，不含每个试验第一次）：静态 U 88.8 ms、K 88.4 ms；动态 L 191.6 ms（其中重算示范缓存 97 ms）、GL 218.0 ms（缓存 129 ms）；v9 的三个相近（89.3 / 191.8 / 226.9 ms）。G2（真实 cf_a2 检查点，每卡 1 个 G2 进程 + 至多 2 个重放进程）：219 ms，其中缓存 113 ms。

### 打开文件检查
- `scripts/proc_watch.py`（读 `/proc/<pid>/maps`、`/proc/<pid>/fd`，写方式看 `fdinfo` 的 flags）：G1/G2/重放（`logs/m1/proc_eval_gates.json`，30 个进程；`logs/m1/final/proc_eval.json`，33 个进程，含子进程）、冒烟训练（`logs/m1/proc_train_smoke.json`，7 个训练主进程）、冒烟闭环（`logs/m1/proc_eval_smoke.json`）：旧 shared 目录和 `~/.cache/huggingface/lerobot` 下的文件 0 个，`$CI` 以外以写方式打开的 0 个。读到的是 `$SH/libero/...`、`$CF/data` 和检查点、`conda_envs`（库）、`$CI`。
- 冒烟训练时 `proc_watch` 只匹配了训练主进程（数据 worker 是 spawn 出来的，命令行不同）；worker 由打开文件审计覆盖（每个 Python 进程都装了钩子）：`logs/audit/` 在 numba 那次以后 0 条。之后的 `proc_watch` 加了 `--children`（连子进程一起看），流水线的训练和评测都用它。

### 记一笔
- 10:55 冒烟做完以后到 17:18 中间约 6.4 h 什么也没跑：我这边的会话在 10:55 后停住了，17:18 才继续（工具调用的时间戳从 10:5x 直接跳到 17:18）。这段时间 GPU 空闲，算进总用时。
- 打 tag 的顺序：先确认 eb9b19a 上 G1/G2/重放都通过，代码路径（`eval_libero`、`policy`、`ctx_index`、`replay_policy`）到 aed57aa 没变（aed57aa 只加了 `ctx_check.py`、`ctx_diag.py`），在 aed57aa 打 `ci_m1`，再在最终环境里重跑 G1、G2、`replay_phase` 和全部单元测试（46 个，17:19–17:34 全过，`logs/m1/final/unit_tests.log`），都通过以后启动第 1 轮训练。

**写入检查**（`scripts/find_writes.sh $CI/.stamps/m1_start`，17:54 做完，`logs/m1/find_writes.txt`）：`$CF`、`$RL`、`$LT`、`cf_official`、`demo_swap`、`icl`、`embodied_icl`、`critic`、`reports`、`paper_icml2027`、`conda_envs`、`$SH`、`~/.nv`、`~/.triton` 都是 0 个。别人写的：`vlm_critic/report/` 32 个（另一个会话 09:20 写的合并报告）、`ici_vla` 2,306 个（r5hcz）、`~/.cache/pip` 5 个（`selfcheck` 里写着 `marl/conda_envs/comad310` 和 `maicc`，09:27–09:28，别的项目的 pip；本会话没有跑过 pip，`PIP_CACHE_DIR` 也指向 `$CI/.cache/pip`）。`/tmp` 只有目录本身的 mtime。

**M1 验收**：单元测试全过（46 个）；每一步版本和网格版本分别 97.43% / 95.66%、97.49% / 95.78%，和第 1.4 节差 < 0.5 个百分点；G1 和 G2 都和 `$LT/outputs/eval/cf_a2/none/` 逐次相同（200 次）；冒烟 loss 下降；没有打开旧目录下的文件。tag `ci_m1` = aed57aa。没有第 9 节的情况。

## M2 第 1 轮：`ci_l`、`ci_gl`（2026-12-08 17:37 起）

- 17:37:00 `setsid nohup bash scripts/pipeline.sh`（`logs/pipeline.log`）：`ci_l` 在 GPU 0–3，`ci_gl` 在 GPU 4–7，`python -m contextflow.train --config <配置> --exp_name run --fsdp_devices 4 --resume`（`scripts/train.sh`），日志 `logs/train_ci_l.log`、`logs/train_ci_gl.log`。代码 `ci_m1`。数据集：1,516 条回合、251,068 帧、36 个任务（和 CF\* 相同）。
- 流水线：两个都到 19999 以后才评测（训练期间不跑评测），评测完自动开第 2 轮（见 `scripts/pipeline.sh` 的说明：第 4.3 节的时间门槛、第 4.2 节选 best、D 格子、第 3 轮）。
- 2026-12-09 03:47 `ci_l` 训完（10.2 h；第 1000–19999 步 1.82 s/步，和 cf_a2 的 1.81 相同；loss 0.651 → 最后记录 0.068，cf_a2 是 0.061）。检查点 `outputs/checkpoints/ci_l/run/{10000,19999}`。照第 4.2 节，GPU 0–3 等 `ci_gl` 训完以后才一起评测（训练期间不跑评测）。
- 05:38 `ci_gl` 训完（12.0 h；第 1000–19999 步 2.15 s/步，比 `ci_l` 慢 18%；loss 0.655 → 最后记录 0.067）。05:40 `r1_train` 完成（`outputs/pipeline/r1_train.done`，第 1 轮训练用时 12.1 h），05:40 开始第 1 轮评测：G22 × 2 + R × 2 = 92 格，8 卡每卡 3 个进程（`logs/cells_r1_eval.log`）。
- 07:25 第 1 轮评测完成（92 格，1 h 45 min，`outputs/pipeline/r1_eval.done`）。

**第 1 轮结果**（留出 /200、交换 /100、训练 /100；只记录，不据此改任何东西）

| 模型 | 留出 不动 | 挪 5 | 挪 10 | 交换 | 训练 不动 | 挪 5 | 挪 10 | 交换 |
|---|---|---|---|---|---|---|---|---|
| U（`cf_a2`，已有） | 138 | 111 | 68 | 0 | 100 | 84 | 28 | 0 |
| `ci_l` | 100 | 90 | 44 | 0 | 97 | 74 | 18 | 0 |
| `ci_gl` | 133 | 93 | 50 | 0 | 95 | 68 | 18 | 0 |
| `replay_phase`（M1） | 144 | 22 | 0 | 0 | 81 | 0 | 0 | 0 |

- 留出不动按任务：`ci_l` S1 27、S2 3、O1 22、O2 48；`ci_gl` 37、5、46、45（U 33、32、25、48）。
- 和 U 配对（单种子）：L 不动 −19.0 pp [−26.8, −10.8]，p = 1.1e−5，更低；挪 10 cm −12.0 [−18.9, −5.0]，p = 0.0012，更低。GL 不动 −2.5 [−11.2, +6.2]，p = 0.65，没有明显差别；挪 10 cm −9.0 [−16.3, −1.5]，p = 0.025，不确定。
- 挪 10 cm 离老位置更近的比例 / 去老位置而失败：`ci_l` 0.460 / 35，`ci_gl` 0.437 / 64（U 0.477 / 59）。
- R（换对齐信号，对各自的 `phase`）：L 不动 time +2.0 / state +3.0 / vis +6.5，挪 10 cm +6.5 / +2.5 / +4.5；GL 不动 −7.5 / −3.0 / 0.0，挪 10 cm +5.0 / +2.0 / −1.5（百分点；类别、区间、p 见报告）。对齐误差 |j − j\*| 中位数 / 90% 分位（步）：L phase 8 / 43，time 23 / 90，state 6 / 48，vis 8 / 40；GL phase 7 / 32，time 20 / 74，state 4 / 27，vis 6 / 32。
- 评测时（每卡 3 个进程）每次推理：`ci_l` 486 ms（重算缓存 239 ms），`ci_gl` 583 ms（334 ms）；G2 的 U（每卡 1–3 个进程）224 ms。
- 报告脚本的一个 bug（不是索引、对齐代码）：第 6 节的类别判断用浮点差值，差正好 5.0 个百分点时算成 4.999…，把"不确定"判成了"没有明显差别"（`ci_gl_time` 挪 10 cm，60 vs 50）。改成用整数计数算差值（`scripts/ci_stats.py`，自检里加了 5.0 和 10.0 的边界例子）。

**M2 验收**（`scripts/check_cells.py`，`outputs/m2/cells_check.json`）：`ci_l`、`ci_gl` 都到第 19999 步；92 格齐全，每格都记着 50 次、初始状态 0–49、seed 7、replan 5、`layout_eval` = `layout_m1`、代码 `ci_m1`、示范回合号（A8）、索引和对齐信号，以及每次推理的对齐记录。训练和评测进程的打开文件（`logs/proc_r1_train.json` 36 个进程含数据 worker、`logs/proc_r1_eval.json` 92 个进程）：旧目录 0 个，`$CI` 以外写 0 个；审计日志 0 条。写入检查见 M3 开头。用时：到 M2 结束 22.7 h（< 30 h，不砍 `ci_k`）。

## M3 第 2 轮：`ci_k`、`ci_u_s43`（2026-12-09 07:26 起）

- 07:26:29 流水线开始第 2 轮：`ci_k`（种子 42）在 GPU 0–3，`ci_u`（`--seed 43 --exp_name s43`）在 GPU 4–7（`logs/train_ci_k.log`、`logs/train_ci_u_s43.log`）。时间戳 `.stamps/m3_start`（07:28）。
- M2 的写入检查（`scripts/find_writes.sh .stamps/m2_start`，时间戳补成 12-08 17:36，07:42 做完，`logs/m2_find_writes.txt`）：`$CF`、`$RL`、`$LT`、`cf_official`、`demo_swap`、`vlm_critic`、`icl`、`embodied_icl`、`critic`、`paper_icml2027`、`conda_envs`、`$SH`、`~/.nv`、`~/.triton` 都是 0 个。别人写的：`ici_vla` 724 个（r5hcz）、`reports/vlm_critic_20261209/` 23 个（12-09 02:09，vlm_critic 的合并报告）、`~/.cache/pip` 4 个（12-09 01:33 的 pip selfcheck，key 是 `marl/conda_envs/rolespec310`，别的项目，不是本会话）。`/tmp` 只有目录 mtime。
- 17:29 `ci_k`、`ci_u_s43` 训完（各 10.05 h，第 1000–19999 步 1.79 s/步；loss 最后记录 0.061 / 0.066；`ci_u_s43` 第 0 步 loss 1.026，和 relayout 的两个种子 43 运行第 0 步的 1.049、1.072 相近，第 100 步起和 `ci_k` 一样）。17:30 `r2_train` 完成，开始第 2 轮评测（G22 × 2 = 44 格）。
- 17:59 第 2 轮评测完成（44 格，29 min）。

**第 2 轮结果**

| 模型 | 留出 不动 | 挪 5 | 挪 10 | 交换 | 训练 不动 | 挪 5 | 挪 10 | 交换 |
|---|---|---|---|---|---|---|---|---|
| `ci_u_s43`（U 种子 43） | 146 | 102 | 53 | 0 | 100 | 90 | 20 | 0 |
| `ci_k` | 130 | 86 | 63 | 0 | 95 | 70 | 26 | 0 |

- 留出不动按任务：`ci_u_s43` S1 34、S2 23、O1 44、O2 45；`ci_k` 40、18、33、39。
- U 的种子差别 S_U（`cf_a2` 对 `ci_u_s43`，百分点）：留出 不动 4.0、挪 5 4.5、挪 10 7.5、交换 0；训练 不动 0、挪 5 6.0、挪 10 8.0、交换 0。
- K 对 U（单种子）：不动 −4.0 pp [−13.3, +5.4]，p = 0.47，没有明显差别（在种子差别以内）；挪 10 cm −2.5 [−10.1, +5.2]，p = 0.61，没有明显差别（在种子差别以内）。

**选 best**（17:59，`scripts/select_best.py`，`outputs/report/best.json`；第 4.2 节的规则：留出 不动 + 挪 10 cm 之和最大，相同看挪 10 cm，再相同按 K、L、GL 的顺序）：K 130 + 63 = **193**，L 100 + 44 = 144，GL 133 + 50 = 183 → **best = K**（不用看平局规则）。

**D 格子**（18:13，16 格，留出不动；换成配对任务的 A8 示范的那一部分）：

| 模型 | 本任务示范 | 只换示范动作 | 只换示范图像 |
|---|---|---|---|
| U（`cf_a2`，本协议下重跑） | 138 | 4（S1 0、S2 0、O1 0、O2 4） | 129（32、24、25、48） |
| best = K（`ci_k`） | 130 | 0 | 124（34、10、37、43） |

- U 只换动作 4/200 和 `$DS` 报告的 4 相同；只换图像 129（`$DS` 在 S1、S2 原始渲染下是 131）。
- 只换动作对本模型不换：U −67.0 pp，K −65.0 pp（都 p < 1e−38，更低）；K 对 U 的同一格：只换动作 −2.0 pp（p = 0.12），只换图像 −2.5 pp（p = 0.60），都没有明显差别。

**M3 验收**（`outputs/m3/cells_check.json`）：`ci_k`、`ci_u_s43` 到第 19999 步；G22 × 2 和 D 共 60 格齐全，每格的记录项都在（同 M2）；best = K 和选的依据如上。打开文件（`logs/proc_r2_train.json` 36 个进程、`proc_r2_eval.json` 44 个、`proc_r2_d.json` 16 个）：旧目录 0 个，`$CI` 以外写 0 个；审计日志 0 条。用时：到 M3 结束（18:13）33.5 h（< 50 h，不砍 `ci_v9_k`）。写入检查见 M4。

## M4 第 3 轮：`ci_k_s43`、`ci_v9_k`（2026-12-09 18:13 起）

- 18:13:20 流水线开始第 3 轮：`ci_k`（`--seed 43 --exp_name s43`）在 GPU 0–3，`ci_v9_k`（v9 = `rl_mate_nat_shf` 的配方换 K 索引，种子 42）在 GPU 4–7（`logs/train_ci_k_s43.log`、`logs/train_ci_v9_k.log`）。时间戳 `.stamps/m4_start`。
- M3 的写入检查（`.stamps/m3_start` 12-09 07:28 起，18:34 做完，`logs/m3_find_writes.txt`）：只读目录、`conda_envs`、`$SH`、`~/.cache`、`~/.nv`、`~/.triton` 都是 0 个。别人写的：`ici_vla` 329 个（r5hcz）、`reports/ici_retrieval_20261209/` 24 个（ICI-VLA 的报告，另一个会话写的）。`/tmp` 只有目录 mtime。
- 2026-12-10 04:14 `ci_k_s43` 训完（10.0 h；第 1000–19999 步 1.79 s/步；第 0 步 loss 1.018，和 `ci_u_s43` 的 1.026 相近；第 19000–19999 步平均 0.0645），04:17 `ci_v9_k` 训完（10.1 h；1.80 s/步，`rl_mate_nat_shf` 原来 1.91；第 0 步 0.657；平均 0.0638，`rl_mate_nat_shf` 0.0636）。两个日志里 loss 和梯度范数都没有 NaN / inf。04:18 `r3_train` 完成（第 3 轮训练 10.1 h），开始第 3 轮评测（G22 × 2 = 44 格，8 卡每卡 3 个进程，`logs/cells_r3_eval.log`）。
- 04:46 第 3 轮评测完成（44 格，28 min，`outputs/pipeline/r3_eval.done`），流水线结束，距 M0 开始 44.05 h。

**第 3 轮结果**（只记录，不据此改任何东西）

| 模型 | 留出 不动 | 挪 5 | 挪 10 | 交换 | 训练 不动 | 挪 5 | 挪 10 | 交换 |
|---|---|---|---|---|---|---|---|---|
| `ci_k_s43`（K 种子 43） | 149 | 110 | 47 | 0 | 100 | 81 | 24 | 0 |
| `ci_v9_k`（v9 + K） | 112 | 131 | 101 | 2 | 59 | 69 | 65 | 0 |
| 参照 `ci_u_s43`（U 种子 43） | 146 | 102 | 53 | 0 | 100 | 90 | 20 | 0 |
| 参照 v9 种子 42（`rl_mate_nat_shf`，已有） | 111 | 118 | 95 | 22 | 66 | 73 | 70 | 0 |

- 留出不动按任务：`ci_k_s43` S1 30、S2 28、O1 43、O2 48；`ci_v9_k` 44、11、14、43。
- K 种子 43 对 U 种子 43：不动 +1.5 pp [−6.1, +9.1]，p = 0.79；挪 10 cm −3.0 [−9.4, +3.4]，p = 0.44；都没有明显差别。两个种子合并（400 对）：不动 −1.25 [−7.3, +4.8]，p = 0.74；挪 10 cm −2.75 [−7.7, +2.2]，p = 0.32；都没有明显差别，判定"没有判定为好或差"。
- v9 + K 对 v9 种子 42：不动 +0.5 [−5.8, +6.8]，p = 1；挪 10 cm +3.0 [−3.8, +9.8]，p = 0.47；都没有明显差别（在种子差别以内）。交换 2/100 对 22/100，−20.0 [−29.2, −11.4]，p = 1.1e−05，更低，超出 max(v9 种子差 12, S_U 0) = 12 pp。
- 挪 10 cm 离老位置更近的比例 / 去老位置而失败：`ci_k_s43` 0.505 / 71（`ci_u_s43` 0.465 / 60）；`ci_v9_k` 0.280 / 13（v9 0.291 / 7）。
- 每次推理（评测时每卡 3 个进程，留出不动）：`ci_k_s43` 184 ms，`ci_v9_k` 179 ms。

**M4 验收**（`scripts/check_cells.py`，`outputs/m4/cells_check.json`，12-10 06:11）：`ci_k_s43`、`ci_v9_k` 都到第 19999 步（`outputs/checkpoints/ci_k/s43/19999`、`ci_v9_k/run/19999`，都有 `_CHECKPOINT_METADATA` 和 `params`）；44 格齐全（44 ok / 0 bad），每格都记着 50 次、初始状态 0–49、seed 7、replan 5、`layout_m1`、代码 `ci_m1`、A8 示范回合号、索引和对齐信号，以及每次推理的对齐记录。打开文件（`logs/proc_r3_train.json` 36 个进程含数据 worker，`proc_r3_eval.json` 44 个）：旧目录 0 个，`$CI` 以外写 0 个；`logs/audit/` 0 条。写入检查（`scripts/find_writes.sh .stamps/m4_start`，12-09 18:22 起，12-10 06:24 做完，`logs/m4_find_writes.txt`）：`$CF`、`$RL`、`$LT`、`cf_official`、`demo_swap`、`vlm_critic`、`icl`、`embodied_icl`、`critic`、`reports`、`paper_icml2027`、`conda_envs`、`$SH`、`~/.cache`、`~/.nv`、`~/.triton` 都是 0 个。别人写的：`ici_vla` 233 个（r5hcz）。`/tmp` 5 个：目录本身的 mtime，和 kiro-cli 客户端自己的日志（`/tmp/kiro-log/kiro-chat.log`、`kiro-tui.log`、`/tmp/kiro-tui-ready-571f…/ready`，12-10 02:10 建），不是本任务的进程写的。没有第 9 节的情况。

## M5 报告（2026-12-10 06:10 起）

- 时间戳 `.stamps/m5_start`（06:10:50）。
- 报告脚本：`source $CI/env.sh && python $CI/scripts/make_report.py`（读结果 `scripts/report_data.py`，第 6 节的统计 `scripts/ci_stats.py`，md `scripts/report_md.py`，图 `scripts/report_fig.py`）→ `outputs/report/REPORT.md`、`REPORT_inline.md`（3 张图 base64 内嵌，没有剩下 `figures/` 链接）、`numbers.json`、`figures/{index_o1,jt_curves,loss}.png`。最后一次生成 09:29 UTC。改之前的三个脚本备份在 `.cache/tmp/*.bak_m5`。
- 这次改的都是报告脚本（不涉及索引、对齐和评测代码；`$CI/code` 仍是 `ci_m1` = aed57aa，`git log ci_m1..HEAD` 为空，工作区干净）：
  - `make_report.py` 改成以模块 `make_report` 运行：原来以 `__main__` 运行时 `report_md` 拿到的是另一份 `LABEL`，表里的 `ci_k_s43`、`ci_v9_k` 没有换成"K 种子 43""v9 + K"；
  - 问题 2 的配对比较：v9 + K 原来误和 U 比，改成和 v9 种子 42 比；K 种子 43 对 U 种子 43；
  - 第 6 节"在种子差别以内"加到所有单种子比较上（问题 3 的换信号、D、对 `replay_phase`、第 4 节的总表；问题 2 的两个指标用 U 两个种子在同一指标上的差，v9 + K 用 max(v9 的, U 的)）；
  - 每个问题先写回答（类别、差值、95% 区间、p），再列表，最后列来源目录；问题 2–5 的回答都由数据生成；问题 5 给了论文的写法和适用范围；
  - 400 对的合并差值是 0.25 pp 的倍数，改成需要时显示两位小数（−1.25 原来按 round-half-even 显示成 −1.2）；
  - 加了：G1、G2 从结果现在所在的目录（`outputs/eval/g{1,2}_cf_a2/none/`）重新逐次比（`outputs/m1/gate_g*_final.json` 里记的是移动之前的路径 `outputs/m1/final/eval/...`，那个目录现在是空的）；流水线的时间门槛（`outputs/pipeline/*.done`）；`$DS` 的 D 参考数（`$DS/outputs/report/numbers.json` 的 `closed_loop.cf_a2`：138 / 131 / 4）；M1 冒烟的静态 / 动态延迟；训练第 19000–19999 步的平均 loss 和 NaN 计数；索引示意图的帧号、步号表；按任务拆开的对齐误差。
- 记一笔：L、GL 对 `replay_phase` 的"分不出"（第 6 节：p ≥ 0.05 且差 < 5 个百分点），报告按 |差| < 5 判（和"没有明显差别"的定义一致），L、GL 都不满足；GL 是 −5.5 pp、p = 0.27，按带符号的差（只要求差 < +5）读就会算"分不出"。两种读法报告里都写了，结论按绝对值。
- 核对：
  - `python $CI/scripts/check_report_numbers.py` → `outputs/report/numbers_check.json`：REPORT.md 里 2,403 个数字（跳过 inline code、图片链接和带数字的名字）都能在 `numbers.json` 里找到，0 个找不到；G22 总表 17 行 128 格的"成功数 / 试验数"从结果文件逐次的 `success` 重新数，0 处不同。
  - 用 scipy 的 `binomtest` 直接从结果文件独立重算问题 1 的比较：K 对 U −4.0（p = 0.466）/ −2.5（0.609），K 种子 43 +1.5（0.795）/ −3.0（0.441），合并 −1.25（0.745）/ −2.75（0.324），L −19.0（1.1e−05）/ −12.0（0.0012），GL −2.5（0.653）/ −9.0（0.0247），都和报告相同。`python scripts/ci_stats.py` 自检 ok。
  - 逐张看了图：`index_o1.png`（U 帧 0, 25, 50, 75, 99, 124, 149, 174；K 0, 47, 55, 63, 153, 161, 169, 174；L、GL 的窗口随 t 移动，超出两端的帧画端点）、`jt_curves.png`（12 个回合的 j、事后 DTW 的 j\*、分段边界、j = t）、`loss.png`（全程和第 10000–19999 步的滑动平均；L、GL 后期 loss 0.070，其余 0.063–0.065）。
  - `$CI` 共 277 GB（< 2 TB）。到 09:30 距 M0 开始约 48.8 h（< 72 h）。
- 记一笔：12-10 有几条命令在设 `TMPDIR` 之前用了 bash 的 here-document（bash 5.0.17 把它写成 `/tmp` 下的临时文件，用完就删），所以 `/tmp` 目录本身的 mtime 变了（09:24:15），没有留下文件；之后的命令都先设 `TMPDIR=$CI/.cache/tmp`。

**报告的结论**（`outputs/report/REPORT.md` 第 1 节，按第 6 节的规则）：
1. 只换索引，K、L、GL 都没有比 U 高。种子 42：K 不动 −4.0 pp、挪 10 cm −2.5（都没有明显差别，在种子差别以内）；L −19.0、−12.0（都更低）；GL −2.5（没有明显差别）、−9.0（不确定）。best = K，两个种子合并：不动 −1.25 [−7.3, +4.8]、挪 10 cm −2.75 [−7.7, +2.2]，都没有明显差别。
2. 按阶段对齐没有测出对重放示范轨迹的依赖有变化：挪 10 cm 离老位置更近的比例 L 0.460、GL 0.437（U 0.477），都没有明显差别；L、GL 都不满足"和纯重放分不出"；只换示范动作以后 U 4/200、K 0/200。
3. 换对齐信号的 12 个比较没有"更高"或"更低"（−7.5 到 +6.5 pp）；对齐误差中位数 / 90% 分位 time 最大（L 23 / 90、GL 20 / 74），state 的中位数最小（L 6、GL 4）。
4. 种子 43 上 K 对 U 也没有明显差别（+1.5、−3.0）；v9 + K 对 v9 主要指标没有明显差别（+0.5、+3.0），次要指标留出交换 2/100 对 22/100，更低。
5. 不建议主模型换索引；合并比较的 95% 区间上限 +4.8、+2.2 < +10，论文里可以写"示范放哪一段不是瓶颈"（范围：1 条示范、规则对齐、4 个留出任务）。

**写入检查**（`scripts/find_writes.sh .stamps/m5_start`，12-10 06:10 起，09:46 做完，`logs/m5_find_writes.txt`）：`$CF`、`$RL`、`$LT`、`cf_official`、`demo_swap`、`vlm_critic`、`icl`、`embodied_icl`、`critic`、`paper_icml2027`、`conda_envs`、`$SH`、`~/.cache`、`~/.nv`、`~/.triton` 都是 0 个。别人写的：`ici_vla` 1,141 个（r5hcz）；`reports/` 41 个，都是别的会话写的：`reports/ctx_index_visual_20261210/`（12-10 07:32–07:40，带它自己的 `src/build.py` 和 `.mplconfig`，读本任务的结果做的图解；这段时间本会话没有跑任何命令）、`reports/ici_retrieval_20261209/ICI-VLA 示范索引图解.md`（06:53）、`reports/icl_pi05_design_20261210/PLAN.md`。`/tmp` 只有目录本身（09:24:15 的 here-document，见上）。本会话只写了 `$CI`。

**M5 验收**：第 7 节的内容都在 `outputs/report/REPORT.md`（5 个问题的回答带类别、差值、95% 区间、p 和来源目录；索引示意图和帧号步号表；G22 总表含第 1.3 节的已有模型、Wilson 区间、按任务拆开；和 U 的配对比较表；挪 10 cm 的老 / 新位置表；D 表；对齐误差表和 j–t 曲线；训练 loss 曲线、每步用时、推理延迟；和两篇论文的不同；砍掉的格子和修过的 bug）；`REPORT_inline.md` 图片内嵌；`numbers.json` 含报告里的所有数字（`numbers_check.json`：0 个找不到，G22 128 格重数 0 处不同）；`find` 检查没有写到 `$CI` 以外。M0–M5 的验收都通过，没有第 9 节的情况。
