# pi0_check B：执行记录（p5wsv）

任务书 `$PC/GOAL.md` 第 4 节（B）。时间都是 UTC，主机 `t-20261203020019-p5wsv-worker-0`（下称 p5wsv）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$PC=$ZW/pi0_check`，`$PB=$PC/B`，`$CF=$ZW/contextflow_pi05`，`$CO=$ZW/cf_official`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`。

## M0 环境检查（2026-12-04 16:28 – 2026-12-05 05:53）

本会话 12-04 16:30 建好目录和克隆后中断了约 13 小时，12-05 05:52 接着做。A 的目录（`$PC/A`）也是同样的时间断开、同样的时间续上的。

**机器**
- `hostname`：`t-20261203020019-p5wsv-worker-0`。8 张 NVIDIA H20（97,871 MiB），驱动 535.261.03。
- GPU 空闲：12-04 16:28:40 和 12-05 05:52:38（`logs/m0_gpus.log`）两次 `nvidia-smi`，每张卡 3 MiB、利用率 0%，没有计算进程。
- 容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 743，`--auto-pause --process-scope nvml`）还在，和 cappro 那次（`$ZW/cappro/PROGRESS_offload_p5wsv.md` 第 1 节）一样：别的 GPU 进程出现就停掉占卡进程。不算"GPU 被别的任务占着"。
- CPU 180 核，内存 1.8 TB；`$ZW` 所在的 vePFS 剩 2.4 PB。

**渲染自检**
- `render_check.py` 从 `$ZW/cappro/code/contextflow/render_check.py` 原样复制到 `$PB/code/contextflow/`（`cmp` 相同；它来自 video_icl 的 73fdea5），模块名就是 `contextflow.render_check`，不用改。
- `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $PB/outputs/report/render_check.json`（日志 `logs/render_check.log`，05:52:39）：
  - 8 张卡都是 `top_sum` 17989059、`wrist_sum` 18617173（std 50.26 / 63.29，均值 119.51 / 123.68），`all_identical: true`；
  - 和预期值（`$ZW/cappro/offload/p5wsv/logs/render_check.log`，8 张卡 17989059 / 18617173）逐项相同。

**代码和克隆**
```bash
/usr/bin/git init $PB                      # .gitignore: code/ layout_lib/ outputs/ logs/ .cache/ envs/ PROGRESS.md
/usr/bin/git clone --no-hardlinks $CF/code $PB/code
/usr/bin/git -C $PB/code remote set-url --push origin DISABLED_no_push
/usr/bin/git -C $PB/code checkout -b pi0_check ce84a63
/usr/bin/git clone --no-hardlinks $LT $PB/layout_lib
/usr/bin/git -C $PB/layout_lib checkout --detach layout_m1
```
- `--no-hardlinks`：克隆的对象文件不和只读仓库共用 inode。
- `$PB/code`：分支 `pi0_check`，起点 ce84a63（`contextflow` 分支的 HEAD）；`git remote -v` 显示 push 地址 `DISABLED_no_push`。
- `$PB/layout_lib`：detached HEAD 5d22a59（tag `layout_m1`）。
- `$CO/code_official`：`git --no-optional-locks log` 是 c6dee89（Initial commit），工作区干净。B 只读它，用于第 4.2 节可选的官方 fork 对照。
- pi0_base：`/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params` 存在，24 个文件，共 12,014,432,583 字节（`find -type f | wc -l`，`du -sb`）。

**Python 环境**（`$ZW/conda_envs/openpi`，只用不改）：Python 3.11.16，jax 0.5.3，flax 0.10.2，numpy 1.26.4，mujoco 3.8.1，optax 0.2.8，orbax 0.11.13。openpi 来自 `$ZW/icl/openpi/src`（215abfb），`contextflow` 来自 `$PB/code`。

**环境脚本 `$PB/env.sh`**：照 `$RL/env.sh` 抄，改动：
- `PYTHONPATH` = `$PB/code`、`$PB/lib/pb_site`、`$ZW/icl/openpi/src`、`$ZW/icl/openpi/packages/openpi-client/src`、shared 的 LIBERO、`$PB/layout_lib/lib`、`$ZW/embodied_icl`；
- `ICL_ROOT=$PB`、新加 `PB_ROOT=$PB`（contextflow 的默认输出根目录）；`CF_ROOT` 仍指 `$CF`，只读数据、统计量和 B0 检查点；
- 缓存：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH` 在 `$PB/.cache/` 下，`JAX_COMPILATION_CACHE_DIR=$PB/.cache/jax/<hostname>`；
- `OPENPI_DATA_HOME` 仍是 `$ZW/icl/.cache/openpi`（只读分词器）。核对过：目录已是 777，分词器已在，`download.maybe_download` 直接返回，不 chmod、不下载、不建锁文件。
- **numpydantic**：`openpi.shared.normalize` 会 import numpydantic，而 numpydantic 1.8 每次 import 都改写 conda env 里的 `numpydantic/ndarray.pyi`（cappro 记过，`$ZW/cappro/PROGRESS.md` 第 51 行）。照 cappro 的做法在 `$PB/lib/pb_site/sitecustomize.py` 放一个替身 `numpydantic.meta`（复制，不 import cappro 的代码），放在 PYTHONPATH 第二项。
  - 加替身之前，本机 05:55 的两个进程（版本检查和第一次冒烟评测）各改写过一次这个文件（mtime 05:55:51，612 字节，和以前的大小相同；内容由 numpydantic 生成，每次相同）。
  - 加替身之后核对：source env.sh，import `openpi.shared.normalize` 和 numpydantic，文件 mtime 不变。

**写文件的默认路径**（`$PB/code` 提交 1e7f339）
- `contextflow/config.py`：新加 `PB_ROOT`（环境变量，默认 `$PB`），`TrainConfig.checkpoint_base_dir` 默认改成 `$PB/outputs/checkpoints`（原来是 `$CF/outputs/checkpoints`）。
- `contextflow/train.py`、`openpi_icl/train.py`：JAX 编译缓存原来写死 `~/.cache/jax`（= `/high_perf_store3/users/fuhu/.cache/jax`，只读目录），改成优先用 `$JAX_COMPILATION_CACHE_DIR`（cappro 的改法）。
- `contextflow/pipeline.py`、`report.py`、`summarize.py`：输出根目录（日志、检查点、评测、报告、pipeline 的 PROGRESS）改到 `PB_ROOT`。这三个是 contextflow_pi05 的旧驱动和报告脚本，本任务不用。
- `grep -rn "CF_ROOT\|contextflow_pi05\|expanduser"`（改完以后）：剩下的 `CF_ROOT` 都是读（`data/libero4`、`data/splits.json`、`data/norm_stats.json`、旧报告读 `$CF/outputs/eval` 和 `$CF/logs`）；`prep_data.py` 的 `--data_dir` 是必填参数，没有默认值（文档字符串里的例子是 `$CF_ROOT/data/libero4`，本任务不运行它）；`libero_icl`、`openpi_icl` 的默认输出用 `ICL_ROOT`，env.sh 里是 `$PB`；评测结果写 `--out_dir`（必填）。没有一处默认写进 `$CF`。

## M1 代码

### 4.1 b0 路径核对（`git diff 06bbdbc ce84a63 -- contextflow/{config,data,model,train,policy}.py`）

B0 用 06bbdbc 训练。到 ce84a63 这五个文件的改动：
- `config.py`：只加了配置（`cf_a_ema`、`cf_b_ema`、`b1_paper`、`cf_a2`、`cf_a2_full`、`cf_a2_demo_siglip`、`debug_cf_a2`）和 `_cf_paper()`；`b0`、`_B0_MODEL`、`TrainConfig` 的字段和默认值没变。
- `model.py`：新选项 `continuous_state`、`demo_siglip` 默认 False；`gemma_2b_mlp4096` 变体；`merge_pretrained` 对非 `demo_img/` 的参数 `src = k`，和原来相同；`embed_demo`、`_embed_actions` 的新分支只在这两个选项打开时走。`_embed_actions` 在 `continuous_state=False` 时返回的 tokens、mask、ar、时间嵌入和原来逐项相同。
- `data.py`：`CFTransform` 加 `continuous_state`（默认 False），False 时 `tokenize(prompt, state_n)` 和原来相同，输出字典的键也相同。
- `train.py`：`CFTransform` 多传一个 `continuous_state`（b0 是 False）；EMA 分支只在 `ema_decay` 不是 None 时走（b0 是 None）；加了 `--ema_decay` 参数，默认 None。
- `policy.py`：`CFTransform` 多传 `continuous_state`。
- 另外 `libero_icl/eval_libero.py` 加了第 10 步之后画面全黑就报错的检查，不改变正常试验。
- 结论：b0 的训练和推理路径没有变。第 4.2 节的"B0 不变"测试再逐位核对一次。

### `--instruction` 和评测脚本（`$PB/code` 提交 6934a19，`$PB/scripts/`）

- `libero_icl/eval_libero.py`：加 `--instruction true|butter|empty`，默认 `true`。
  - `true` 给任务自己的指令（和原来相同）；`butter` 给 `pick up the butter and place it in the basket`（libero_object 6，LeRobot `task_index` 27，`suite_map.json` 核对过）；`empty` 给空串，和 `--no_prompt 1` 一样。`--no_prompt 1` 和 `butter` 同时给就报错。
  - `task_XX.json` 新加 `instruction`：条件、发给策略的指令、策略实际分词的指令和次数（`ContextFlowPolicy.prompts_seen`）。
- `scripts/eval_cell.sh`：照 `$RL/scripts/eval_cell.sh` 的 b0h 那一行写。参数是模型、步数、指令、套件、任务号、GPU。结果写 `$PB/outputs/eval/<模型>/<步数>/<指令>/<suite>/task_XX.json`（加 `.layout.json`），日志写 `$PB/logs/eval/`。
- `scripts/run_cells.sh`：照 `$RL/scripts/run_cells.sh` 改。一个队列，按卡分配，已有结果的格子跳过，失败的格子最多重跑 2 次（`ATTEMPTS=3`）。
- 冒烟（05:56，GPU 0）：B0 第 29999 步，O2，`butter`，1 次，写到 `$PB/outputs/eval_smoke/`（日志 `logs/smoke/`）。`task_05.json` 里 `instruction = {condition: butter, prompt: "pick up the butter and place it in the basket", model_prompts: {同一句: 56}}`，`.layout.json` 有 `first_close`，代码版本 6934a19，`layout_eval` 是 `layout_m1`，纹理颜色空间 `{auto: 2, linear: 12}`。

### 协议复核（4.5）

- 05:57:17 启动（`logs/run_recheck.log`）：`b0h_recheck` = `--config b0 --checkpoint $CF/outputs/checkpoints/b0/run/29999`，S2（libero_spatial 8）在 GPU 0，O2（libero_object 5）在 GPU 1，每卡一个进程。
- 06:08:56 两格做完。`python3 scripts/recheck.py` 逐次对照 `$RL/outputs/eval/b0h/none/` 的同一格，结果在 `outputs/report/protocol_recheck.json`：
  - S2：14/50 对 14/50；O2：4/50 对 4/50。差 0 次（限度 8 次）。
  - 两格的 50 次试验全部逐次相同：成败、步数、第一次合夹爪的步数、合夹爪时末端的 xyz、离得最近的物体，100 对里没有一处不同。
  - b0h 是 t-20261129224425-xl5lq 上用 relayout 代码 f6ca429 跑的；这次是 p5wsv，`$PB/code` 6934a19，`--instruction true`。两边的配置、检查点、seed 7、replan 5、50 次、`layout_m1` 都相同。
  - 结论：协议复核通过，本机和我们的代码能逐位复现 b0h。
- 观察：评测时 GPU 6、7 上有约 0.5 GB 的显存占用，`nvidia-smi` 没有列出进程。这是评测进程的 EGL 渲染（`MUJOCO_EGL_DEVICE_ID` 按 EGL 设备号选卡，EGL 设备号和 CUDA 编号不一定对应）。b0h 和本任务书都规定两个变量相同，所以照旧；渲染自检已证明 8 个 EGL 设备画面相同。

### B0 的小检查（4.6）

- `scripts/cells.py b0_small` 列出 12 格：B0 第 10000、20000 步的 S1、S2、O1、O2（`true`），第 29999 步 O1、O2 的 `butter`、`empty`。
- 第一次在 06:12:18 启动，启动时 `$PB/code` 的工作区里有还没提交的 π0 改动（记下的代码版本是 `6934a19-dirty`）。为了让结果文件里的代码版本干净，06:19 停掉了这一轮（没有一格写出结果），输出和日志挪到 `outputs/eval_aborted/b0_dirty_6934a19/`、`logs/eval_aborted/`，不使用。
- 06:19:44 用干净的 c000691 重新启动（`logs/run_b0_small.log`），8 张卡、每卡最多 2 个进程。c000691 的 b0 路径和 ce84a63 逐位相同（下面的"B0 不变"测试）。以后评测进程运行期间不在 `$PB/code` 里留未提交的改动。
- 06:35:29 12 格做完。`python3 scripts/check_cells.py b0_small`（`outputs/report/cells_check_b0_small.json`）：12/12 通过（每格 50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置 b0、检查点路径和步数、指令条件、发给模型的指令、颜色修正、代码版本 c000691）。协议复核的两格（代码 6934a19）也通过同样的核对（`cells_check_recheck.json`）。
- 成功次数（/50）：

  | B0 检查点 | 指令 | S1 | S2 | O1 | O2 |
  |---|---|---|---|---|---|
  | 10000 | true | 8 | 12 | 0 | 25 |
  | 20000 | true | 5 | 9 | 0 | 7 |
  | 29999（b0h，已有） | true | 9 | 14 | 0 | 4 |
  | 29999 | butter | — | — | 0 | 13 |
  | 29999 | empty | — | — | 0 | 43 |

  `butter`、`empty` 格子的"成功"仍是原任务的判定（O1 牛奶进篮子，O2 番茄酱罐进篮子）。去向在 M4 的报告里统计。

### π0 路径（4.2）

做法：在 `ContextFlow` 里加 π0 分支（`$PB/code` 的 `contextflow/model.py`），不包 openpi 的 `pi0.Pi0`。
- `pi05=False` 时 `pi0.Pi0.__init__` 本身就建好 π0 的 `state_proj`、`action_time_mlp_in/out` 和不带 adaRMS 的 llm；`ContextFlow.__init__` 只放宽了 `assert config.pi05`（π0 只允许 `use_demo=False` 且 `continuous_state=True`），并且 `pi05=False` 时不再另建 `state_proj`。
- `_embed_actions`：π0 时把时间嵌入复制到每个动作 token，和动作 token 拼起来过 `action_time_mlp_in` → swish → `action_time_mlp_out`，第 4 个返回值（adaRMS 条件）是 None；状态 token 沿用 `continuous_state` 的代码（`state_proj(state)` 放在动作 token 前面，自成一段）。π0.5 分支的运算没有改动。
- 前缀照 B0：两个相机（openpi 的 π0 在 LIBERO 上多一个全零、mask 掉的右腕相机，被 mask 的 token 不影响别的 token，所以等价，测试里 openpi 那边带着这个相机比），图像增强照 B0（`_current_images`），loss 只算前 7 维。
- 提示词：`continuous_state=True` 时 `CFTransform` 本来就调用 `tokenize(prompt, None)`，即 π0 格式，不含状态；`max_token_len=48`。状态按 B0 的分位数归一化，补零到 32 维。
- 配置（`contextflow/config.py`）：`_PI0_MODEL = ContextFlowConfig(pi05=False, use_demo=False, action_expert_variant="gemma_300m", freeze_siglip=False, continuous_state=True, discrete_state_input=False, max_token_len=48)`；`PI0_BASE` 是本地路径 `/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params`（`maybe_download` 不经过；`restore_params` 直接读）。
  - `pc_b36`：B0 的配方（30k 步、batch 32、cosine 1000 / 2.5e-5 / 30k / 2.5e-6、AdamW、无 EMA、seed 42、`save_interval` 2000、`keep_period` 10000），text 划分。
  - `pc_b32`：同上，`split="official32"`。
  - 两个配置都读 `$PB/data/splits.json`（`TrainConfig` 新加字段 `splits_path`，默认仍是 `$CF/data/splits.json`，b0 不变），都用 `$CF/data/norm_stats.json`（36 个任务的统计量，不重算）。
  - `debug_pc`：π0 路径的 CPU 调试配置（dummy 尺寸）。
- 划分 `$PB/data/splits.json`（`scripts/make_splits.py`，核对结果 `outputs/report/splits_check.json`）：复制 `$CF/data/splits.json`，只加 `official32_train_task_indices`（text 划分去掉 1、5、10、17）。
  - 用 `ast` 读官方 `config_libero.py` 的 `LIBERO_UNSEEN_TASKS`（不 import），8 条指令对应 `task_index` 1、5、10、17、25、28、35、36；
  - 32 个任务的 LeRobot 指令和 40 个任务去掉这 8 条以后逐字相同；
  - 32 个任务 1350 条示范、223,060 帧；text 划分 1516 条、251,068 帧；全部 1693 条、273,465 帧。LeRobot `meta/episodes.jsonl` 和训练读的 `$CF/data/libero4` 两边计数相同，也和任务书第 0 节相同。

测试 `$PB/code/contextflow/tests/test_pi0_check.py`（CPU，`JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s ...`）：
- 等价（dummy 变体，float32，openpi `pi0.Pi0(Pi0Config(pi05=False))` 随机初始化，初始化为 0 的偏置、norm scale、SigLIP head 换成随机值，参数原样装进我们的模型；两边参数名和形状相同）：同样的输入、rng（噪声和时间）下，速度 v_t 最大差 1.7e-6，前 7 维 loss 1.4e-6，32 维 loss（`loss_dims=32`）1.2e-6，`sample_actions`（10 步）7.2e-7，都 < 1e-5。另外核对了改状态、改图像、改指令都会改变输出（不是平凡相等）。
- 注意力：后缀是 [状态 token, 50 个动作 token]；前缀看不到后缀，状态 token 看不到动作，动作看得到前缀、状态和彼此；后缀 token 和 openpi `embed_suffix` 的相同。
- 分词：40 个任务的指令（训练数据 `libero4` 里的、LIBERO `task.language` 和 LeRobot `tasks.jsonl` 三者逐字相同），加上 `butter` 和空指令，`pc_b36` 的 `CFTransform` 给出的 token 和 mask 和 openpi π0 的 `TokenizePrompt(PaligemmaTokenizer(48))` 相同；有效 token 2–21 个，没有截断。
- 配置：`pc_b36`、`pc_b32` 和 `b0` 的训练字段相同，模型配置只差 `pi05`、`continuous_state`、`discrete_state_input`、`max_token_len` 四项；`pc_b36` 的任务和 b0 相同，`pc_b32` 是 32 个；统计量目录相同。
- 官方 fork（可选，已做）：同样的参数和输入存成 npz，另起一个进程用 `$CO/tools/fallback_env/bin/python`、`PYTHONPATH=$CO/code_official/src`（再加 `$PB/lib/pb_site`），跑官方 `pi0.Pi0` 的 `sample_actions`：两边 50 个参数数组名字、形状相同，输出最大差 9.5e-7。进程用 `PYTHONDONTWRITEBYTECODE=1`、缓存在 `$PB/.cache`。
- 推理输入：用替身模型截下策略发给模型的观测。`pc_b36`、`pc_b32` 各取 3 个训练帧，`ContextFlowPolicy.infer` 构造的图像、token、mask、连续状态和训练数据 `CFDataset` 同一帧的样本逐位相同；b0 的策略输入和 ce84a63 的策略逐位相同。
- 训练和加载：`debug_pc` 跑 3 步训练（loss 2.48 → 1.51 → 1.87），存检查点，`ContextFlowPolicy` 加载后对真实训练帧给出有限的 (5, 7) 动作。
- B0 不变：把 ce84a63 的 `model.py`、`data.py`、`config.py`、`policy.py` 当作另一组模块载入，和现在的代码比：b0 配置除 `checkpoint_base_dir`（输出路径）以外逐字段相同，任务列表相同；数据集 4 个样本逐位相同；真实尺寸 b0 模型参数树相同，同样参数下带图像增强的 loss 和 `sample_actions` 逐位相同。
- 加载 pi0_base（真实权重，CPU，36 s）：pi0_base 有 50 个数组、3.238B 个参数；`pc_b36` 模型的 50 个数组名字、形状和它完全相同（两边都没有多出的）；用训练的 `train.init_train_state` 初始化以后，50 个数组（float32）全部等于 pi0_base 的值，0 个不同。即 pi0_base 的参数全部用上，没有随机初始化的参数。

### 真实权重上的等价复核（4.4 第 0 步核对的前半部分，CPU，12-05 06:30–06:42）

`scripts/step0_check.py`（结果 `outputs/report/step0_check.json`，日志 `logs/step0_check.log`）：
- pi0_base 按训练的做法（`merge_pretrained` 进新建的模型）装进 `pc_b36` 的 π0 路径，另装进 openpi 的 `pi0.Pi0(Pi0Config(pi05=False))`，两边 float32；
- 数据是 `pc_b36` 训练第 0 步那一批（`CFDataLoader`，同样的数据集、batch 32、shuffle seed 42、16 个 worker 的第一批）；同一个 rng；
- 前 7 维 loss（不做增强）：我们 0.387385398，openpi 0.387385398，逐元素最大差 3.8e-6；速度 v_t 最大差 6.2e-6（v_t 最大绝对值 5.93）。通过（< 1e-5）。
- `sample_actions`（10 步）：和 openpi 的 LIBERO π0 输入（第三个相机全零、mask 掉）比，最大差 5.7e-5（输出最大绝对值 3.39），超过 1e-5。
  - 查原因：把同一个 openpi 模型改成只给两个相机（`preprocess_observation` 只取 base 和左腕，也就是和我们完全相同的 token 序列）再跑一次，它和我们的 loss、v_t、`sample_actions` 三项都**逐位相同**（差 0.0）。
  - openpi 自己三个相机对两个相机的 `sample_actions` 差也正好是 5.668e-5（32 维 loss 差 9.5e-7）。
  - 所以 5.7e-5 是 openpi 模型里多一个被 mask 的相机造成的 float32 舍入差（被 mask 的 token 不参与注意力，但改变了归约的长度），不是两份代码算的东西不同。dummy 尺寸下（第 4.2 节测试）这个差是 7e-7。
  - 记下，不算等价测试失败，不停下来问。
- 带训练图像增强、第 0 步 rng 的 loss（CPU float32）是 0.3651；训练日志第 0 步（GPU bf16，下面的测速）是 0.3682。

### 测速（12-05 06:36–06:47）

- `scripts/train.sh pc_b36 0,1,2,3 speed --num_train_steps 200` 和 `train.sh pc_b32 4,5,6,7 speed --num_train_steps 200` 同时跑（日志 `logs/speed_pc_b36.log`、`logs/speed_pc_b32.log`，显存采样 `logs/speed_gpu.csv`）。
  - 数据集：B36 1516 条、251,068 帧、36 个任务；B32 1350 条、223,060 帧、32 个任务（训练日志第 80 行）。
  - 速度：两个都是 1.7 s/步（tqdm 中位数；第 8 步 06:41:01 到第 200 步 06:46:41，192 步 340 s，1.77 s/步）。启动（第一批数据约 100 s、初始化、编译）约 4.5 分钟。
  - 显存：每张卡峰值 35,121 MiB（环境里 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，见下）。
  - loss（每 50 步的平均）：B36 0.368 → 0.309 → 0.200 → 0.157；B32 0.411 → 0.311 → 0.196 → 0.157（第 0、50、100、150 步）。B0 的第 0 步是 0.316。
  - 第 199 步的检查点每个 29 GB。
- 预计：30k 步 × 1.77 s ≈ 14.8 小时，加 15 次存检查点，约 15 小时，两个同时跑。不到 36 小时，不用改成先后跑。
- 环境里有两个从 `/root/.bashrc` 继承的变量：`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`。contextflow_pi05 的 B0 也是这样（它的流水线显式设了 `PREALLOCATE=false`；`$CF/PROGRESS.md` 记过 autotune 开关速度相同）。照旧，不改。
- 冒烟（06:48，`logs/smoke/`）：用第 199 步的检查点，`eval_cell.sh b36_speed 199 true libero_object 5`（O2）和 `b32_speed 199 butter libero_object 7`（O1）各 2 次。`--policy contextflow --config pc_b36 / pc_b32` 能加载检查点，结果文件、`.layout.json`、录像都写出来了，`instruction.model_prompts` 是设定的指令，代码版本 c000691，颜色修正和 b0h 相同。
- 测速的两个检查点用完删掉了（`outputs/checkpoints/pc_b3{6,2}/speed`，共 58 GB）。

### tag

- 12-05 06:49 在 c000691 上打 tag `pc_b_m1`（`git -C $PB/code tag -a pc_b_m1`）。训练和后面的评测都用这个提交。
- 06:50 起，用 tag 上的代码在 CPU 上把 `contextflow/tests/` 整个再跑一遍（原有的 `test_contextflow.py` 13 项加 `test_pi0_check.py` 9 项），日志 `outputs/report/pi0_path_tests.log`：**22 passed**（600 s）。第 4.2 节的测试全部通过。

### M1 验收

- `--instruction` 和评测脚本：做完，冒烟通过；协议复核 S2、O2 两格逐次相同（差 0 次）；第 4.6 节 B0 的小检查 12 格做完并通过核对。
- π0 路径、`pc_b36`、`pc_b32` 和测试：第 4.2 节的等价、分词、加载 pi0_base、B0 不变、推理五项都通过，可选的官方 fork 对照也做了（差 9.5e-7）。
- 测速：1.7 s/步，两个同时跑约 15 小时。
- tag `pc_b_m1`（c000691）。

### 只读目录核对（12-05 07:01）

`find -newermt "2026-12-04 16:28"`（本会话开始的时间）：
- `layout_test`、`cf_official/code_official`、`cf_official/tools`、`embodied_icl`、`icl/openpi`、`icl/.cache`、`icl/libero_config`、`~/.cache/openpi`（pi0_base）、`shared/libero`、`shared/models/pi05_base`：没有新文件、没有改动。
- `relayout`：`outputs/eval_l90/`、`outputs/report/` 在 12-05 01:14–06:21 有新文件，`.layout.json` 里的主机是 t-20261129224425-xl5lq（relayout 自己的会话），不是本机。
- `contextflow_pi05`：12-04 19:06–19:30 改了 `outputs/report/REPORT.md` 和 `code/` 工作区里三个文件（`contextflow/pipeline.py`、`contextflow/report.py`、`libero_icl/eval_libero.py`，加 `--policy_seed` 等，没有提交，HEAD 仍是 ce84a63）。那段时间本会话处于中断中，本机没有进程在跑，不是本会话写的。`$PB/code` 是 16:30 从提交 ce84a63 克隆的，不含这些改动。

## M2 训练

- 12-05 06:50:02 启动 `scripts/m2_m3.sh`（日志 `logs/m2_m3.log`）：B36（`pc_b36`）在 GPU 0–3，30 s 后 B32（`pc_b32`）在 GPU 4–7，`exp_name=run`，`--fsdp_devices 4`，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`，`--resume`；训练没到第 29999 步就退出的，最多再起两次；两个都到第 29999 步以后自动开始 M3 的评测。训练日志 `logs/train_pc_b36.log`、`logs/train_pc_b32.log`。
- 同时启动 `scripts/train_monitor.py --loop 300 --stop_on_nan`：每 5 分钟解析训练日志，写 `logs/train_monitor.json`（每 1000 步的平均 loss、最近的 s/步、预计剩余时间、已有的检查点）；loss 或梯度范数出现 NaN/inf 就停掉对应的训练并写 `logs/ALERT_<配置>_nan`（任务书第 9 节：停下来问）。

- 07:02 启动 `scripts/after_m2.sh 3378535`（日志 `logs/after_m2.log`）：等 `m2_m3.sh` 退出以后跑 `check_cells.py m3` 和 `make_report_b.py`，然后每 30 分钟查一次 `$PC/A/outputs/DONE_A.json`，出现且一个间隔内没变就用 `make_report.py` 写合并报告。它不占 GPU（报告脚本 `JAX_PLATFORMS=cpu`）。07:03 改了它的一行（报告脚本只用 CPU）后重启。
- 两次操作失误，记下：`pkill -f` / `pgrep -f` 的模式也匹配到了执行它的那个 shell 自己的命令行，06:47 停显存采样时、07:03 重启 `after_m2.sh` 时各杀掉了一次自己的 shell（两次都只影响那条命令和刚启动的等待脚本，训练没受影响，随后照原样重新启动）。以后用 PID 或带 `^` 的模式。
- 07:04 `du -sh`：`$PC/A` 59 GB，`$PC/B` 13 GB。

- 第一个检查点（第 2000 步，07:5x）：两个都有 `params`、`train_state`、`assets/libero4/norm_stats.json`，各 29 GB；`norm_stats.json` 和 B0 检查点里的那份逐字节相同（数值等于 `$CF/data/norm_stats.json`）；训练日志里没有 orbax 的 "Removing existing directory"、`FileExistsError` 或 Traceback（A 记过的 orbax 异步建目录问题在我们的代码路径上没有出现）。

- **M2 做完**：B32 12-05 21:15:17 退出（rc 0，06:50:32 起，14.4 小时），B36 21:19:09 退出（rc 0，06:50:02 起，14.5 小时），都是第一次启动就跑完，没有重启。
  - 第 10000、20000、29999 步的检查点都在（每个有 `params`、`train_state`、`assets/libero4/norm_stats.json`；每个模型三个共 87 GB），中间的 2000 步检查点按 `keep_period` 删掉了。
  - 最后 1000 步的平均 loss：B36 0.0301，B32 0.0273；第 29950 步的记录 B36 0.0281、B32 0.0250。整个过程中没有 NaN，没有发散标记，日志里没有 orbax 错误或 Traceback。
  - 第 0 步核对：B36 第 0 步 loss 0.3682（GPU bf16，和测速那次相同），真实权重上和 openpi π0 的等价复核见 M1 一节（`outputs/report/step0_check.json`）。
- 21:19:09 `m2_m3.sh` 开始 M3：40 格（`scripts/cells.py m3`），8 张卡、每卡 3 个进程（`logs/run_m3.log`）。

### loss（每 1000 步，`scripts/progress_loss.py` 按 `logs/train_monitor.json` 更新下面这张表）

<!-- loss table start -->

（`logs/train_monitor.json`，2026-12-05 21:23:35 UTC；每格是该 1000 步里每 50 步一次的 loss 记录的平均，括号里是梯度范数）

| 步 | pc_b36 | pc_b32 |
|---|---|---|
| 0-999 | 0.1533（2.067） | 0.1548（1.902） |
| 1000-1999 | 0.1141（0.994） | 0.1143（0.976） |
| 2000-2999 | 0.1056（0.885） | 0.1054（0.870） |
| 3000-3999 | 0.1003（0.820） | 0.1009（0.834） |
| 4000-4999 | 0.0964（0.796） | 0.0973（0.795） |
| 5000-5999 | 0.0946（0.771） | 0.0944（0.764） |
| 6000-6999 | 0.0913（0.738） | 0.0912（0.737） |
| 7000-7999 | 0.0891（0.720） | 0.0881（0.711） |
| 8000-8999 | 0.0855（0.685） | 0.0855（0.678） |
| 9000-9999 | 0.0825（0.660） | 0.0818（0.668） |
| 10000-10999 | 0.0791（0.647） | 0.0781（0.632） |
| 11000-11999 | 0.0759（0.615） | 0.0749（0.621） |
| 12000-12999 | 0.0727（0.595） | 0.0716（0.602） |
| 13000-13999 | 0.0701（0.586） | 0.0686（0.584） |
| 14000-14999 | 0.0666（0.559） | 0.0635（0.549） |
| 15000-15999 | 0.0637（0.548） | 0.0609（0.530） |
| 16000-16999 | 0.0589（0.530） | 0.0571（0.525） |
| 17000-17999 | 0.0553（0.499） | 0.0535（0.502） |
| 18000-18999 | 0.0529（0.487） | 0.0509（0.481） |
| 19000-19999 | 0.0501（0.466） | 0.0484（0.462） |
| 20000-20999 | 0.0475（0.452） | 0.0456（0.454） |
| 21000-21999 | 0.0445（0.447） | 0.0409（0.425） |
| 22000-22999 | 0.0424（0.429） | 0.0390（0.404） |
| 23000-23999 | 0.0391（0.412） | 0.0368（0.399） |
| 24000-24999 | 0.0364（0.401） | 0.0351（0.396） |
| 25000-25999 | 0.0348（0.390） | 0.0330（0.384） |
| 26000-26999 | 0.0339（0.389） | 0.0319（0.375） |
| 27000-27999 | 0.0316（0.380） | 0.0301（0.371） |
| 28000-28999 | 0.0310（0.381） | 0.0282（0.364） |
| 29000-29999 | 0.0301（0.380） | 0.0273（0.366） |

- pc_b36：最后记录第 29950 步，最近中位 1.7 s/步，预计还要 0.02 小时，检查点 [10000, 20000, 29999]，NaN False，发散标记 False
- pc_b32：最后记录第 29950 步，最近中位 1.7 s/步，预计还要 0.02 小时，检查点 [10000, 20000, 29999]，NaN False，发散标记 False

<!-- loss table end -->

## M3 评测（12-05 21:19–21:50）

- 21:50:25 40 格全部做完（`logs/run_m3.log`），没有失败、没有重跑。`after_m2.sh` 随即跑了 `check_cells.py m3`：**40/40 格通过**（`outputs/report/cells_check_m3.json`：50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置 `pc_b36`/`pc_b32` 和对应步数的检查点、指令条件和实际发给模型的指令、颜色修正、代码版本 `pc_b_m1`）。
- 加上 M1 的 B0 小检查 12 格（600 次）和协议复核 2 格（100 次），第 5 节 B 的格子齐了：B 合计 2600 次，另加协议复核 100 次。
- 留出任务，`true`（/50）：

  | 模型 | 检查点 | S1 | S2 | O1 | O2 | Object |
  |---|---|---|---|---|---|---|
  | B36 | 10000 | 35 | 2 | 0 | 6 | 6 |
  | B36 | 20000 | 26 | 0 | 7 | 13 | 20 |
  | B36 | 29999 | 7 | 1 | 2 | 3 | 5 |
  | B32 | 10000 | 41 | 0 | 14 | 26 | 40 |
  | B32 | 20000 | 27 | 7 | 30 | 35 | 65 |
  | B32 | 29999 | 28 | 8 | 11 | 36 | 47 |

- 训练门槛（第 29999 步，TS1 + TS2 + TO1 + TO2）：B36 186/200，B32 189/200，B0 191/200，都过了 140。
- 换指令（第 29999 步，O1 / O2 原任务成功次数）：B36 butter 29 / 0，empty 2 / 31；B32 butter 38 / 0，empty 3 / 2。

## M4 报告（12-05 21:51–22:10）

- `after_m2.sh` 21:51:53 用 `scripts/make_report_b.py` 写出 `outputs/report/REPORT_B.md`（60 格），之后又给脚本加了 B0 小检查一节、测速和 B 侧结论两句，重新生成。数字都由脚本读结果文件算出，汇总在 `outputs/report/numbers_b.json`，图在 `outputs/report/figures/`。
- B 这一侧（第 6 节的规则，Object 100 对）：B36 对 B0 没有明显差别（5 对 4，p = 1）；B32 对 B36 高于（47 对 5，p = 3.1e-11）。
- 去向（第 29999 步）：三个模型在 O1、O2 上都不满足“按物体名找目标”（`butter` 时离黄油最近的比例都是 0%，B36、B32 给 `butter` 时 50/50 次去牛奶），也都不满足“不看物体名”；照实写在报告第 6 节。

- 只读目录再查一次（12-05 22:03，`find -newermt "2026-12-05 07:01"`）：`contextflow_pi05`、`layout_test`、`cf_official/code_official`、`cf_official/tools`、`embodied_icl`、`icl/openpi`、`icl/.cache`、`icl/libero_config`、`~/.cache/openpi`、`shared/libero`、`shared/models/pi05_base` 都是 0 个。
- conda env 里的 `numpydantic/ndarray.pyi` 在 12-05 18:09:42 又被改写过一次。那时本机只有两个训练进程（06:50 启动，import 早已做完，且有 `pb_site` 替身）、它们 fork 出的数据 worker（不重新 import）和不 import openpi 的监控脚本；别的机器也用这个共享的 conda env，所以不是本会话写的。

## M5 合并报告

- `after_m2.sh` 每 30 分钟查一次 `$PC/A/outputs/DONE_A.json`（21:52 第一次查：还没有）。A 的 PROGRESS（12-05 10:02）记的是 2.57 s/步、预计 19.3 小时训练完，之后还有 A 的 M3。
- A 的 `DONE_A.json` 在 12-06 06:36:54 写出（r5hcz，`pa_version` pc_a_m1-5-g149cd9c，40 格加官方客户端 2 个套件，`checks_all_ok: true`，每格 `check_ok: true`）。06:38 本机看到，06:39 手动跑 `make_report_b.py` 和 `make_report.py`，写出 `$PC/report/REPORT.md`、`REPORT_inline.md`（3 张图内嵌 base64）、`numbers.json`、`figures/`（`success.png`、`checkpoints.png`、`nearest.png`）。
  - 读 A 的格子时核对：每格文件里的成功次数等于 `DONE_A.json` 的 `num_success`，50 次；A 的 Object、A40 对 A32 的比较、官方客户端的数和 A 自己的 REPORT_A.md 相同（A32 Object 38/100，A40 99/100，+61、61/0、p = 8.7e-19，官方客户端 Object 34/100）。
  - 合并报告脚本在 mock 数据上测过；生成前检查 6 节和 7 个问题都在（第一次在 mock 上发现一个变量覆盖把 REPORT.md 写空了，已修，见提交 b332054）。
- 总表（第 29999 步，`true`，Object / 100；训练门槛 / 200）：论文 63；B0 4（191）；A32 38（192）；A40 99（192）；B36 5（186）；B32 47（189）。所有模型都过了训练门槛。
- 第 6 节的判定（Object 100 对）：
  - 问题 2 B36 对 B0：差 +1，p = 1，没有明显差别；
  - 问题 3 A32 对 B32：差 -9，p = 0.2，没有明显差别；
  - 问题 4 B32 对 B36：差 +42，p = 3.1e-11，高于；
  - 问题 5 A40 对 A32：差 +61，p = 8.7e-19，高于；A40 对论文：高于论文；
  - 问题 1 A32 对论文：低于论文（Wilson [29%, 48%]）。
  - 问题 7：第 4 行成立，“只用训练任务时，论文 π0 的数复现不了，底座和代码也都不是原因”；第五行也成立（B32 高于 B36），“训练任务的选择有影响”。
  - 问题 6：5 个模型在 O1、O2 上都是“其他”；给 `butter` 时 4 个 π0 在 O1、O2 上 46–50/50 次第一次合夹爪离牛奶最近，离黄油最近 0 次（B0 32/100 次离黄油最近）。
- 06:40–06:43 又改了几处报告文字（问题 1 附上官方客户端的 Object 34/100 和论文的比较，问题 6 加上 butter / empty 下最常去的物体和离黄油最近的次数，图例位置，局限一条的措辞），数字不变。
- 07:22:08 `after_m2.sh` 第二次看到 `DONE_A.json` 没变（mtime 06:36:54），用同样的脚本重新生成了 REPORT_B.md 和合并报告，然后退出。最终版：`$PC/report/REPORT.md`（7 个问题都答了），`REPORT_inline.md`（3 张 PNG 内嵌），`numbers.json`（100 个格子，每格带文件路径），`figures/`。
- **M5 做完。** 第 8 节 B 的五个里程碑都已完成；本会话没有遇到第 9 节需要停下来问的情况（GPU 空闲、渲染一致、没有改官方代码或写只读目录、等价测试通过、pi0_base 全部加载、协议复核差 0 次、loss 没有 NaN 或发散、测速预计 15 小时、所有模型过训练门槛、`$PC` 最多 448 GB）。
