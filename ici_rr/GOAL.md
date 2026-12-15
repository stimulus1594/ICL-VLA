# 任务书：R3 每次查询都重新检索，成功率能不能回升（7qgg5）

本机：`t-20261203164853-7qgg5`（下称 7qgg5）。本任务只在本机的 GPU 上跑，不碰 r5hcz。
写于 2026-12-09（UTC）。第 1 节的背景都已核实，出处写在每条后面。

`rr` = re-retrieval（重新检索）。

## 0. 要回答的问题

ICI-VLA 的 R3 在闭环 val 上只有 3/40，而不看示范的 R1 是 19/40。检索报告（第 1.2 节）发现：训练时每一帧都单独检索，示范和当前阶段对齐；测试时只在少数时刻检索，其余查询沿用旧示范，示范大多落后于当前阶段。本任务用同一个 R3 检查点、不训练，直接检验这个解释。

- **Q1（主问题）**：真值规划器下，每次查询都重新检索，R3 的成功率能不能回升？（`a` 对 `a0`）
- **Q2**：VLM 规划器下，每次查询都重新检索，能不能回升？（`b` 对 `b0`）
- **Q3**：每次都检索以后，R3 能不能接近不看示范的 R1？（`a` 对 `r1`，`b` 对 `r1`）
- **Q4**：任务书规则给的阈值 0.906（M4 原定的设置）比 0.65 好多少？和每次都检索比呢？（`c` 对 `b0`，`c` 对 `b`）
- **Q5**：同样每次都检索，VLM 规划器比真值规划器差多少？（`b` 对 `a`）

各组的定义见第 3.2 节。每个问题都按第 5.4 节事先定好的规则回答。本任务只做诊断，不改 M4 的任何设置；要不要改由我决定。

## 1. 已核实的背景

### 1.1 现象

闭环 val 用 8 个训练任务（`task_index` 0、1、10、11、20、21、30、31，即 libero_10 4 / 6、goal 8 / 9、object 9 / 4、spatial 6 / 4），每个任务跑初始状态 40–44，共 40 次。每次查询执行 25 步，seed 7，渲染 `colorspace_linear`，库是 `train`。

| 运行 | 规划器 | 阈值 | 每次执行 | 成功 | 结果目录（都在 `$IV0/outputs/` 下） |
|---|---|---|---|---|---|
| R1 val | 无 | — | 25 | 19/40 | `val/r1/none/none/` |
| R3 val | VLM（Qwen3-VL-8B） | 0.65 | 25 | 3/40 | `val/r3/train/vlm/` |
| R3 诊断 | 真值 | 0.65 | 25 | 3/40 | `diag/gt_r25/r3/train/gt/` |
| R3 诊断 | 真值 | 0.65 | 8 | 0/40 | `diag/gt_r8/r3/train/gt/` |

- R1 和 R3 val 按初始状态配对：R1 多成功 16 次，R3 多成功 0 次，两者都成功 3 次，精确 McNemar p = 3.1e-5。
- R3 val 共 528 次查询，置信度最低 0.810，中位数 0.9062889431437331，没有一次低于 0.65（`$IV0/outputs/m3/val_r3.json`）。
- 两次 R3 val 用的都是 8 卡、每卡 1 个客户端、端口 8400–8407，cell k 是 GPU k 上新服务端跑的第一个 cell（`$IV0/logs/val_r3/queue_status.json`、`val_r1/`）。
- 真值诊断的跑法不同：只用 GPU 0–3（和 R1 训练共用），每卡 2 个客户端，端口 8600–8603（`$IV0/logs/diag_r3/`、`PROGRESS.md`）。

### 1.2 检索报告的发现

出处：`$ZW/reports/ici_retrieval_20261209/REPORT.md`（只读），数字都在同目录的 `numbers.json`。

- **训练时每一帧单独检索。** 146,036 个训练查询里，示范的起始帧和查询帧相差的中位数是 0 帧，83.2% 相差不到 25 帧。
- **R3 val 很少重新检索。** 528 次查询只检索了 85 次（16.1%）：40 次是第一次查询，45 次是 T_sub 变了，0 次因为置信度。其余 83.9% 的查询沿用旧示范。
- **示范大多落后。** 全部查询里，落后（当前步数减去示范起始帧）的中位数是 100 帧，相差不到 25 帧的只有 12.8%。真值规划器的诊断里这个比例是 9.8%。
- **置信度看不出示范过时。** 3 段示范都对齐时，置信度中位数 0.911；都落后 100 帧以上时 0.907（AUC 0.487，p = 0.76）。
- **VLM 规划器换段太早。** 40 次试验里 39 次换过段。其中 25 次第一次换段时夹爪还没合过；16 次策略正好在换段那一步第一次合夹爪。

### 1.3 代码

- **版本。** `$IV0` 是一个 git 仓库，HEAD 是 `9374de0`（`iv_m1-5-g9374de0`），工作区干净。R3 val 服务端记的版本是 `iv_m1-3-g238be60`。`git diff --stat 238be60 9374de0` 只有 `scripts/offline_fit.py` 和 `scripts/val_summary.py`，`iv/` 没有变。
- **重新检索的触发条件**（`iv/server.py` 的 `ainfer`）：
  - 第一次查询（`s.demos is None`）；
  - T_sub 变了；
  - `s.last_conf is not None and s.last_conf < thr`。
  阈值来自服务端的 `--threshold`（或 `--model_threshold name=value`），代码里没有限制范围。置信度是概率的平均，不会超过 1，所以阈值设成 1.01 时，第一次以外的每次查询都会以 `confidence` 为原因重新检索，不用改代码。T_sub 变的那一次，原因里同时有 `t_sub` 和 `confidence`。
- **val 的启动命令**（`scripts/m3_chain.sh` 的 `val()`）：`python3 scripts/run_queue.py --cells <cells> --gpus 0,1,2,3,4,5,6,7 --slots 1 --tag val_<m> --policy <m>=outputs/policy/<m>/step_4000 [--encoder outputs/retriever/round_1] --threshold 0.65 --base_port 8400`。
  - R1 不加 `--encoder`。
  - 其余用默认值：`--policy_util 0.14 --planner_util 0.24 --max_num_seqs 4`。
  - cell 的格式见 `scripts/make_cells.py` 的 `cell()`：`{model, library, planner, suite, task_id, task_index, init_offset, num_trials, replan_steps, out_dir}`。
  - 真值规划器的 cell 只把 `planner` 换成 `gt`，客户端不需要别的参数（`$IV0/outputs/diag/cells.json`）。
- **`run_queue.py` 的行为**（只列和本任务有关的）：
  - 启动时把第 k 个待跑的 cell 发给第 k 张卡。
  - `out_dir` 里已经有 `task_XX.json` 的 cell 算作已完成，直接跳过。
  - 判断服务端就绪的办法，是在追加写的日志里找 "serving on"。所以同一个 `--tag` 再用一次，会读到旧日志里的那一行。
  - 出错退出（`SystemExit`）时不会停掉已经起来的服务端。服务端各在自己的进程组里。
  - 客户端只核对模型名，不核对阈值。
  - vLLM 开着前缀缓存（`iv/server.py`）。所以一个 cell 是不是新服务端跑的第一个，可能影响数值。
- **写死的路径。** 下面这些文件把 `/high_perf_store3/users/fuhu/zero-wam/ici_vla` 写成了常量：
  - `scripts/run_queue.py`：`IV = ...`；服务端和客户端都 `source $IV/env.sh` 或 `env_client.sh` 并 `cd $IV`；日志写 `$IV/logs/<tag>`。
  - `env.sh`、`env_client.sh`：`export IV=$ZW_ROOT/ici_vla`。这两个文件还会 `mkdir -p $IV/.cache/...`。
  - 另有 `val_summary.py`、`check_cells.py`、`freeze.py`、`make_cells.py`、`make_report.py`、`throughput.py`、`m3_chain.sh`、`m4.sh`、`proc_files_check.sh`、`train.sh`，本任务不用它们。
  - `iv/consts.py` 从环境变量 `IV` 取根目录（默认 `$ZW/ici_vla`）。`DATA`、`MODELS`、`OUTPUTS` 都在它下面。运行时只读 `data/` 下的文件，包括 `text_lengths.json`。
- **运行时写什么文件。** 服务端在运行时没有写文件的代码（`np.save`、`json.dump`、写模式的 `open` 都没有）。客户端只写 `--out_dir`：`task_XX.json`、`task_XX.layout.json`、`.claim`、`videos/`。
- **客户端还只读地加载两样东西**：`$ZW/cf_official` 里 openpi 的 websocket 客户端代码（`iv/client.py` 的 `CO`），以及 `iv/consts.py` 里的常量 `CF_SPLITS`（`$ZW/contextflow_pi05/data/splits.json`）。
- **`task_XX.json` 的 `args`** 里记了：`host_name`、`out_dir`、`model`、`library`、`planner`、`iv_version`、`server_iv_version`，以及 `server.thresholds`、`server.checkpoints`、`server.names_sha256`、`server.stats_sha256`。
- **视频**只存每个 cell 的第 0 次试验（`clones/pb_code/libero_icl/eval_libero.py`：`if trial == 0 and args.video`）。第 k 帧是第 k 步交给策略的顶部画面。
- **克隆的提交号**（`$IV0/clones/`）：
  - `pb_code` 是 `35227afade0327b0881dbdbb46bff2fe26c3c1da`（分支 `ici_vla`）；
  - `layout_lib` 是 `5d22a59d36930b696377c75496705edb6e49cf4c`（`layout_m1`）；
  - `pa` 和 `third_party` 评测都不导入（`iv/client.py`、`iv/eval_main.py` 只是从 `pa` 复制过代码），`env_client.sh` 的 `PYTHONPATH` 里也没有它们。
- **`git ls-files` 里有** `libero_config/config.yaml`（5 个路径都在新 shared 目录 `$SH` 下）和 `lib/iv_site/sitecustomize.py`，克隆后就有。`.gitignore` 里写的是 `data/`、`models/`、`envs/` 这种带斜杠的形式，只匹配目录，不匹配同名的软链接。

### 1.4 机器和环境

- 7qgg5 和 r5hcz 的硬件相同：8 张 NVIDIA H20，每张 97,871 MiB，驱动 535.261.03，CPU Intel Xeon Platinum 8457C 180 核，内存 1,882 GB，Ubuntu 20.04.5（`$ZW/vlm_critic/B/PROGRESS.md` 和 `$IV0/PROGRESS.md` 的 M0）。7qgg5 上的 vlm_critic 在 12-08 09:21 做完，当时 `nvidia-smi` 显示 8 张卡都是 3 MiB、0%。
- 服务端环境 `$IV0/envs/vlm`：vllm 0.19.1、torch 2.10.0（CUDA 12.8）、transformers 5.5.4、flashinfer 0.6.6、triton 3.6.0。vlm_critic B 在 7qgg5 上用同一组版本跑通过。客户端用 `$ZW/conda_envs/openpi`。vLLM 会把引擎进程改名为 `VLLM::EngineCore`，按命令行找不到它们。
- **渲染自检**：r5hcz 的 M0 跑的是 `contextflow.render_check`。8 张 H20 上，每张都是 `top_sum` 17989059、`wrist_sum` 18617173，`all GPUs rendered identical frames: True`（`$IV0/PROGRESS.md` M0）。本任务的命令见第 7 节 M0。这个脚本不会自己建 `--out` 所在的目录。
- **用时**：
  - R3 val 每个 cell（5 次试验）200–415 秒，中位数 235 秒；R1 val 125–295 秒，中位数 190 秒（`$IV0/logs/val_r3/queue_status.json`、`val_r1/`）。
  - 8 个服务端同时启动时，库的 3,613 段编码约 586 秒（`$IV0/logs/val_r3/server_gpu0.log`）。

### 1.5 输入文件（全部只读）

| 内容 | 路径 |
|---|---|
| R3 检查点 | `$IV0/outputs/policy/r3/step_4000/`（`model.safetensors` 9,653,631,848 字节） |
| R1 检查点 | `$IV0/outputs/policy/r1/step_4000/`（同上大小） |
| RD-Encoder | `$IV0/outputs/retriever/round_1/` |
| VLM 规划器 | `$IV0/models/Qwen3-VL-8B-Instruct/`（服务端默认 `MODELS/Qwen3-VL-8B-Instruct`） |
| 库、帧、子任务、统计量 | `$IV0/data/` |
| 对照用的 r5hcz 结果 | 第 1.1 节表里的四个目录 |

## 2. 路径和环境

- `$ZW` = `/high_perf_store3/users/fuhu/zero-wam`
- `$IV0` = `$ZW/ici_vla`：r5hcz 会话的目录，**只读**。那边还在训练 R2。
- `$RR` = `$ZW/ici_rr`：本任务的目录，**只写这里**。
- `$RC` = `$RR/code`：代码克隆。
- `$SH` = `/high_perf_store3/evad-autolabeling/fuhu/shared`：只读。
- 旧目录 `/high_perf_store3/users/fuhu/shared` 不能用。`~/.cache/huggingface/lerobot/*` 也不能用，那些是指向旧目录的软链接。

**碰 `$IV0` 时的规矩**（这些操作稍不注意就会写进 `$IV0`）：

- 不 `source` `$IV0/env.sh` 或 `$IV0/env_client.sh`。它们会在 `$IV0/.cache` 下建目录。
- 对 `$IV0` 和它下面的克隆，只用 `git --no-optional-locks`（或设 `GIT_OPTIONAL_LOCKS=0`）。不要在那里跑 checkout、commit 之类会写的命令。
- 克隆用 `--no-hardlinks`。克隆完把推送地址禁掉：`git remote set-url --push origin DISABLED_no_push`。三个克隆都要这样做。
- 版本用 `importlib.metadata` 查，不跑 uv 或 pip。

**搭建步骤**（M0）：

1. 克隆：`GIT_OPTIONAL_LOCKS=0 git clone --no-hardlinks $IV0 $RC && git -C $RC checkout -b rr 9374de0`，然后禁推送。
2. 一个提交里只改路径：
   - `env.sh`、`env_client.sh` 的 `export IV=$ZW_ROOT/ici_vla` 改成 `export IV=$ZW_ROOT/ici_rr/code`；
   - `scripts/run_queue.py` 的 `IV = pathlib.Path(...)` 改成 `$ZW/ici_rr/code`。
   之后 `git diff 9374de0 rr --stat` 只能有这 3 个文件和本任务新加的 `scripts/rr_*`，`git diff 9374de0 rr -- iv/` 必须为空。
3. 先执行 `printf '/data\n/models\n/envs\n' >> $RC/.git/info/exclude`，再建只读的软链接：
   - `ln -s $IV0/data $RC/data`
   - `ln -s $IV0/models $RC/models`
   - `ln -s $IV0/envs $RC/envs`
4. 克隆两个依赖，用 `GIT_OPTIONAL_LOCKS=0 git clone --no-hardlinks <源> <目标> && git -C <目标> checkout <提交>`，然后禁推送：
   - `$IV0/clones/pb_code` 克隆到 `$RC/clones/pb_code`，检出 `35227afade0327b0881dbdbb46bff2fe26c3c1da`；
   - `$IV0/clones/layout_lib` 克隆到 `$RC/clones/layout_lib`，检出 `5d22a59d36930b696377c75496705edb6e49cf4c`。
   不克隆 `pa`。如果导入检查发现要用它，就按第 9 节停下来问我。
5. 建目录：`mkdir -p $RC/logs $RC/outputs/{cells,m0,m1,m2}`。
6. 本任务新加的脚本都放在 `$RC/scripts/rr_*`（Python 或 bash），提交到分支 `rr`，例如生成 cell、门槛比对、/proc 检查、汇总。
7. 打 tag `rr_m0`。之后 `task_XX.json` 里的 `iv_version` 和 `server_iv_version` 都应以 `rr_m0` 开头。

`env.sh` 会把原有的 `PYTHONPATH` 接在后面。所以服务端要从只 `source` 过 `$RC/env.sh` 的新 shell 启动，不能先 `source` 过 `env_client.sh`。缓存和临时文件都在 `$RC/.cache/`。客户端由 `run_queue.py` 自己 `source $RC/env_client.sh`。

检查点和编码器直接用 `$IV0` 下的绝对路径传给 `run_queue.py`（第 3.3 节），不复制。

## 3. 实验设计

### 3.1 固定不变的部分

- 检查点：R3 和 R1 都用 `step_4000`，RD-Encoder 用 `round_1`，规划器用 Qwen3-VL-8B-Instruct（提示 v2）。代码是第 2 节的克隆，`iv/` 和 `9374de0` 逐字相同。
- 任务和初始状态：第 1.1 节的 8 个训练任务，每个任务跑初始状态 40–49 共 10 次，每组 80 次。
  - 分成两个 cell：`init_offset` 40 和 45，各 `num_trials` 5。
  - 训练任务在 M4 里只用初始状态 0–9，所以 40–49 和测试不重叠。
- 其余和 R3 val 一样：每次执行 25 步，seed 7，`--render colorspace_linear`，库 `train`（R1 为 `none`）。服务端也一样：8 卡、`--slots 1`、`--base_port 8400`、`--policy_util 0.14 --planner_util 0.24 --max_num_seqs 4`。每个服务端只加载这一组要用的那一个策略。

### 3.2 六组

| 组 | 模型 | 规划器 | `--threshold` | 检索什么时候发生 | 用途 |
|---|---|---|---|---|---|
| `r1` | R1 | 无 | 0.65（R1 不检索） | — | 不看示范的参照；初始状态 40–44 的部分是门槛 G3 |
| `b0` | R3 | VLM | 0.65 | 第一次查询、T_sub 变了、置信度 < 0.65 | 原来的 val 设置；初始状态 40–44 的部分是门槛 G1、G2 |
| `a0` | R3 | 真值 | 0.65 | 同上 | 真值诊断的设置（见下） |
| `a` | R3 | 真值 | 1.01 | 每次查询 | Q1、Q3、Q5 |
| `b` | R3 | VLM | 1.01 | 每次查询 | Q2、Q3、Q4、Q5 |
| `c` | R3 | VLM | 0.9062889431437331 | 第一次、T_sub 变了、置信度 < 0.906 | Q4：任务书 §4.3 规则给的阈值（`val_r3.json` 的 `threshold`） |

`a0` 和 r5hcz 上的真值诊断不完全一样：那次只用 4 张卡、每卡 2 个客户端（第 1.1 节）。所以 `a0` 不和那次逐次比对，只在报告里并列总数，并写进第 5.6 节的差别表。

### 3.3 怎么跑

- **cell 文件。** 每组生成一个 `$RC/outputs/cells/<组>.json`，共 16 个 cell，顺序固定：先放 8 个 `init_offset` 40 的 cell，按 `task_index` 0、1、10、11、20、21、30、31 排；再按同样的顺序放 8 个 `init_offset` 45 的 cell。这样前 8 个 cell 和 R3 val 一样，各是 GPU 0–7 上新服务端跑的第一个。`out_dir` 是 `$RC/outputs/rr/<组>/i<init_offset>/<suite>`。
- **一组一次 `run_queue.py`。** 阈值是服务端参数，所以每组都要重启服务端。
- **每次启动前确认三件事：**
  - 端口 8400–8407 没被占用；
  - 8 张卡上没有计算进程（容器自带的保活进程除外）；
  - 这次用的 `--tag` 是新的。重跑一组时换一个 tag，比如 `rr_<组>_2`。
- **出错退出以后**，要先按进程组把这一组的服务端都杀掉，再做别的。

```
export RC=/high_perf_store3/users/fuhu/zero-wam/ici_rr/code
export IV0=/high_perf_store3/users/fuhu/zero-wam/ici_vla
env -u PYTHONPATH bash -c 'source $RC/env.sh; setsid nohup python3 $RC/scripts/run_queue.py \
  --cells $RC/outputs/cells/<组>.json --gpus 0,1,2,3,4,5,6,7 --slots 1 --tag rr_<组> \
  --policy r3=$IV0/outputs/policy/r3/step_4000 --encoder $IV0/outputs/retriever/round_1 \
  --threshold <阈值> --base_port 8400 >> $RC/logs/rr_<组>.log 2>&1 < /dev/null &'
```

- `r1` 组用 `--policy r1=$IV0/outputs/policy/r1/step_4000`，不加 `--encoder`。
- 顺序：M1 先跑 `b0`、`r1`；门槛通过后，M2 依次跑 `a`、`a0`、`b`、`c`。
- **每份 `task_XX.json` 都要核对**（门槛和汇总脚本里用 assert）：
  - `args.host_name` 是 7qgg5；
  - `args.out_dir` 在 `$RC/outputs/rr/<组>/` 下；
  - `args.model`、`args.library`、`args.planner` 和 `args.server.thresholds` 与这一组一致；
  - `args.iv_version` 和 `args.server_iv_version` 以 `rr_m0` 开头；
  - `args.server.names_sha256`、`stats_sha256` 和 r5hcz 的 val 相同。

## 4. 门槛（M1）

用 `b0` 和 `r1` 在初始状态 40–44 的 40 次，和 r5hcz 的结果逐次比对（第 1.1 节的目录）。按（suite，task_id，init_state）配对。结果写到 `$RC/outputs/m1/gate.json`。

- **G1（渲染、编码器、数据一致）**：每次试验第 0 个查询检索到的 3 个示范 id，按名次逐个和 r5hcz 相同，`similarities` 每个差都 < 1e-3。要求 40/40。只有一种情况例外：两个相邻名次互换，而 r5hcz 那边它们的相似度差 < 1e-3。这种算通过，但要记下来。
- **G2（R3 管线一致）**：比 `b0` 和 r5hcz 的 R3 val。三条都满足才算通过：
  - 第 0 个查询生成的 token 数（`n_tokens`）相同的 ≥ 36/40；
  - 第 0 个查询置信度差的中位数 < 0.005；
  - 总成功数差 ≤ 3。
  另外要记下来，但不作门槛：逐次成败相同的次数；逐次查询记录（检索到的 id、T_sub、`n_tokens`）完全相同的试验数；有分歧的试验第一次出现分歧的查询。
- **G3（R1 管线一致）**：比 `r1` 和 r5hcz 的 R1 val。前两条和 G2 相同，第三条改成总成功数差 ≤ 5。逐次成败相同的次数只记录。

三项都通过才进入 M2。

## 5. 分析

### 5.1 定义（和检索报告一致）

- **落后** = 查询时的步数减去示范在它自己回合里的起始帧（`data/microdemos.json` 的 `start`）。
- **对齐** = 落后的绝对值 < 25 帧；**落后很多** = 落后 ≥ 50 帧。两个占比都按（查询，示范）对来数，每次查询算 3 对。
- **第一次合夹爪**：`task_XX.layout.json` 的 `trials[].first_close.step`；没合过就是 null。
- **第一次换段**：第一条 `retrieve_reason` 里含 `t_sub` 的查询记录的步数。`a`、`b` 组几乎每条记录都含 `confidence`，所以要判断"含 `t_sub`"，不能用"等于"。
- **换段时夹爪还没合过**：`first_close` 是 null，或 `first_close.step` ≥ 第一次换段的步数。按这个定义，检索报告里的数是 25。
- **抬起过物体**：`trials[].lifted` 不为空。
- **修补**：查询记录里 `repaired` 为真。

### 5.2 每组要报的量

- **成功**：80 次的总数和每个任务的数；初始状态 40–44 和 45–49 也分开报。
- **检索**：
  - 查询次数，检索次数和占比，检索原因的分布，沿用旧示范的查询占比；
  - 示范的落后：中位数、对齐占比、落后很多的占比，分"检索的那一刻"和"全部查询"两种。
  这些用来核对 `a`、`b` 组确实做到了每次查询都检索、示范大多对齐。
- **VLM 规划器的三组**（`b0`、`b`、`c`）：第一次换段的步数分布；换段时夹爪还没合过的试验数；第一次合夹爪正好在换段那一步的试验数。
- **所有组**：第一次合夹爪步数的中位数，抬起过物体的试验数，置信度的最低值和中位数，修补次数，每个 cell 的用时（`$RC/logs/rr_*/queue_status.json`）。

### 5.3 统计

- **配对。** 每个比较都用同一批 80 个（任务，初始状态）配对。
- **区间。** 差 = 成功率之差，报 95% 置信区间。用 Newcombe 1998 年讲配对比例的那篇文章（Stat Med 17:2635–2650）里的方法 10：
  - 对两个边际比例各取 Wilson 区间，再按 φ 修正合起来；
  - 任何一个边际是 0 时，φ 取 0；
  - 环境里只有 scipy，没有 statsmodels，所以公式要自己写，并用一个手算的例子测过。
- **显著性。** 用精确 McNemar（双侧，按不一致的配对数算）；不一致的配对数为 0 时，p = 1。

### 5.4 判定规则（写报告前不改）

**两组比较（Q1、Q2、Q4、Q5）**，X 对 Y：

| 结论 | 条件 |
|---|---|
| 明显更高 | 差 ≥ +15 个百分点且 p < 0.01 |
| 明显更低 | 差 ≤ −15 个百分点且 p < 0.01 |
| 没有明显差别 | 差的绝对值 < 5 个百分点且 p ≥ 0.05 |
| 不确定 | 其余情况 |

**和 R1 比（Q3）**：

| 结论 | 条件 |
|---|---|
| 接近 R1 | R1 和 X 差的绝对值 < 10 个百分点且 p ≥ 0.05 |
| 仍明显低于 R1 | R1 减 X ≥ 15 个百分点且 p < 0.01 |
| 不确定 | 其余情况 |

**对第 0 节解释的总结论**（报告第 0 节按这个写）：

| Q1（`a` 对 `a0`） | Q3（`a` 对 `r1`） | 结论 |
|---|---|---|
| 明显更高 | 接近 R1 | 示范沿用是 R3 失败的主要原因 |
| 明显更高 | 仍明显低于 R1 | 示范沿用是原因之一，但不是全部 |
| 明显更高 | 不确定 | 示范沿用至少是原因之一 |
| 没有明显差别 | 任意 | 示范沿用不是主要原因 |
| 其余情况 | 任意 | 不确定。报告写清楚还差什么证据，不加试验 |

### 5.5 图（例子按规则挑）

1. 各组每个任务的成功次数。
2. 各组全部查询的落后分布。
3. `a0` 和 `a` 每次查询的示范起始帧对当前步数（一组一张）。
4. 两次试验的逐次查询画面。挑选规则：spatial 6（TS1）和 spatial 4（TS2）初始状态 40，也就是有视频的第 0 次试验。每行是一组（`a0`、`a`、`b0`、`b`）的顶部画面，下面配那次查询用的示范 1 的起始帧（取自 `data/frames/top.u8`）。
5. `b0`、`b`、`c` 的"第一次合夹爪减第一次换段"的分布。

画法可以参考 `$ZW/reports/ici_retrieval_20261209/src/`（只读），要用就复制到 `$RR/report/src/` 再改。

### 5.6 交付

- `$RR/report/REPORT.md`、`REPORT_inline.md`（图片 base64 内嵌）、`numbers.json`，外加 `figures/` 和 `src/`。
- 报告用中文。只交 md。
- 报告里每个带小数点的数都要能在 `numbers.json` 里找到，并带来源文件。来源只能是 `$RC/outputs/`、`$RC/logs/`、`$IV0/outputs/` 或 `$IV0/data/`。生成脚本最后自动核对一遍。
- 报告里要有一张表，列出和 r5hcz 上那几次运行不同的地方，比如阈值、初始状态 45–49、机器、`a0` 和真值诊断的跑法差别。

## 6. 规则

- **只写 `$RR`**，包括代码、输出、日志、缓存、报告和 `$RR/PROGRESS.md`。
- **只读**：
  - `$IV0` 下的一切（`data`、`models`、`envs`、`outputs`、`clones` 的 git 仓库）；
  - `$SH`、`$ZW/conda_envs/openpi`、`$ZW/icl`、`$ZW/embodied_icl`、`$ZW/cf_official`、`$ZW/contextflow_pi05`；
  - `$ZW/reports/`，以及别的会话的目录。
- **不用旧目录** `/high_perf_store3/users/fuhu/shared`，也不用 `~/.cache/huggingface/lerobot`。
- **第 2 节"碰 `$IV0` 时的规矩"必须照做。**
- **不装包**：环境原样使用 `$IV0/envs/vlm` 和 `conda_envs/openpi`。
- **只改路径**：代码只允许第 2 节第 2 步的路径改动，外加新加的 `scripts/rr_*`。`iv/`、提示词、规划器、检查点、阈值（第 3.2 节以外的值）都不改。
- **不调参**：只跑第 3.2 节的六组，不加组，不按结果改设置。
- **后台任务**一律用 `setsid nohup` 启动。命令、开始和结束时间（UTC）、结果都记进 `$RR/PROGRESS.md`。
- **只用 7qgg5 的 8 张卡**。本机如果有别的 tmux 会话，不要动。
- **每组运行中至少用 /proc 查一次**本任务的所有进程：
  - 进程按 `run_queue.py` 的会话号和每个服务端的进程组收集（`ps -eo pid,pgid,sid,args`）。不要按命令行找，vLLM 的引擎进程改过名。
  - 不能打开旧目录或 `~/.cache/huggingface/lerobot` 下的文件。
  - 不能以写模式打开 `$IV0` 下的文件：`/proc/<pid>/fdinfo` 的 `flags & 3` 是 1 或 2，或 `maps` 里有 `$IV0` 下文件的 `rw-s` 映射，都算违规。
  - 结果记进 `PROGRESS.md`。
- **每组跑完后检查一次文件有没有变。** 在 M0 建 `$RR/.t0`，之后下面这条命令的输出必须为空：

  ```
  find $IV0/{data,models,envs,outputs/policy/r1,outputs/policy/r3,outputs/retriever,outputs/val/r1,outputs/val/r3} -newer $RR/.t0
  ```

  这些路径从 12-09 09:33（R1 检查点写完）以后都没变过。r5hcz 会话还在写 `$IV0` 的别的地方（R2 训练、日志），那些不查。
- **开始和结束时**各算一次 R3、R1、RD-Encoder 三个 `model.safetensors` 的 sha256，两次必须相同。

## 7. 里程碑和验收

**M0 环境（≤ 1.5 小时）**

- 记下 hostname 和 `nvidia-smi`：应为 8 × H20、8 卡空闲；容器自带的保活进程不算占用。
- 按第 2 节搭好：克隆、路径提交、`info/exclude`、软链接、两个依赖的提交号、禁推送、建目录。`git diff` 的两项检查通过。
- 导入检查：
  - 在 `env_client.sh` 下：`libero.__file__` 在 `$SH` 下；`iv.__file__`、`libero_icl.__file__`、`layout_eval.__file__` 都以 `$RC/` 开头；`iv.consts.IV` 等于 `$RC`；`libero_icl.eval_libero`、`layout_eval`、`eicl.cf_colorspace_eval`、`eicl.libero_subtasks`、`iv.eval_main` 都能导入。
  - 在 `env.sh` 下：`$RC/envs/vlm/bin/python -c "import iv.consts; print(iv.consts.IV)"` 打印 `$RC`；用 `importlib.metadata` 查到 vllm 0.19.1、torch 2.10.0、transformers 5.5.4。
- 渲染自检：

  ```
  source $RC/env_client.sh; cd $RC/clones/pb_code
  python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $RC/outputs/m0/render_check.json
  ```

  8 张卡都应是 `top_sum` 17989059、`wrist_sum` 18617173。
- 三个 sha256 记下；建 `$RR/.t0`；/proc 检查脚本写好，在一个空跑的进程上测过；打 tag `rr_m0`。

**M1 门槛（≤ 1.5 小时）**

- `b0`、`r1` 两组各 80 次跑完。
- `gate.json` 写好，G1、G2、G3 通过。
- 做过 /proc 检查和 `find` 检查。

**M2 主实验（估计 2–3 小时）**

- `a`、`a0`、`b`、`c` 四组各 80 次跑完。
- 每组 16 个 cell 都是 done，第 3.3 节的 assert 全部通过，修补的查询 ≤ 2%。
- 每组都做过 /proc 检查和 `find` 检查。
- 汇总写到 `$RC/outputs/m2/summary.json`，内容是第 5.2 节的量。

**M3 报告（≤ 2 小时）**

- 按第 5 节写完报告，追溯检查没有漏项。
- 结束时的 sha256 和开始时相同。
- 打 tag `rr_done`。

## 8. 预算

- 估计总共 6–8 小时。每组 80 次约 20–30 分钟，其中服务端启动约 10 分钟（第 1.4 节）。
- 超过 10 小时还没做完 M2，就砍掉 `c` 组，在报告里写明。超过 12 小时停下来问我。
- 新增的磁盘用量估计不到 50 GB，大头是缓存；超过 200 GB 停下来问我。

## 9. 停下来问我的情况

1. M0 时 GPU 上有别的计算进程，或者运行中出现别的会话的进程。
2. 渲染自检和第 1.4 节的值不同；或者评测循环报 `blank camera image`。
3. G1、G2、G3 任何一项没通过；或者第 3.3 节的 assert 失败。
4. 下面任何一种情况：
   - 本任务的进程以写模式打开了 `$IV0` 下的文件；
   - 打开了旧目录或 `~/.cache/huggingface/lerobot` 下的文件；
   - 第 6 节的 `find` 有输出；
   - 三个 sha256 前后不同。
5. 要跑起来必须改 `iv/` 或第 2 节以外的代码；或者导入检查发现需要 `pa`。
6. 同一个 cell 失败 3 次；同一张卡的服务端崩溃 2 次；或者某组修补的查询超过 2%。
7. 总时间超过 12 小时，或新增磁盘超过 200 GB。
8. 任何需要改第 3 节设计或第 5 节规则的情况。

## 附：goal 文本

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/ici_rr/GOAL.md 在本机（7qgg5）用 ICI-VLA 的 R3 检查点（不训练）检验"示范沿用导致 R3 失败"：M0 记下 hostname 和 nvidia-smi（8 × H20，8 卡空闲），把 /high_perf_store3/users/fuhu/zero-wam/ici_vla（只读）用 --no-hardlinks 在 9374de0 克隆到 ici_rr/code 的分支 rr，禁掉推送，只改 env.sh、env_client.sh、scripts/run_queue.py 里的 IV 路径（git diff 9374de0 rr -- iv/ 为空），data、models、envs 先写进 .git/info/exclude 再用只读软链接指向 ici_vla，pb_code 和 layout_lib 按第 1.3 节的提交号重新克隆，做导入检查（代码都从 ici_rr/code 加载）和渲染自检（8 张卡 top_sum 17989059、wrist_sum 18617173），记下 R3、R1、RD-Encoder 的 sha256，建 ici_rr/.t0，打 tag rr_m0；M1 跑 b0（R3 + VLM 规划器，阈值 0.65）和 r1 两组，8 个训练任务 × 初始状态 40–49 各 80 次，cell 按第 3.3 节的顺序排，用初始状态 40–44 的部分和 r5hcz 的 val 逐次比对，G1（第 0 个查询的检索 40/40 相同）、G2（b0 第 0 个查询 n_tokens 相同 ≥ 36/40、置信度差中位数 < 0.005、总成功数差 ≤ 3）、G3（r1 同样两条、总成功数差 ≤ 5）都通过才继续；M2 依次跑 a（真值规划器，阈值 1.01，即每次查询都检索）、a0（真值，0.65）、b（VLM，1.01）、c（VLM，0.9062889431437331）各 80 次，设置和 R3 val 相同（每次 25 步、seed 7、colorspace_linear、库 train、8 卡每卡 1 个客户端、端口 8400 起），每次启动前确认端口和 GPU 空闲、用新的 tag，每份 task_XX.json 都核对 host、out_dir、模型、规划器、阈值和版本，每组按会话号和进程组用 /proc 查一次没有写 ici_vla、没有碰旧目录，跑完用 find 查 ici_vla 的输入没变；M3 按第 5 节的定义、配对的精确 McNemar 和 Newcombe（配对方法 10）区间、第 5.4 节事先定好的规则回答 Q1–Q5，写 ici_rr/report/REPORT.md、REPORT_inline.md、numbers.json（每个小数都能追溯到 ici_rr/code/outputs、ici_rr/code/logs、ici_vla/outputs 或 ici_vla/data 的文件），确认结束时三个 sha256 和开始时相同，打 tag rr_done。执行记录写 ici_rr/PROGRESS.md。只写 /high_perf_store3/users/fuhu/zero-wam/ici_rr；ici_vla、/high_perf_store3/evad-autolabeling/fuhu/shared、conda_envs/openpi、icl、embodied_icl、cf_official、contextflow_pi05、reports 都只读，不 source ici_vla 的 env*.sh，对 ici_vla 的 git 只用 --no-optional-locks；旧目录 /high_perf_store3/users/fuhu/shared 和 ~/.cache/huggingface/lerobot 不能用；不装包，不改 iv/ 和第 2 节以外的代码，不加组，不按结果调参；后台任务一律用 setsid nohup 启动。遇到第 9 节的情况就停下来问我，其他决定自己做并记录。
```
