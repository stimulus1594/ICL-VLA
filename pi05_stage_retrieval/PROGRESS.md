# pi05_stage_retrieval：执行记录（5sc59）

任务书 `$PSR/GOAL.md`。时间都是 UTC。路径记法同任务书：`ZW=/high_perf_store3/users/fuhu/zero-wam`，`PSR=$ZW/pi05_stage_retrieval`，`CF=$ZW/contextflow_pi05`，`CI=$ZW/ctx_index`，`IV=$ZW/ici_vla`，`SH=/high_perf_store3/evad-autolabeling/fuhu/shared`。

## M0 指定机器、环境、只读输入（2026-12-11 01:46 起）

时间戳 `$PSR/.stamps/m0_start`（01:46:10）。

**主机**（`outputs/m0/host.json`）
- `hostname` = `t-20261210171835-5sc59-worker-0`（指定机 5sc59 的 worker 后缀，`host_ok: true`）。
- 8 张 NVIDIA H20，每张 97,871 MiB，驱动 535.261.03（CUDA 12.2），180 CPU，1.8 TB 内存；开始时每张卡 3 MiB、`--query-compute-apps` 为空，没有其他会话的 GPU 进程。磁盘 vePFS 9.7 PB，剩 2.4 PB。
- JAX 环境 `conda_envs/openpi`（只用不装）：Python 3.11.16、jax/jaxlib 0.5.3、flax 0.10.2、optax 0.2.8、orbax 0.11.13、numpy 1.26.4、torch 2.7.1、transformers 4.53.2、mujoco 3.8.1、robosuite 1.4.1。
- RD 环境 `ici_vla/envs/vlm`（uv venv，只读使用）：Python 3.11.18、torch 2.10.0+cu128、transformers 5.5.4、numpy 2.2.6、websockets 15.0.1、msgpack 1.2.1。

**克隆**（01:46，`logs/m0/clones.txt`，`GIT_OPTIONAL_LOCKS=0`，`--no-hardlinks`，push 地址都改成 `DISABLED_no_push`，新分支都叫 `stage_retrieval`）
- `code` ← `$CI/code` 的 `aed57aaefd73a7164434cc26e0bdf9e5b97bfdef`（tag `ci_m1`）。
- `openpi` ← `$ZW/icl/openpi` 的 `215abfb217dbac7d5f1273282331b9b1866c0479`。
- `layout_lib` ← `$CI/layout_lib` 的 `5d22a59d36930b696377c75496705edb6e49cf4c`（tag `layout_m1`）。
- 克隆前后三个源仓库的 `.git`、`.git/index` mtime 不变，`find .git -newer m0_start` 都是 0。
- `vendor/iv_de9e60b/iv/`：`git --no-optional-locks show de9e60b:iv/<f>`（= `iv_m3^{commit}`）逐个导出的原文件，`git diff de9e60b HEAD -- iv/` 和工作区都没有差别；`vendor/eicl/libero_subtasks.py`（StepLabeler，sha256 `10941fcf…`）、`vendor/eicl/cf_colorspace_eval.py`（`dd6fe411…`，与 ctx_index 记录相同）从 `$ZW/embodied_icl/eicl` 复制。全部 sha256 见 `vendor/SHA256SUMS`。

**环境脚本**
- `env.sh`（JAX 侧，照 `$CI/env.sh` 改写，没有 source 其他任务的脚本）：所有缓存、临时文件、默认输出在 `$PSR/.cache`（`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_LEROBOT_HOME`、`JAX_COMPILATION_CACHE_DIR=$PSR/.cache/jax/<host>`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、`TRITON_CACHE_DIR`、`TORCH_HOME`、`NUMBA_CACHE_DIR`、`PIP_CACHE_DIR`），`PYTHONDONTWRITEBYTECODE=1`；PYTHONPATH = `$PSR/code`、`$PSR/code/psr_site`、`$PSR/openpi/src`、`$PSR/openpi/packages/openpi-client/src`、`$SH/libero/LIBERO`、`$PSR/layout_lib/lib`、`$PSR/vendor`。`CF_ROOT=$CF` 只读。`OPENPI_DATA_HOME=$PSR/.cache/openpi`：PaliGemma tokenizer 从 `$CI/.cache/openpi` 复制，sha256 `8986bb4f…` 与 `$ZW/icl/.cache` 的相同。`LIBERO_CONFIG_PATH=$PSR/libero_config`（与 `$CI/libero_config/config.yaml` 相同，指向 `$SH`）。
- `env_rd.sh`（RD 侧）：`ici_vla/envs/vlm` 的 python，同样的缓存重定向，`ENC=$IV/outputs/retriever/round_1`、`ENC_STATS=$IV/data/stats.json`。
- `code/psr_site/sitecustomize.py`：照 `ci_site` 复制，numpydantic 替身 + 打开文件审计（`PSR_AUDIT_OPEN=$PSR/logs/audit`：旧 shared 目录 / `~/.cache/huggingface/lerobot` 的打开、`$PSR` 以外的写入）。

**渲染自检**（02:36–02:37，`scripts/m0_render.sh`，`logs/m0/render_check.log`，`outputs/m0/render_check_{1,2}.json`，8 卡同时，各两次）
- GPU 0–5、7：两次都是 `top_sum` 17989059 / `wrist_sum` 18617173，与参考值相同（std 50.26 / 63.29）。
- **GPU 6 不一致且不可重复**：两次分别 17989180 / 18618678、17989994 / 18618667。`scripts/m0_render_diff.py`（`outputs/m0/render_diff/`）逐像素比：同一场景 GPU 0 与 GPU 7 完全相同、仿真状态差 0；GPU 6 三次渲染各有约 2,100（顶部）/ 1,850（腕部）个像素不同，最大差 54 / 39 灰度，分布在整幅图，三次之间也不同。这是 GPU 6 的 EGL 随机漂移，不是黑图，物理状态不受影响。
- 处理：**GPU 6 不用于任何渲染（闭环评测）**；评测只用 GPU 0–5、7。GPU 6 可用于训练和 RD 编码（不渲染）。成功判定不变。
- proc_watch：两次各 9 个进程，旧 shared 目录 0 个文件，`$PSR` 以外写 0 个。

**M0 其余核对**
- 只读输入可读：`$CF/data/libero4`、`$SH/models/pi05_base/params`、ENC、ENC_STATS、RAW、MANIFEST、LABELS（`host.json` 的 `readonly_inputs`）。
- 策略、RD、客户端冒烟：RD 移植版与原包装在 48 个固定样本上逐位相同（见 M2）；策略 200 步测速与闭环冒烟见 M3。
- Qwen 与 JAX 分进程：RD 只在 `ici_vla/envs/vlm`（torch 2.10 / transformers 5.5.4）里跑，JAX 只在 `conda_envs/openpi`（transformers 4.53.2）里跑，没有在任何共享环境安装包；显存：JAX 训练 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、评测 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，RD 服务每个约 8 GB（M3 记录实际占用）。

## M1 阶段映射、库和实现（2026-12-11 02:38 起）

**回合表与划分**（`python -m psr.episodes` → `data/episodes.json`、`data/counts.json`）
- 每个转换后回合的 LeRobot `episode_index` 取自该任务 `summary.json/src_episodes` 的位置，并与 LeRobot meta（任务名、长度）、转换后 meta.json 长度、官方 manifest 的任务/长度逐条核对：1693 条，0 个问题。`src_episodes` 在每个任务里都已升序。
- 计数与任务书参考值**完全相同**：library 360 条 / 61,645 帧，retrieval_probe 180 / 30,844，val 72 / 12,543，policy 904 / 146,036，留出 177 / 22,397。
- 支持回合：S1/S2/O1/O2 的 L1 = 1278/1280/814/821（与 CF `splits.json` 的 `demo_lerobot_episode_index` 一致）；L10 = 各自排序后的前 10 条。
- 闭环 val 任务（每套件 task_index 最小两个训练任务）：30、31（spatial 6、4）、20、21（object 9、4）、10、11（goal 8、9）、0、1（libero_10 4、6）；训练抽查 TS1/TS2/TO1/TO2 = task_index 30/31/20/21。

**LeRobot ↔ HDF5 帧映射**（`python -m psr.framemap` → `data/framemap.npz`、`data/framemap_report.json`）
- LeRobot 数据是 OpenVLA 重新生成的回放（原 HDF5 动作、从 `states[0]` 起 10 步稳定、去掉 no-op）。按 OpenVLA `is_noop` 规则（6 维运动范数 < 1e-4 且夹爪指令与上一条**保留**动作相同；第一条只看运动）从 HDF5 动作直接复现保留帧索引：**1693/1693 条长度一致、保留动作与 LeRobot 动作 float32 逐值相同（最大差 0）**，覆盖 273,465/273,465 帧，全部单调；205 条回合共去掉 655 个 no-op。manifest 的 `action_sha256` 等于 LeRobot float32 动作的 sha256（1693/1693）。没有用归一化时间映射，也没有剔除任何回合。
- 机器人状态核对：LeRobot `state[:3]` 与映射帧的 HDF5 `obs/ee_pos` 距离中位数约 1.0 cm（每回合中位数的中位数），这是"回放 vs 原录制"的差，不是映射错位：把同一 HDF5 状态 `states[h]` 设进仿真读出的末端与 LeRobot 状态的中位差 4.7 mm（p99 2.5 cm）；按 OpenVLA 规则重新回放 LeRobot 动作，与 LeRobot 状态的中位差 0.5 mm（每回合最大值的 p50 2.4 mm、p90 2.1 cm）；回放有 88 条没有达到目标（回放发散）。

**阶段信号**（`python -m psr.signals` → `data/signals/ep_*.npz`、`signals_report.json`，40 进程 290 s）
- 主来源 recorded：对每个 LeRobot 帧 f，把仿真设为 `states[h[f]]`，`sim.forward()`，用 vendored StepLabeler（未改）读目标谓词、On/In 物体的抓取标志、可动区域/开关谓词；第 0 帧调用 `StepLabeler.reset()`；每条回合先用它自己的 model XML 重置（全部成功，没有退回 BDDL）。
- 一致性来源 replay：在 BDDL 环境中 `set_init_state(states[0])`、10 步稳定后执行 LeRobot 动作，每个 `env.step` 前读 StepLabeler——与闭环适配器读法完全相同。
- 1693 条 recorded 回合全部在某一帧满足全部目标谓词（`success_any`）。

**计划与状态机**（`code/psr/stage.py`，`python -m psr.stage` → `data/plans.json`、`data/stages.npz`、`data/stages_report.json`；适配器版本 `psr_stage_v1`）
- 训练任务的计划只由 BDDL 目标和该任务的 10 条 library 回合确定（StepLabeler 的 `demo_events / canonical_implicit / assemble_subtasks`，取最常见序列）：36 个任务中 35 个 share = 1.0，task 1（white mug + chocolate pudding）0.9。隐含步骤只有 task 12 的 `open top drawer`；task 15（push plate）的 plate 从不被抓，计划只有 PLACE；task 6（两个 moka pot）的 `Turnon stove` 在 10/10 条 library 回合第 0 帧已满足，不作为操作。留出 4 个任务固定 GRASP → PLACE → DONE（只用目标谓词，不看示范）。
- 子任务文字只用任务指令里的词（`stage._texts`，例如 "pick up the milk" / "place the milk in the basket"、"pick up the black bowl on the cookie box"），DONE 的文字是 "done"。全部 "Task + Subtask" 提示最长 39 个 token（< 128，不截断），max_token_len 保持 128。
- 状态机（离线与闭环共用同一个类）：每步输入"刚执行动作的夹爪指令 + 它产生的状态的信号"；GRASP 需要合夹爪指令且对应抓取标志**连续 3 步**；PLACE/OPEN/CLOSE/TURN_ON/TURN_OFF 需要对应谓词连续 3 步；持有物体后抓取标志连续 10 步为假且谓词不成立 → 回退到 GRASP（抓空、掉落、未到目标松手）；任意待完成的 GRASP 都可确认（物体顺序不同的示范也能跟上）；DONE 吸收。单元测试见下。
- 结果：1692/1693 条到达 DONE；没到的是 TS2 library 回合 1263（第 64 帧抓取确认，第 125 帧抓取标志消失 10 步后回退，回合在第 127 帧结束，碗没有被判在盘子上；只影响该回合尾部 3 帧的条目）。46 条回合出现回退、22 条出现"没有确认抓取就完成放置"（多为 libero_10 task 0/1 和 spatial 的碗：松手后物体落到目标上），1 条（210，task 1）物体顺序与计划不同。
- recorded 与 replay 两种来源的逐帧阶段一致率 96.3%；离转换 > 3 帧的帧 98.1%，转换 ±3 帧内（32,501 帧，记为不确定边界帧）82.6%；回放成功且末端偏差 < 1 cm 的回合 98.0%。同一转换的帧号差中位数 0，p10/p90 = −2/+2，90.0% 在 ±3 帧内（`outputs/m1/stage_checks.json`）。
- 与旧离线标签（LABELS，只作交叉检查）比：我们的抓取确认比旧标签的抓取起点晚 2 帧（中位数；1,817 次，90.5% 在 ±3 帧内，符合"连续 3 步"的定义）；放置确认比旧标签"保持到结束"的时间中位数晚 2 帧，p10 早 9 帧（旧标签要求保持到回合结束，谓词中途闪断时更晚）。
- 固定图：每个套件 task_index 最小的 5 个训练任务的 library 第 0 条回合，共 20 条，`outputs/m1/figures/stage_<suite>_<ep>.png`（动作、夹爪指令、抓取/目标/可动信号、两种来源的阶段条带及转换帧号、旧标签虚线）和 `boundary_*.png`（每个转换前后的顶部画面）。

**库、统计量、查询**（`python -m psr.library` → `data/library/entries.{json,npz}`、`data/norm/norm_stats.json`、`data/queries/`）
- 每个阶段区间从区间起点起每 5 帧一个入口，记起始两图、起始 8 维状态、随后 25 步动作（回合末尾补零运动 + 最后夹爪指令，`real_action_length` 记有效长度；阶段按起始帧，25 步允许跨界并记 `crosses_stage_boundary`）。训练库 12,765 条（GRASP 5,718、PLACE 5,032、OPEN 386、CLOSE 425、TURN_ON 351、DONE 853，跨界 4,146，不足 25 步 1,816）；留出支持（4 个任务第 0–9 条）1,074 条。ICI 的 2,640 段是"从第 0 帧起每 25 帧"，这里按阶段内 stride 5 重算，数目不同。
- π0.5 quantile 统计量只用 library + policy 的 207,681 帧（`data/norm/norm_stats.json`），四个模型共用。
- ENC_STATS 核对（`data/enc_stats_check.json`）：其 state/action 的 min/max 与 36 个训练任务 library + policy 帧的 min/max **逐值相同**，`num_frames` 207,681 也相同；加入 probe/val 或留出帧后 min 不同 → 确认不含留出任务。
- policy 查询：904 条 policy 回合的每一帧，按 (task_index, position, frame) 排序，146,036 个，sha256 `90651147038ae525…`（GRASP 64,869、PLACE 57,694、OPEN 4,542、CLOSE 3,799、TURN_ON 4,802、DONE 10,330）。probe/val 查询 43,387 个（只作离线诊断）。

**四策略接口**（代码 `code/contextflow/model.py`、`code/psr/train_data.py`、`code/psr/policy.py`）
- 统一提示 `Task: <指令>\nSubtask: <subtask_text>`（openpi tokenizer 把换行变成空格），四个模型完全相同。
- B / R / K：微示范布局 `demo_kind="micro"`，3 个槽；每槽起始顶部图、腕部图（经当前图像 SigLIP、stop_gradient，同 CF*）、起始 8 维状态、25 步动作。新压缩器 `MicroPerceiver`：每个输入 token 加槽号（片段 ID 0–2）嵌入，动作另加段内步号 0–24 嵌入（第 1 段第 24 步之后是第 2 段第 0 步，不是第 25 步），状态每槽只有一个位置，相机嵌入同 CF*；空槽在每层 cross-attention 里用 key mask 屏蔽（不是全零 token），没有任何有效槽时整块 128 token 由 `demo_mask=False` 屏蔽。输出仍 2×32 + 32 + 32 = 128 token。B 用同一布局但所有槽为空、`demo_mask=False`。
- G：CF* 的全局布局（`demo_kind="global"`，8 帧 × 2 相机、128 步状态/动作，均匀取样）。
- 参数与形状（`outputs/m1/param_diff.json`）：B/R/K 逐个参数同路径同形（`r_k_b_identical_shapes: true`），总参数 2,159,577,872；G 2,159,813,392，只差三个压缩器的位置表（G：`pos` 8 / 128 / 128 行；微示范：`seg` 3 行 ×3、动作 `step` 25 行；宽 1024）。同一种子下 R 与 K 初始化逐位相同（测试 + 200 步测速第 0 步 param_norm 都是 1126.6709）。
- 训练样本：`PSRDataset`，四个模型读同一个查询数组（sha256 `90651147…`）；K/R/G 的上下文按查询预先算好（`data/retrieval/policy_{K,R,G}.npy`），训练时不调用 Qwen。`StepSampler`：第 s 步取每轮置换流（`default_rng([seed, epoch])`）的第 s·32 … s·32+31 个位置，所以同一种子的四个模型每一步的目标帧、目标动作、噪声（JAX key 按步 fold_in）都相同；恢复训练从保存的步数继续同一条流，不重复计步。每步实际喂入的查询编号写入 `outputs/train_logs/<config>/<exp>/query_ids_*.npy`。
- 闭环：`psr.adapter.StageAdapter` 包住 env 的 `set_init_state` / `step`，10 步稳定后第 0 帧 `StepLabeler.reset()`，之后每个 `env.step` 用该步夹爪指令和新状态的信号更新同一个 `StageMachine`；`PSRPolicy` 每次查询（每 5 步）读当前阶段，R 从候选里用 `default_rng([R_EVAL_SEED, task_index, init_state, query])` 抽 3 段，K 把当前双相机图像、状态、Task、Subtask 发给本机检索服务（`psr.rd_server`，只听 127.0.0.1）取 top-3，然后按 ID 读条目内容、重算示范 KV，10 步积分共享这一份上下文。G 的全局示范和 B 的空示范每个任务算一次 KV。`reset()` 清空阶段、查询计数和每回合记录，不重置策略随机数。

**M1 测试**（`code/psr/tests/`，CPU）
- `test_stage_library.py` 19 个全过：划分互斥与计数、训练输入不含留出任务（查询、库、统计量、K/R/G 上下文）、L1 支持回合；状态机（合夹爪 + 抓取连续 3 步、抓空不确认、掉落 10 步回退、谓词 3 步完成并进入 DONE、松手落入目标不回退、物体换序、push、CLOSE 取反、reset 清空）；离线标签可由信号复现；留出计划固定；条目 stride 5 / 跨界标志 / 末尾补零；稳定 top-3（同分按 segment_id）、R 可复现、少候选 / 零候选用 −1 空槽；预计算 K/R 从头重算一致且同阶段；**闭环适配器挂在真实 LIBERO env 上、按 eval 循环（10 步稳定 + LeRobot 动作）得到的阶段序列与离线 replay 来源逐帧相同**（4 条回合，各套件一条）。
- `test_model_data.py` 12 个全过：四个模型查询相同；同一查询的当前图像、提示、状态、目标动作与模型无关；形状和 mask；**R/K 喂入的图像、状态、动作与条目 ID 逐项一致**（4 个查询 × 3 槽）；G 的示范来自该任务的 library 回合；采样器确定且可续；B/R/K 同形同初始化；**R、K 模型同初始化、同输入、同噪声时 loss 与动作逐位相同**；KV 缓存与完整前缀一致；一个空槽 / 全空槽时 token、loss、动作都有限；被屏蔽槽的内容改变不影响输出（未屏蔽时会影响）；B 的示范内容不影响动作；G 与微示范的位置表形状。

## M2 冻结编码与离线预计算（2026-12-11 02:56 起）

- RD 包装移植（`code/psr/rd.py`，来自 de9e60b 的 `iv/retriever.py`、`iv/text.py`）：与 vendored 原包装在同一模型、48 个固定库条目上**逐位相同**（最大差 0），状态文本、system 指令、对话格式也相同；batch 16 与 48 结果相同（`outputs/m2/rd_check.json`）。状态文本用 ENC_STATS 的 min/max 映射到 0–1000 整数，与 π0.5 的 quantile 数值分开。
- 编码输入图像：CF 转换数据的 224×224 帧。抽查 60 条回合 × 3 帧，与 ICI 编码用的帧（`ici_vla/data/frames`，同样是 256→224 `resize_with_pad`）逐像素相同，状态、动作也相同。
- 编码（8 卡各一个进程，`scripts/m2_encode.sh`）：库条目 13,839、policy 查询 146,036、probe/val 43,387；第一次启动因每进程 22 线程争 CPU 而 GPU 空闲，改 `OMP_NUM_THREADS=8` 后重跑（约 63 条/秒/卡，8 分钟）。向量 2048 维，全部有限，范数 1（`data/rd/*_vecs.json`）。
- 训练上下文（`python -m psr.retrieve policy`，`data/retrieval/policy_retrieval.json`）：候选 = 训练库中 stage_type 相同的条目（最少 351 个，没有查询少于 3 个候选）；K 的 top-1 来自同一任务 99.998%，top-1 余弦均值 0.901；K、R 的阶段一致率都是 100%（过滤器正确性检查，不是编码器质量证据）。
- 离线探针（`python -m psr.probe_stats`，`outputs/m2/probe_stats.json`；retrieval_probe + val 的 43,387 帧查询训练库）：

| 规则 | top-1 同任务 | 同任务同 slot | top-1 DTW 均值 | 夹爪事件一致 top-1 | top-3 有两段来自同一回合 |
|---|---|---|---|---|---|
| K（同阶段 top-3） | 100.0% | 99.95% | 1.035 | 80.9% | 49.9% |
| R（同阶段随机 3 段） | 8.2% | 7.4% | 10.99 | 56.5% | 2.3% |
| K 不过滤（诊断） | 100.0% | 99.37% | 1.035 | 80.9% | 50.0% |
| R 不过滤（诊断） | 3.2% | 1.2% | 12.07 | 51.3% | 1.0% |
| K 限本任务（诊断） | 100.0% | 99.95% | 1.035 | 80.9% | 49.9% |

  K 与"限本任务"几乎相同：编码器在跨任务库里基本总是先选对任务；R 的同任务命中只有 8.2%。所以 K 与 R 的差首先是"挑对任务"，K 高于 R 不能直接解释为阶段内更精细的对齐（第 5.3 节）。不过滤时 K 的阶段一致 99.3%。DTW 是 25 步末端轨迹（ENC_STATS 归一化）的事后参照，不是语义阶段误差。
- 数据清单 `outputs/m2/data_manifest.json`：67 个派生文件和 1,693 个信号文件的 sha256、只读来源；训练只读这些文件，不需要 RD 服务。

## M3 测速、闭环冒烟、冻结计划（2026-12-11 03:16 起）

**200 步测速**（`scripts/train.sh <cfg> speed200 42 <GPUs> --num_train_steps 200 --save_interval 1000 --overwrite`，每对 4 卡 FSDP，batch 32；B/G 先在 GPU 0–3 / 4–7，R/K 之后；`scripts/step_time.py` 第 50–199 步）

| 模型 | s/步 | loss 第 0 → 150 步 | 每卡显存 |
|---|---|---|---|
| B | 1.401 | 0.637 → 0.206 | 18.9 GB |
| G | 1.903 | 0.657 → 0.202 | 18.9 GB |
| R | 1.385 | 0.658 → 0.200 | 18.9 GB |
| K | 1.378 | 0.657 → 0.164 | 18.9 GB |

没有非有限值；R、K 第 0 步 param_norm 都是 1126.6709（同初始化）。这些检查点只验工程，不用于方法选择。

**闭环冒烟**（`scripts/m3_smoke.sh`，测速检查点第 199 步，TS1 = spatial 6、TO1 = object 9 原布局各 2 次，训练库；`outputs/m3/smoke/`）
- 7 个检索服务（GPU 0–5、7，端口 8100+g，各约 4.5 GB）；8 个格子都跑完（200 步模型都失败，只看代码路径）。每次查询都有记录：阶段、Subtask、候选数（同阶段 5,718 / 全库 12,765）、3 个 ID、来源任务/回合/起始帧/有效长度/跨界/阶段、相似度、耗时。R/K 每次查询都重新选段（`refreshed` = 查询数），B/G 用静态缓存。
- K 在 TS1/TO1 检索到的段 100% 来自本任务；R 只有 1.9–3.6%（与离线探针一致）。
- 每次查询耗时中位数（每卡 1 个客户端）：B 87.6 ms、G 89.1 ms（只有动作采样）；R 186.5–195.6 ms（读条目 43–51 ms、示范 KV 50 ms、采样 85 ms）；K 188.8–200.8 ms（编码 50–56 ms、排序 0.6 ms、KV 49 ms、采样 84 ms）。
- 并发（同一 GPU 上 3 个 K 客户端共用 1 个服务）：每次查询 392 ms（编码 162、KV 76、采样 124 ms），单卡吞吐 3/0.392 = 7.7 次/秒 > 1 个客户端的 5.1 次/秒 → 正式评测每卡 3 个进程，记录在冻结计划里。显存：每卡 3 × 0.18 的 JAX + 服务约 4.5–4.8 GB。
- 留出条件冒烟（`outputs/m3/smoke_held/`，10 个格子各 1 次）：L0（G 无示范，`g_episode` 为空）、L1（G 用 821/814；K 的候选 = 训练库 + 本任务第 0 条的条目，例 O1 swap 的 top-3 全部来自支持回合 814）、L10（G 仍用最小号 814；允许条目 13,064）、support_only（只 28 / 36 个条目，同阶段 13 个）、关闭过滤（候选 12,786）、K 无示范（不连服务、全屏蔽）、shift5/shift10/swap 扰动（`condition_met: true`），都按设计生效。
- **记一笔**：这组留出冒烟第一次启动时我在命令行里先写了 `OUT=$PSR/...` 而 `$PSR` 还没设，结果写到了容器根目录 `/outputs/m3/smoke_held`、`/logs/m3/smoke_held`（96 个文件，全是这次运行产生的，之前这两个目录不存在）。已原样移到 `$PSR/outputs/m3/smoke_held`、`$PSR/logs/m3/smoke_held`，并删除了两个空目录；结果文件里的 `out_dir` 仍是旧路径。之后 `run_cells.sh` 和 `eval_cell.sh` 拒绝 `$PSR` 以外的输出/日志目录（已测：退出码 2）。
- 检索服务加了显式显存上限 `torch.cuda.set_per_process_memory_fraction(0.12)`（JAX 侧 0.18），重启后正常服务。

**编码批大小与训练/部署一致性**（`outputs/m3/rd_single_vs_batch.json`、`service_vs_offline.json`）
- 服务每次只编码一个观测（batch 1）；M2 的离线编码是 batch 64（右侧 padding）。同一模型、同一输入，batch 1 与 batch 64 的向量余弦中位数 0.99884（最小 0.99749），但同阶段 top-1 只有 96.5% 相同、top-3 集合 91.0% 相同（相近条目之间的排序对 bf16 数值差敏感）。为了让训练时 K 的上下文和闭环时 K 用同一种编码过程，查询侧（policy 与 probe）改用 batch 1 重新编码（`scripts/m2_encode_b1.sh`），库向量（训练和服务共用的同一份文件）保持 batch 64；batch 64 的查询向量和由它得到的检索结果移到 `data/rd/b64/`、`data/retrieval/b64/` 留作对照。这一步在冻结计划和任何训练之前完成。
- 重编码后（04:09）：训练上下文重算（`data/retrieval/policy_*`，K top-1 同任务 99.998%，与 batch 64 版本相比 top-1 相同 96.1%、top-3 集合相同 91.8%；R、G 逐位不变）；probe 重算；全部 31 个测试重跑通过（`logs/m3/tests_prefreeze.log`）；**服务对 100 个 policy 查询返回的向量与训练用的离线 batch-1 向量逐位相同（最大差 0），top-3 100% 相同**（`outputs/m3/service_check.json`）。M2 表里的探针数字以重算后的 `outputs/m2/probe_stats.json` 为准（见 M5 报告）。
- 记一笔：04:10 我在等待命令里用了 `pgrep -f "psr.retrieve policy"`，匹配到了等待命令自己，空等到 10 分钟超时；两个检索任务 04:10 就已完成。

**冻结计划**（04:26，`scripts/freeze_plan.py`，`outputs/frozen_plan.json`；只此一次，文件已存在时脚本拒绝覆盖）
- 规则（第 8.2 节）：按实测 s/步（B 1.401、G 1.903、R 1.385、K 1.378），四轮训练每轮取两者中较慢者，另计每次 0.15 h 编译/加载/存检查点，加评测估计 6 h、报告 4 h：S = 20000 时训练 37.1 h，预计全部结束 2026-12-13 03:41，在 72 h 预算（至 2026-12-14 01:46）内 → **S = 20000**（每个模型约 4.4 遍 policy 查询）。
- 冻结内容：S 20000、batch 32、4 卡 FSDP、AdamW（CF* 默认）、无 EMA、cosine warmup 1000 / 峰值 2.5e-5 / 末值 2.5e-6、每 2000 步存、保留中点 10000 和最终 19999、评测一律用 19999；四个模型配置、种子 42/43（exp `run` / `s43`）；排程 B42/G42 → R42/K42 → B43/G43 → R43/K43；库、阶段定义（`psr_stage_v1`、确认 3 步、回退 10 步、plans sha256）、评测协议、GPU（评测用 0–5、7，每卡 3 进程）、全部格子（val 320 + 最终 11,000 次，cells sha256）；代码提交 `344406a`（`psr_m1-1-g344406a`）、openpi `215abfb`、layout_lib `5d22a59`；20 个数据文件的 sha256。
- `scripts/verify_frozen.py` 当场自检通过（数据 hash 全同、代码干净、格子与 11,000 次一致）；正式评测前 pipeline 会再跑一次。

**训练流水线启动**（04:27:18）
- `setsid nohup bash scripts/pipeline.sh >> logs/pipeline.log 2>&1 < /dev/null &`：主机 5sc59-worker-0，pipeline pid / pgid 1954026。第 1 轮 `psr_b run`（种子 42，GPU 0–3，训练进程 1954059）、`psr_g run`（种子 42，GPU 4–7，1954064）：`python -m contextflow.train --config psr_<m> --exp_name run --seed 42 --fsdp_devices 4 --num_train_steps 20000 --resume`，日志 `logs/train/psr_<m>_run.log`，检查点 `outputs/checkpoints/psr_<m>/run/`，每步实际查询编号 `outputs/train_logs/psr_<m>/run/`。代码 `psr_m1-1-g344406a`，JAX 环境版本见 M0。
- 流水线之后自动：四轮训练（每轮两个都到 19999 才进入下一轮，失败时 `--resume` 重试一次）→ `scripts/check_training.py`（检查点、非有限值、每步查询编号完整、同种子四个模型的查询流逐位相同）→ 起 7 个检索服务 → 工程 val 320 次 → `verify_frozen.py` → M4 按 main、train、l0、l10、support、nofilter、nodemo 的顺序。训练期间不跑评测。
- 04:36 核对：4 个测速运行（种子 42）实际喂入的查询编号（`outputs/train_logs/psr_<m>/speed200/query_ids_000000_000199.npy`，200 × 32）B、G、R、K **逐位相同**，共 6,400 个不同查询。
- 04:37 打开文件审计（`logs/audit/`）共 30 条，全部是 03:41 那次误写到 `/outputs/m3/smoke_held` 的 10 个评测进程（`.claim`/`.tmp`/结果文件），没有一条打开旧 shared 目录；这 30 条移到 `logs/m3/audit_root_outputs_incident/`。
- 报告生成代码 `scripts/report/`（`load.py` 读格子并做失败分解，`analysis.py` 配对统计，`results.py` 结果图，`figs_method.py` 方法图，`make_report.py`、`report_md.py` 生成 REPORT），在冒烟结果上跑通后删掉了测试产物；图里的中文用 `/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf` 作后备字体。
- 写入检查（`scripts/find_writes.sh .stamps/m0_start`，04:29–04:49，`logs/m0/find_writes_until_m3.txt`）：`$CF`、`$CI`、`$IV`、relayout、layout_test、embodied_icl、icl、cf_official、demo_swap、vlm_critic、critic、reports、paper_icml2027、conda_envs、`$SH`、`~/.cache`、`~/.nv`、`~/.triton` **都是 0 个**；`/tmp` 只有目录本身的 mtime。容器根目录 `/outputs`、`/logs` 那次误写见上（已移入 `$PSR`）。
- 05:00 第 1 轮进度：B 第 1,430 步（1.4 s/步，loss 0.126），G 第 1,060 步（1.8 s/步，0.139）。
- 12:21 `psr_b run`（B42）训完：7.9 h，平均 1.42 s/步，第 19,600 步 loss 0.046；保留检查点 10000 / 19999；查询编号日志覆盖第 0–19999 步（10 个文件）。G42 同时在第 14,850 步（1.94 s/步）。B 的 GPU 0–3 按既定排程空等 G42 结束（不提前开始第 2 轮，也不在训练期间评测）。
- 15:11 `psr_g run`（G42）训完：10.7 h，约 1.94 s/步，最后 loss 约 0.049；`r1_train` 完成。15:11:16 第 2 轮开始：`psr_r run`（R42，GPU 0–3）、`psr_k run`（K42，GPU 4–7）。
- 22:55 第 2 轮完成：R42 / K42 各 7.7 h（约 1.39 s/步），最后 loss R 0.045、K 0.053。22:55:34 第 3 轮开始：`psr_b s43`（B43，GPU 0–3）、`psr_g s43`（G43，GPU 4–7）。
- 23:05 种子 42 的四个完整训练（20,000 步 × 32）实际喂入的查询编号逐位相同（B = G = R = K），覆盖第 0–19999 步无缺失，146,036 个查询全部出现过。
- 06:37 B43 训完（7.7 h，最后 loss 约 0.043）；G43 07:06 在第 16,100 步。
- 09:04 第 3 轮完成（G43 10.2 h，最后 loss 约 0.052）。09:04:40 第 4 轮开始：`psr_r s43`（R43，GPU 0–3）、`psr_k s43`（K43，GPU 4–7）。
- 16:51 第 4 轮完成（R43 / K43 各约 7.8 h）。`scripts/check_training.py`（`outputs/m3/training_check.json`）：**8 个运行全部通过**——中点 10000 与最终 19999 检查点都在，日志 0 个非有限值，每步查询编号覆盖第 0–19999 步、146,036 个查询全部出现；种子 42 的 B/G/R/K 四条查询流逐位相同，种子 43 的四条也逐位相同，两个种子之间不同。第 0 步 → 最后 1000 步平均 loss：B42 0.637 → 0.047、G42 0.657 → 0.049、R42 0.658 → 0.046、K42 0.656 → 0.053、B43 0.899 → 0.044、G43 1.068 → 0.052、R43 0.978 → 0.047、K43 0.992 → 0.056（训练 loss 只作记录，不用于选择）。
- 16:51 起 7 个检索服务（GPU 0–5、7）。**工程 val**（16:51–16:58，64 格 320 次，训练任务 × 初始状态 40–44，训练库，每卡 3 进程）：B 34/40、37/40；G 33/40、32/40；R 26/40、34/40；K 35/40、31/40（种子 42、43）。四个模型都能正常完成闭环；R/K 每次查询都重新检索（刷新率 100%）。只记录，没有据此改变任何设置。
- 16:58 `verify_frozen.py`（`outputs/m4/frozen_check.json`）：20 个数据文件 sha256 与冻结时相同、代码 HEAD = 冻结提交 `344406a` 且工作区干净、算法文件无改动、格子与 11,000 次一致、8 个最终检查点都在 → 16:58:44 开始 M4（main → train → l0 → l10 → support → nofilter → nodemo）。
- 17:00 记一笔：给任务仓库打了 `psr_m3`；也给代码仓库在同一提交 344406a 打了 `psr_m3`，随即删掉（17:01），因为评测进程按 `git describe` 记录代码版本，评测期间改 tag 会让同一提交出现两种版本串。核对：已完成的 80 个结果文件全部记的是 `psr_m1-1-g344406a`。代码仓库的 `psr_m3` 在 M4 结束后再打。
- 18:59 **发现并修正一个流水线错误**：工程 val 与训练任务抽查用了同名格子（`psr_<m>_s<seed>_train`，TS1/TS2/TO1/TO2 两者都有），val 的 5 次结果文件（初始状态 40–44）让 `run_cells.sh` 以为训练抽查的 32 格已完成，`m4_train` 0 秒就被标成完成。处理：核对 `outputs/eval/psr_*_train/` 下 64 个结果全部是 `init_offset 40, num_trials 5`（val），整体移到 `outputs/val/`，删除 `outputs/pipeline/m4_train.done`；运行中的 `pipeline.sh` 不改（bash 边执行边读脚本），等它做完 l0 → nodemo 后单独补跑训练抽查 32 格（同样 STEP 19999、每卡 3 进程、同一冻结代码）。顺序因此变为 main → l0 → l10 → support → nofilter → nodemo → train；预算充足，所有格子都会做，不涉及第 9.3 节的取舍，也不改变任何一格的配置或结果。
