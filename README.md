# Zero-WAM 工作区

论文：[Zero-WAM (arXiv:2608.26103)](https://arxiv.org/abs/2608.26103)，代码：<https://github.com/robbyant-research/Zero-WAM>

所有运行环境、模型、数据和缓存都放在本目录下。

## 目录

| 路径 | 内容 |
| --- | --- |
| [12 月 22 日 · 联合视频策略交付与四机指令](joint_video_1222/README.md) | 单检查点联合训练与冷启动工程证据已归档；纯视频、子任务执行和交互重试的正式闭环验收待完成 |
| [第六轮 · 四机 Goal、结果与启动指令](failure_history_calibration/README.md) | 冻结 E51-H，分别检验旋转幅度、留出任务、执行增益与延迟、低开销纠偏；结果已归档 |
| [第五轮 · 四机机制实测](fh_mechanism_20261216/README.md) | ±37° 下的表征探针、历史干预、跨任务历史和闭环转向校准 |
| [failure_history_switch/runs/switch_v1/CONCLUSION.md](failure_history_switch/runs/switch_v1/CONCLUSION.md) | Failure History 历史切换与模态消融：90 个初态、13 组条件和 4 项跨卡复核，含中文结论、图表和完整结果包 |
| [failure_history_temporal/runs/temporal_v1/CONCLUSION.md](failure_history_temporal/runs/temporal_v1/CONCLUSION.md) | Failure History 历史长度与片段位置消融：验证与正式评测各 90 个查询条件，含中文结论、图表和结果包 |
| [failure_history_45/RESULTS.md](failure_history_45/RESULTS.md) | Failure History ±45° 反事实实验：8×H20 完成 90 个初态、五组对照和 4 项跨卡复核，含中文报告与原始结果 |
| `Zero-WAM/` | 官方仓库 @ `08e2c4a`（`$PROJECT_ROOT`），代码未改动 |
| `Zero-WAM/checkpoints/zero-wam-pretrain/` | 预训练模型（后训练的起点），HF rev `7040c41` |
| `Zero-WAM/checkpoints/zero-wam-posttrain-robotwin/` | 官方 RoboTwin 后训练模型（评测用），HF rev `07ee865` |
| `Zero-WAM/data/HumanGen/` | HumanGen 的 RoboTwin ICL 子集（`icl_configs`、`robotwin_data`、`human_latents/robotwin`），HF rev `971d12e` |
| `RoboTwin/` | RoboTwin 2.0 @ `2eeec322`（`$ROBOTWIN_ROOT`），含 assets、`envs/curobo`（v0.7.8），以及 Zero-WAM 修改后的两个成功判定 |
| `conda_envs/zero-wam/` | 训练 / 推理服务 / 测试：Python 3.10.22，torch 2.9.0+cu126，flash-attn 2.8.3，diffusers 0.36.0，transformers 4.55.2，lerobot 0.3.3 |
| `conda_envs/robotwin/` | 仿真评测客户端：Python 3.10.22，torch 2.4.1+cu121，sapien 3.0.0b1，mplib 0.2.1，cuRobo 0.7.8 |
| `conda_envs/cuda-12.6-toolchain/` | nvcc 12.6，只用来编译 CUDA 扩展（本机 `/usr/local/cuda` 是 11.8） |
| `env.sh` | 环境激活脚本 |
| `scripts/` | 下载、编译、测试、冒烟验证脚本 |
| `env_lock/` | 两个环境的 `pip freeze`、安装时用的依赖清单、工具链的 conda 包列表 |
| `outputs/`、`logs/`、`.cache/` | 运行输出、日志、pip/HF/triton/inductor 缓存 |

## 激活环境

```bash
source /high_perf_store3/users/fuhu/zero-wam/env.sh            # zero-wam 环境：训练、推理服务、测试
source /high_perf_store3/users/fuhu/zero-wam/env.sh robotwin   # robotwin 环境：仿真客户端
```

`env.sh` 会设置 `PROJECT_ROOT`、`ROBOTWIN_ROOT`、`ZW_PRETRAIN`、`ZW_POSTTRAIN`，并把 HF / pip / triton / inductor 缓存指向 `.cache/`。
它不设置 `MODEL_PATH`，需要在每条命令里指定（训练用 `$ZW_PRETRAIN`，评测用 `$ZW_POSTTRAIN`）。
原因是 `tests/test_training_alignment.py` 会检查训练配置的默认模型路径。

## 测试

```bash
bash scripts/run_tests.sh          # GPU=0 可指定显卡
```

脚本分两部分运行：

1. 在 zero-wam 环境里执行 `pytest tests`，共 68 个用例，其中 2 个需要 GPU（flex attention）。
2. 在 robotwin 环境里执行 `evaluation/robotwin/test_render.py`，检查 SAPIEN/Vulkan 渲染。

README 里写的 `python -m pytest -q` 从仓库根目录运行时，也会收集 `test_render.py`。这个文件依赖 sapien，而 sapien 只装在 robotwin 环境里，所以把它拆出来单独运行。

## 后训练（README "Robotwin-only Post-training"）

```bash
source env.sh && cd $PROJECT_ROOT
MODEL_PATH=$ZW_PRETRAIN ZERO_WAM_SAVE_ROOT=/path/to/output \
NGPU=8 DATASETS="robotwin:1.0" bash script/train.sh --init-worker 1
```

冒烟验证：`STEPS=10 bash scripts/smoke_train.sh`，跑 8 卡 10 步并保存一次 checkpoint。

checkpoint 只包含 `transformer/`。要用推理服务评测，需要组一个模型根目录，`vae/`、`text_encoder/`、`tokenizer/` 链接到 `$ZW_PRETRAIN` 下的同名目录：

```bash
M=/path/to/eval_model && mkdir -p $M
ln -s /path/to/output/checkpoints/checkpoint_step_N/transformer $M/transformer
for c in vae text_encoder tokenizer; do ln -s $ZW_PRETRAIN/$c $M/$c; done
```

## 多节点训练

`scripts/launch_multinode.sh` 读取平台注入的 `MLP_WORKER_NUM`、`MLP_ROLE_INDEX`、`MLP_WORKER_0_HOST`、`MLP_WORKER_0_PORT`，在每个节点上启动 torchrun。平台会在每个 worker 上执行同一条入口命令，所以只用入口命令就能启动。

新建任务时：

- **实例配置**选 PyTorch DDP，worker 的实例数填节点数（比如 2），实例规格和现在一样（8×H20）。
- **镜像**和现在这个任务一样。
- **共享文件存储**保留 vePFS 的 `/high_perf_store3/users`（读写），环境、模型、数据和输出都在这里面。
- **入口命令**：

```bash
bash -lc '
cd /high_perf_store3/users/fuhu/zero-wam
bash scripts/launch_multinode.sh check && \
RUN_NAME=mn2_robotwin_${MLP_TASK_ID} bash scripts/launch_multinode.sh train --num-steps 25000
'
```

`check` 约 1 分钟，检查 NCCL 连通性和带宽，失败时任务直接结束，不会进入训练。`RUN_NAME` 用了任务 ID，所有 worker 一致，不同任务之间也不会重名。

**表单里的环境变量留空就行。** 节点数、节点编号、主节点地址来自平台注入的 `MLP_*` 变量；RDMA 相关的 `NCCL_*` 变量由平台设置；Python 环境、缓存路径和离线开关（`HF_HUB_OFFLINE` 等，和本开发任务的 `~/.bashrc` 一致）由 `env.sh` 和启动脚本设置。不要在表单里设 `MODEL_PATH`、`DATASETS`、`RUN_NAME`、`NNODES`、`NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`、`NGPU`、`CUDA_VISIBLE_DEVICES`，脚本会读取这些名字，设了会改变行为。

**RDMA**：表单里没有单独的开关，任务里有没有 RDMA 设备，`check` 会直接显示。

- 有 RDMA 时 `/dev/infiniband` 存在，平台的 bashrc 会设置 `NCCL_IB_HCA`、`NCCL_IB_GID_INDEX` 等变量；脚本发现没设置时会调用同一个平台脚本补上。
- 现在这个开发任务没有 `/dev/infiniband`。没有 RDMA 时 NCCL 只能走 eth1 上的 TCP，而 FSDP 每步要在节点间传约 86 GB（两次 bf16 参数 all-gather 加一次 fp32 梯度 reduce-scatter），很可能比单机还慢。所以脚本在多节点又没有 RDMA 时直接退出，日志里会写明原因，`ALLOW_NO_RDMA=1` 可以强制运行。

**看 `check` 的输出**：

- `world=` 等于节点数×8，主机数等于节点数。
- `Assigned NET plugin` 后面是 `IBext` 或 `IB` 表示走 RDMA，`Socket` 表示走 TCP。镜像里带了 nccl-rdma-sharp-plugins（`LD_LIBRARY_PATH` 里的 `libnccl-net.so`），NCCL 2.27 会以 v6 接口加载它。如果 `check` 报插件相关的错误，在入口命令里加 `export NCCL_NET_PLUGIN=none`，改用 NCCL 自带的 IB 传输。
- 每步通信时间的估算。本机单节点（NVLink）实测 0.2 秒/步，训练计算约 7.7 秒/步。多节点时估算超过 3 秒，`check` 会判定失败，任务不会进入训练（阈值用 `NCCL_CHECK_MAX_STEP_COMM_S` 调）。

**日志和输出**：

- 平台日志页能看到每个节点 local rank 0 的标准输出，`$MLP_LOG_PATH` 下也有一份 `zero-wam_*.log`。
- 所有 rank 的输出都在 vePFS 上：`logs/torchrun/<RUN_NAME>_<mode>_node<k>/.../attempt_0/<local_rank>/{stdout,stderr}.log`。某张卡出错时，可以在现在这个开发任务里直接看。
- checkpoint 只由全局 rank 0 写到 `outputs/train_multinode/<RUN_NAME>/checkpoints/`。
- 训练不能续训，代码不保存优化器状态。目录里已有 checkpoint 时，脚本拒绝启动，免得重跑或平台自动重试从第 0 步开始覆盖它们。确实要覆盖就设 `OVERWRITE=1`。

**步数**：每张卡每步固定 1 个样本，N 个节点每步处理 8N 个样本，一个 epoch 约 2149/(8N) 步。2 个节点的 25,000 步和单机 50,000 步看的数据一样多。脚本不改学习率，需要时在入口命令里加 `--learning-rate`。

可覆盖的变量：`NNODES`、`NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`、`NGPU`、`MODEL_PATH`、`DATASETS`、`ZERO_WAM_SAVE_ROOT`、`OVERWRITE`、`ALLOW_NO_RDMA`。

## DPT 数据工具（Zero-WAM 分支 `dpt-icl`，尚未提交）

用于“人类示范 + 同一场景的失败尝试 → 专家轨迹”的数据。

| 文件 | 作用 |
| --- | --- |
| `Zero-WAM/evaluation/robotwin/eval_multi_attempt.py` | 同一个 seed 上重复尝试 K 次（每次重置策略、不带历史），保存每次尝试；可在专家可解性检查时顺便录下专家轨迹（`--record_expert`） |
| `Zero-WAM/evaluation/robotwin/attempt_record.py` | 尝试的保存格式；`python -m evaluation.robotwin.attempt_record <save_root>` 输出探针统计 |
| `Zero-WAM/evaluation/robotwin/mock_policy_server.py` | CPU 假策略服务，用来测流程 |
| `Zero-WAM/script/convert_robotwin_expert.py` | RoboTwin 专家 HDF5 → Zero-WAM 训练格式；`verify-released` 与已发布数据比对 |
| `scripts/run_multi_attempt.sh` | 多卡启动，每张卡一个策略服务和一个客户端 |

```bash
# 探针实验：5 个训练任务 × 10 个场景 × 4 次
GPUS=0,1,2,3,4 TASKS="place_a2b_left stack_blocks_two place_shoe move_can_pot blocks_ranking_rgb" \
ATTEMPTS=4 NUM_SCENES=10 SAVE_ROOT=outputs/dpt_probe/run1 bash scripts/run_multi_attempt.sh

# 流程测试：假策略（仿真仍要一张卡）
MOCK=1 GPUS=0 TASKS=adjust_bottle ATTEMPTS=2 NUM_SCENES=1 SAVE_ROOT=outputs/dpt_mock_test bash scripts/run_multi_attempt.sh

# 专家轨迹转成训练格式（指令自动从同一场景的 attempt_0/meta.json 读取）
cd Zero-WAM && python script/convert_robotwin_expert.py convert \
  --episodes ../outputs/dpt_probe/run1/place_shoe/seed_*/expert/data/*.hdf5 \
  --out-dir data/DPT/robotwin_expert/place_shoe-dpt
```

输出布局：`<save_root>/<task>/seed_<seed>/attempt_<k>/`（`meta.json`、`trajectory.npz`、三路相机 mp4、`first_frame.png`），专家在 `<save_root>/<task>/seed_<seed>/expert/data/`。数据 seed 默认从 50000 开始，评测用的 seed 在 100000 以上。

探针统计里看三项：
- `resample@k`：不带历史重试 k 次的成功率，是之后方法要超过的基线。
- `fail/mixed/succ`：总是失败、时好时坏、总是成功的场景数。
- 失败路径距离“同场景/跨场景”的比值：明显小于 1，说明同一场景的失败是可重复的，历史才可能有用。

### 在另一台 8 卡机器上一次跑完（`scripts/dpt_probe_jobs.sh`）

给挂着同一个 vePFS 的空闲 8 卡机器用（为 t-20261118145657-2fbdd 写的）。在那台机器上：

```bash
bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh          # 后台启动，可关终端
bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh status   # 进度，任何机器都能看
bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh stop     # 停止，在运行它的机器上执行
```

依次执行：
1. `preflight`：GPU 空闲（每卡至少 80 GB 空余）、文件齐全、两个环境能用 CUDA、SAPIEN 能渲染。
2. `mock`：假策略跑 adjust_bottle 1 个场景 × 2 次，检查尝试和专家 HDF5 都写出来了。
3. `mock_convert`：把 `mock` 录的专家轨迹转成训练格式。
4. `probe`：官方 posttrain 模型，8 个训练任务各 10 个场景 × 4 次，一张卡一个任务，输出 `outputs/dpt_probe/run1`。
5. `probe_convert`：探针录到的专家轨迹转成训练格式，输出 `outputs/dpt_probe/run1_expert_lerobot`，`meta/sources.jsonl` 记录每条对应的 HDF5。

前两步不通过就不会开始探针；两个转换步骤失败只报告。日志和状态在 `logs/jobs/dpt_probe_run1/`。已完成的步骤重跑时跳过，探针按尝试断点续跑。

## RoboTwin 评测

单卡单任务冒烟验证：启动推理服务，再跑仿真客户端，结束后自动停掉服务。

```bash
GPU=0 bash scripts/smoke_eval.sh place_empty_cup 1     # 任务名  episode 数
```

完整 8 卡评测（7 个 unseen 任务，每个 100 次，协议与官方 `run_icl_eval.sh` 相同）：

```bash
MODEL_PATH=$ZW_POSTTRAIN ICL_CFG=5 TARGET_TEXT_CFG=-1 SEED=0 TEST_NUM=100 \
SAVE_ROOT=/path/to/eval_results bash scripts/run_icl_eval.sh
```

每个任务的成功率写在 `$SAVE_ROOT/stseed-*/metrics/<task>/res.json`。

官方的 `evaluation/robotwin/run_icl_eval.sh` 在同一个 shell 里启动服务端和客户端，两端用的是 PATH 里同一个 `python`。
这里服务端和客户端在两个不同的环境里，所以改用 `scripts/run_icl_eval.sh`。
它在 zero-wam 环境里调用官方的 `launch_server_multigpus.sh`，在 robotwin 环境里调用官方的 `launch_client_multigpus.sh`。
推理服务监听 `0.0.0.0`（`wan_va/configs/shared_config.py`）。

### 多个 checkpoint 对比（`scripts/eval_ckpt_compare.sh`）

同样的服务端、客户端和设置（`ICL_CFG=5`、`TARGET_TEXT_CFG=-1`、`SEED=0`，各模型从同一个 seed 开始），每个任务默认 20 次，用来筛 checkpoint。
评测前专家要先在每个 seed 上规划一遍，失败就跳过这个 seed；专家规划在不同运行之间不完全可复现，所以各模型跑到的 seed 会有几个不同，策略采样也没有固定随机种子。比较时只用各模型共有的 seed。
8 张卡共用一个作业队列；同一张卡上连续的作业是同一个模型时，推理服务不重启。

```bash
bash scripts/eval_ckpt_compare.sh          # 后台启动，可关终端
bash scripts/eval_ckpt_compare.sh status   # 各模型各任务的成功数和平均值，任何机器都能看
bash scripts/eval_ckpt_compare.sh stop     # 停止，在运行它的机器上执行
```

默认比较官方 posttrain、sn8 的 30k/40k、mn3 的 17k/28k，用 `MODELS="label=路径 ..."` 换模型。
路径可以是模型根目录，也可以是训练 checkpoint 的 `transformer/`（自动链接 pretrain 的 vae、text_encoder、tokenizer）。
默认每个 (模型, 任务) 是一个作业，单个模型最慢的任务要跑 7 个多小时。
只测一个模型时，用 `SEEDS_FROM=<之前的 JOB>:<label>` 沿用那次评测里这个模型用过的 seed，每个任务拆成每 `SHARD` 个（默认 2）连续 episode 一个作业，分到所有卡上。
作业只告诉客户端起始 seed 和个数：如果其中某个 seed 这次专家规划失败，作业会顺延到下一个 seed，和下一个作业重复。`ckpt_compare_run2` 的 140 个 episode 里有 6 个 seed 跑了两次、6 个没跑，比较时要按 seed 去重：

```bash
JOB=ckpt_compare_run2 SEEDS_FROM=ckpt_compare_run1:official MODELS="mn3_35k=<checkpoint>/transformer" \
bash scripts/eval_ckpt_compare.sh          # 查看进度时也要带上同样的 JOB 和 MODELS
```

结果在 `outputs/ckpt_compare/<JOB>/<label>/stseed-<作业的第一个 seed>/metrics/<task>/res.json`，日志和状态在 `logs/jobs/<JOB>/`。
已完成的作业重跑时跳过，中断的作业从它的第一个 episode 重跑。

## 与官方安装步骤的差异

- **`requirements.txt` 不能原样解析**：`lerobot==0.3.3` 要求 `torch<2.8`，与 `torch==2.9.0` 冲突。处理方式：
  - lerobot 用 `--no-deps` 安装，它的其余依赖单独安装。
  - `pip check` 只会报 lerobot 声明的 torch/torchvision/torchcodec 冲突。
  - torchcodec 没有装，因为 Zero-WAM 的数据集代码固定使用 pyav。
- **flash-attn 2.8.3**：官方没有 torch 2.9 的 wheel，用 `scripts/build_flash_attn.sh` 从源码编译（sm80/sm90）。wheel 保存在 `.cache/wheels/`。
- **RoboTwin**：
  - 跳过已废弃的 `azure==4.0.0` 元包，描述生成用到的 `azure-ai-inference` 已安装。
  - 跳过 pytorch3d，它只用于点云采样，评测只用 RGB。
  - cuRobo 固定为 v0.7.8，v0.8.0 起是 cuRoboV2 重写版。
  - cuRobo 安装时会把 scipy 升级，之后已恢复为 RoboTwin 要求的 `scipy==1.10.1`，同时使用 `scikit-image==0.24.0`、`warp-lang==1.12.0`。
  - `setuptools==69.5.1`，因为 sapien 需要 `pkg_resources`。
  - 已按 `_install.sh` 修改 sapien 的 `urdf_loader.py` 和 mplib 的 `planner.py`。
  - 已按 Zero-WAM `INSTALL.md` 替换 `envs/move_stapler_pad.py` 和 `envs/stamp_seal.py`，原文件备份为 `*.upstream`。
- **RoboTwin assets**：从本机 `/high_perf_store3/users/fuhu/robotwin2_offline/assets` 复制。
  - 三个 zip 的 sha256 与 HF `TianxingChen/RoboTwin2.0` 在 `981c92aa34`（2026-09-14，Zero-WAM 发布时）的版本一致。
  - 之后 HF 上只有一次更新（2026-09-22），只改了 `embodiments.zip`。按提交说明，这次更新是把其他机械臂的 cuRobo 加速度/jerk 上限统一成 aloha-agilex 的值。
- **模型下载**：两个模型的 `text_encoder/`、`tokenizer/`、`vae/` sha256 完全相同，所以只下载一次，再复制到 posttrain 目录。所有文件都用 `scripts/verify_hf_download.py` 按 sha256 校验过。

## 已验证（2026-11-18）

| 项目 | 结果 |
| --- | --- |
| `scripts/run_tests.sh` | `tests/` 68 个全部通过（含 2 个 GPU 用例），`test_render.py` 输出 Render Well |
| RoboTwin `script/test_render.py` | Render Well（H20 + NVIDIA Vulkan） |
| 下载校验 | 两个模型（各 37.06 GB）和数据子集（18,745 个文件，22.39 GB）全部按 sha256 校验通过 |
| 文本编码器 | 对空 prompt 重新编码，与仓库自带的 `empty_text_emb.pt` 完全一致（max diff 0） |
| 后训练冒烟 | 8×H20 跑 10 步，从 pretrain 起训。43 个训练任务、2149 个样本，loss 正常（latent ≈ 0.23，action ≈ 0.005），稳定后每步约 7 s，保存 checkpoint 正常（22 GB，可以重新加载） |
| 8 卡评测 | `scripts/run_icl_eval.sh`，`TEST_NUM=2`，16 个 episode 成功 9 个：place_empty_cup 3/4，stack_blocks_three、place_object_scale、stamp_seal、open_microwave、place_bread_basket 各 1/2，move_stapler_pad 0/2 |
| 多节点启动脚本 | 本机把 8 张卡拆成两个 4 卡“节点”，按入口命令的流程跑 `check && train`（两个 torchrun，`--nnodes 2`，两个阶段用同一个 master 端口）：检查通过，训练 3 步正常（world size 8，数据索引缓存命中）。真实跨机 RDMA 没测过，这个任务只有一个 worker 且没有 RDMA |

8 卡评测的样本量很小，只能说明流程跑通、模型表现正常，不能代替论文里 100 次的结果。

日志里有两类 Traceback 属于正常情况：

- 客户端里的 `AssertionError: target_pose cannot be None`：RoboTwin 先用 expert 检查当前 seed 是否可解，检查失败就跳过这个 seed。
- 服务端退出时的 SIGTERM 栈：评测结束后脚本主动停掉服务产生的。

## 网络

- 本机只能通过 `127.0.0.1:18080` 隧道访问外网，总带宽约 5 MB/s。`huggingface.co` 访问不了，统一用 `hf-mirror.com`，`env.sh` 已设置 `HF_ENDPOINT`。
- 火山内网 PyPI 镜像 `mirrors.ivolces.com` 可以直连，速度很快。`env.sh` 已设置 `PIP_INDEX_URL`，并把它加进 `no_proxy`。
- **`env.sh` 把 `0.0.0.0` 加进了 `no_proxy`，这一步是必须的。** RoboTwin 客户端连接的是 `ws://0.0.0.0:<port>`，而 websockets 15 会读取 `http_proxy`。不加的话，客户端会把本机连接发到代理上，一直卡在 "waiting for server"，日志里也看不到报错。不通过 `env.sh` 启动客户端时，要自己设置 `no_proxy`。
- 全局环境变量里有 `HF_HUB_OFFLINE=1`，运行时不会联网。下载新文件时需要临时设成 `HF_HUB_OFFLINE=0`，可以参考 `scripts/download_assets.sh`。
- HumanGen 的预训练 ICL 数据（agibot/robocoin/robomind/interna1/oxe，用于联合训练）**没有下载**。需要时运行 `hf download`，参考官方 README。
