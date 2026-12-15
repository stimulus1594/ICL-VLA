# ici_vla：执行记录（r5hcz）

任务书 `$IV/GOAL.md`。时间都是 UTC，主机 `t-20261202200040-r5hcz-worker-0`（下称 r5hcz）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$IV=$ZW/ici_vla`，`$PC=$ZW/pi0_check`，`$PA=$PC/A`，`$PB=$PC/B`，`$LT=$ZW/layout_test`，`$VB=$ZW/vlm_critic/B`，`$LR=/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot`（LeRobot 的 LIBERO 数据；17:3x 之前代码里用的是旧软链接，见 M1 的“$LR 的路径”），`$SH=/high_perf_store3/evad-autolabeling/fuhu/shared`。

## M0 环境检查（2026-12-08 06:53 – ）

**机器**（`logs/m0/gpus.txt`、`logs/m0/disk.txt`、`logs/m0/network.txt`）
- `hostname`：`t-20261202200040-r5hcz-worker-0`。8 张 **NVIDIA H20**，每张 97,871 MiB，驱动 535.261.03（`nvidia-smi` 显示 CUDA 12.2）。CPU Intel Xeon Platinum 8457C，180 核；内存 1,882 GB；Ubuntu 20.04.5，内核 5.4.250。
- GPU 空闲（06:53:54 和 08:2x 两次 `nvidia-smi`）：每张卡 3 MiB、利用率 0%，`--query-compute-apps` 没有进程。容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 735，`--auto-pause --process-scope nvml`）在，不算占用。
- 本机另一个 kiro-cli 会话：tmux `icl`（12-02 16:25 建），窗格里是 `kiro-cli --resume-id sess_4db9…`（pid 1935434），没有 GPU 进程。没有动它。
- 磁盘：`$IV` 所在的 vePFS 9.7 PB，剩 2.3 PB；根目录 overlay 剩 757 GB。
- 网络：hf-mirror.com 200；火山引擎 PyPI 镜像 `mirrors.ivolces.com` 直连 200；pypi.org、github.com 走代理（127.0.0.1:18080）能通；huggingface.co 不通。

**渲染自检**（08:1x，`logs/m0/render_check.log`、`outputs/m0/render_check.json`）
- `source $IV/env_client.sh; cd $IV/clones/pb_code; python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7`：8 张卡都是 `top_sum` **17989059**、`wrist_sum` **18617173**（top_std 50.26、wrist_std 63.29，均值 119.51 / 123.68），`all GPUs rendered identical frames: True`，和任务书给的 H20 预期值相同。
- 这次用的是 `$SH` 的 LIBERO（`libero.libero.__file__` = `$SH/libero/LIBERO/libero/libero/__init__.py`）和 `$IV/libero_config/config.yaml`（`get_libero_path('bddl_files')` = `$SH/libero/LIBERO/libero/libero/bddl_files`）。

**LIBERO 配置** `$IV/libero_config/config.yaml`：照 `$ZW/icl/libero_config/config.yaml` 的 5 个键，把旧前缀 `/high_perf_store3/users/fuhu/shared` 换成 `$SH`（`benchmark_root` → `$SH/libero/LIBERO/libero/libero/benchmark`，`bddl_files`、`init_states`（`init_files`）、`datasets`、`assets` 同理）。`datasets` 目录在新旧两处都不存在，LIBERO 每次读配置时打印一条 warning，评测用不到它。

**克隆**（08:1x，`--no-hardlinks`，push 地址都改成 `DISABLED_no_push`；克隆前后源仓库 `.git`、`index`、`refs/heads` 的 mtime 不变：`logs/m0/src_git_mtime_{before,after}.txt`）
- `$IV/clones/pb_code`：`$PB/code` 的 tag `pc_b_m1` = c000691d02ef6924f2125df334a1bff38c0127e8，开分支 `ici_vla`。
- `$IV/clones/layout_lib`：`$LT` 的 tag `layout_m1` = 5d22a59d36930b696377c75496705edb6e49cf4c，detached HEAD。
- `$IV/clones/pa`：`$PA` 当前的 HEAD = 149cd9c7293f268b5ddf811cbc7a653abbcb72a3（`pc_a_m1-5-g149cd9c`，工作区干净），开分支 `ici_vla`。
- `$IV/third_party/vla0`：`github.com/NVlabs/vla0` 的 HEAD = b78db19eda67b02844fe82b8929e1f94de7f2dcc（"Update README.md"）。子模块（RoboVerse 下的 lerobot）没有拉，用不到。
- **旧 shared 路径**：克隆里写死 `/high_perf_store3/users/fuhu/shared` 的文件：
  - `pb_code`：13 个文件（`openpi_icl/config.py`、`contextflow/config.py`、`contextflow/policy.py`、`contextflow/prep_data.py`、`libero_icl/report.py` 等，本任务都不导入）。在分支 `ici_vla` 上整体替换成 `$SH`，提交 35227af。本任务从 pb_code 只导入 `libero_icl.common`、`libero_icl.eval_libero`、`libero_icl.regenerate`、`contextflow.render_check`。
  - `pa`：`env_client.sh` 一处，分支 `ici_vla` 上替换，提交 6e98254（这个克隆只用来参考和复制 `lib/pc_eval.py`、`lib/pc_client.py`）。
  - `layout_lib`：`env_cf.sh`、`env_vid.sh`（不用）。为了不改 `layout_m1` 的内容（`layout_eval.VERSION` 仍是 `layout_m1`），用 sparse checkout 把这两个文件排除在工作区外（`git sparse-checkout set '/*' '!/env_cf.sh' '!/env_vid.sh'`），`git describe --tags --always --dirty` = `layout_m1`。
  - 之后 `grep -rln /high_perf_store3/users/fuhu/shared $IV/clones $IV/third_party`（不含 `.git`）没有结果。

**环境脚本**
- `$IV/env.sh`（VLM 环境和数据处理）：缓存和临时文件（`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`HF_LEROBOT_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_HOME`、`TORCHINDUCTOR_CACHE_DIR`、`VLLM_CACHE_ROOT`、`FLASHINFER_WORKSPACE_BASE`、`CUDA_CACHE_PATH`、`MPLCONFIGDIR`、`JAX_COMPILATION_CACHE_DIR=$IV/.cache/jax/<host>`）都在 `$IV/.cache/`；`HF_HUB_OFFLINE=1`（只在下载那一步设 0）；`PYTHONDONTWRITEBYTECODE=1`；`SHARED_ROOT=$SH`，`LIBERO_CONFIG_PATH=$IV/libero_config`。
- `$IV/env_client.sh`（评测客户端，`$ZW/conda_envs/openpi`，只用不改）：照 `$PB/env.sh`、`$PA/env_client.sh` 抄，`SHARED_ROOT=$SH`；`PYTHONPATH` = `$IV/clones/pb_code`、`$IV/lib/iv_site`（`$PB/lib/pb_site/sitecustomize.py` 的副本，`cmp` 相同，防止 numpydantic 往 conda 环境里写 `ndarray.pyi`）、`$ZW/icl/openpi/src`、`$ZW/icl/openpi/packages/openpi-client/src`、`$SH/libero/LIBERO`、`$IV/clones/layout_lib/lib`、`$IV/iv`、`$ZW/embodied_icl`；缓存都在 `$IV/.cache/`；`JAX_PLATFORMS=cpu`。
- conda 环境里的 `libero` 是 editable 安装，指向 `/high_perf_store2/.../spatialforcing_openpi_sf_offline/shared/...`（不是旧 shared 目录）；`PYTHONPATH` 里的 `$SH/libero/LIBERO` 排在 site-packages 前面，`import libero` 解析到 `$SH`（上面的渲染自检核对过）。

**模型**（`scripts/dl_hf.py`：从 `$VB/code/scripts/dl_hf.py` 复制，加了 `--include` 和 User-Agent；`scripts/verify_model.py`：每个文件对镜像 API 的大小、LFS sha256 或 git blob sha1）
- hf-mirror 2026-12-08 的版本（`logs/m0/hub/*.json`）：`Qwen/Qwen3-VL-4B-Instruct` ebb281ec70b05090aa6165b016eac8ec08e71b17（8.89 GB），`Qwen/Qwen3-VL-Embedding-2B` 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda（4.27 GB），`Qwen/Qwen3-VL-8B-Instruct` 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b（17.55 GB），`ankgoyal/vla0-libero` 6c62a511ad56042b2b3ea0a90c4def33e1ea3b96（23.04 GB，8,097 个文件）。
- 第一次启动下载（08:05）全部 403：hf-mirror 的 Cloudflare 对 urllib 默认的 User-Agent（`Python-urllib`）在小文件的跳转地址 `/api/resolve-cache/...` 上返回 403，curl 能通；重试太快又被限流（429）。`dl_hf.py` 改成带 curl 的 User-Agent，08:09 重新启动，每个模型 24 个线程。08:10 起代理上每个连接只有约 15–20 KB/s，三个下载合计约 1.5 MB/s。
- `ankgoyal/vla0-libero` 只下 `config.yaml`、`dataset_stats.pkl` 和 `model_last/`（7.53 GB）。不下的：`model_last.pth`（15 GB）——VLA-0 自己的加载代码 `rv_train/train.py::load_model` 对 `QwenActor`（有 `from_pretrained`）只从 `model_last/` 读权重，`.pth` 只用来读 `epoch`；两个评测结果目录 `model_last.pth_ah_1_ens_pred_8_eval_libero/`、`model_last.pth_ah_8_eval_libero/`（各 4,040 个文件：录像和每次的 json；成功与否已经写在文件名里，镜像的文件列表就能数出来）。
- **Qwen3-VL-8B-Instruct**：任务书允许"核对后只读使用 `$VB/models` 里那份"。08:18 从 `$VB/models/Qwen3-VL-8B-Instruct`（12-07 从 hf-mirror 下的同一版本 0c351dd）把 15 个模型文件复制到 `$IV/models/Qwen3-VL-8B-Instruct`（只读 `$VB`），然后逐个和镜像 API 核对：**15/15 相同**（4 个 safetensors 对 LFS sha256，其余 11 个对 git blob sha1 和大小；`models/Qwen3-VL-8B-Instruct/VERIFY.json`、`SHA256SUMS`）。4 个 safetensors 的 sha256 和 `$VB/models/.../SHA256SUMS` 相同（d5d0aef0…、8be88fb5…、83de00ea…、0a88b98e…）。
- `ankgoyal/vla0-libero`、`Qwen3-VL-4B-Instruct`、`Qwen3-VL-Embedding-2B` 下载中（见 M1 里的完成时间和核对）。

**VLM 环境** `$IV/envs/vlm`（`scripts/install_vlm_env.sh`，日志 `logs/m0/install_vlm_env*.log`）
- Python 3.11.18（uv 0.13.11 的独立构建，装在 `$IV/envs/uv_python`；uv 本身装在 `$IV/envs/tools`，用系统的 python3 建的 venv）。
- 包只从火山引擎镜像装（直连）。第一次用 pypi.org 当额外源，卡在一个经代理下载的 wheel 上（代理单连接约 20 KB/s），停掉改成只用镜像。镜像缺的包从 files.pythonhosted.org 经代理分段并发下载到 `$IV/.cache/wheels`（`scripts/fetch_wheel.sh`，sha256 对 pypi.org JSON API 核对），用 `UV_FIND_LINKS` 装：`mistral-common 1.13.1`（vllm 0.19.1 要 ≥ 1.10，镜像最高 1.8.8；vlm_critic B 用的同一版本）、`nvidia-cutlass-dsl-libs-base / -libs-core / -libs-cu12 4.9.0`（镜像没有）、`quack-kernels 0.6.5`（vllm 要 ≥ 0.2.7，镜像最高 0.2.4；`scripts/fill_wheels.py` 反复 dry-run 找出来的）。
- 主要版本：torch 2.10.0+cu128（CUDA 12.8），vllm 0.19.1，transformers 5.5.4，numpy、pillow、pyarrow 等见 `logs/m0/pip_freeze_vlm.txt`（195 个包）。trl、peft 没装（本任务的训练循环是 torch 自己写的，不用 LoRA）；scikit-learn 没装（任务书第 1.4 节的坑）。
- 实测：GPU 0 上 bf16 8192×8192 矩阵乘 137.0 TFLOPS；Qwen3-VL 的处理器默认把 224 的图放大成 256（64 个视觉 token），设 `min_pixels = max_pixels = 224×224` 后是 49 个（`image_grid_thw` = 1×14×14）。

**VLA-0 环境** `$IV/envs/vla0`（`scripts/install_vla0_env.sh`，日志 `logs/m0/install_vla0_env.log`）：VLA-0 仓库钉的 torch 2.7.1（PyPI wheel 是 CUDA 12.6）、torchvision 0.22.1、transformers 4.51.3、numpy 1.26.4，加 qwen-vl-utils、peft、yacs、einops、tbparse、tensorboardx、websockets、msgpack。和 VLM 环境冲突，所以另建。Python 用 3.11.18：VLA-0 README 写 3.10，但 uv 的 3.10 构建经代理 6 分钟没下完，3.11 已在本地（torch 2.7.1 和 transformers 4.51.3 都支持 3.11）。LIBERO 不装：模拟器在我们的客户端里。`pip freeze` 在 `logs/m0/pip_freeze_vla0.txt`。

**数据**（`$LR` 能读）：`meta/info.json` codebase v2.0，1,693 条、273,465 帧、40 个任务，和任务书第 1.3 节一致（`iv/build_index.py` 逐条核对了每条的长度、`frame_index`、`episode_index`、`task_index` 和 `tasks.jsonl`）。**注**：这次读的是代码里的旧路径（`~/.cache` 下指向旧 shared 目录的软链接），17:3x 改成新路径并在新路径上重新核对（见 M1 的“$LR 的路径”）。

**M0 验收**：主机和 GPU 型号记下了（8 × H20，97,871 MiB，驱动 535.261.03）；8 卡空闲（tmux `icl` 没动）；8 张卡渲染和 H20 预期值相同；四个克隆的提交号见上；VLM 环境和 VLA-0 环境建好；Qwen3-VL-8B 核对通过，其余三个模型在下（核对见 M1）；`$LR`、`$SH` 能读，`$IV/libero_config/config.yaml` 写好并建出了 LIBERO 环境。没有第 9 节的情况。

## M1 数据和管线（2026-12-08 08:20 – ）

### 3.1–3.2 划分、切分、微示范、文本（`iv/build_index.py`、`iv/dataset.py`、`iv/segment_names.py`）

- **索引和画面**：`data/index/{episodes.json, frames.npz}`（状态、动作、回合号等，按 `episode_index` 排）；`data/frames/{top,wrist}.u8`：每帧的 256 图经 `openpi_client.image_tools.resize_with_pad(·, 224, 224)`（评测客户端对模拟器画面用的同一个函数，在客户端环境里跑，同一个 PIL）缩成 224，memmap `[273465, 224, 224, 3]`，各 41 GB，48 个进程 63 分钟。抽 12 条回合的 36 帧重新解码核对，逐像素相同。
- **划分**（`data/splits.json`）：36 个训练任务来自 `$CF/data/splits.json` 的 `text_train_task_indices`。每个训练任务按 `episode_index` 排序后：第 0–9 条建库、10–14 检索器训练、15–16 离线 val、其余策略训练。

  | 划分 | 回合 | 帧 | 微示范 |
  |---|---|---|---|
  | 建库 | 360 | 61,645 | 2,640 |
  | 检索器训练（锚点） | 180 | 30,844 | 1,321 |
  | 离线 val | 72 | 12,543 | 536 |
  | 策略训练 | 904 | 146,036 | 6,263 |
  | 留出任务（测试时的 L1 / L_all） | 177 | 22,397 | 973 |

  留出任务：O1 task 25 共 45 条、O2 task 28 共 42 条、S1 task 35 共 43 条、S2 task 36 共 47 条；L1 = 每个任务的第 0 条（814、821、1278、1280）。
- **切分**（`data/segments.json`，我们的规则）：按夹爪指令 `actions[:, 6]` 的变化切段；短于 5 帧的段并掉（中间的短段和两边合成一段，即忽略夹爪抖动；首尾的短段并进邻段），从最短的开始反复做。统计：原始的切点里有 34 个中间段、64 个末尾段短于 5 帧（1–4 帧的抖动或回合末尾的一下）。结果每条 1–7 段（1 段 76 条，2 段 132 条，3 段 1,140 条，4 段 47 条，5 段 267 条，6 段 6 条，7 段 25 条），相邻段的开合状态都交替。4 个留出任务的第 0 条都是三段（接近、搬运、放下之后）。
- **子任务指令**（`data/subtask_names.json`，Qwen3-VL-8B-Instruct，贪心，`iv/segment_names.py` 提示词版本 3）：给全局指令、这一段首尾两帧（俯视 224 图）、第几段 / 共几段、这一段夹爪开着还是合着以及接下来会怎样（"开着、段末抓住一个物体或把手" / "开着、刚放开物体后离开、示范结束" / "从不合上" / "合着、拿着东西移动、段末张开" / "合着直到结束"），以及这条回合前面各段已经起好的指令；按段号一轮一轮生成（第 j 轮给所有回合的第 j 段起名，带上前 j 段的名字）。只在训练任务上调（`--sample 40`，随机 40 条训练任务回合）：
  - 版本 1（只说开 / 合）：放下之后的段常被叫成 "place the X in the basket"，多物体任务里第二个物体常被叫成第一个的名字（`data/subtask_names_try1.json`）；
  - 版本 2（按位置细分的提示、带前面各段的名字）：多物体一致了，放下之后叫 "release the X and move away"；接近段常是 "move to the X and close gripper"（提示里的话漏进了指令，`try2`）；
  - 版本 3（接近段的提示改成 "reaches an object and grasps it"）：接近段成了 "grab / grasp the X"，"turn on the stove and put the moka pot on it" 也分对了（`try3`）。冻结版本 3。
  - 全部 1,693 条回合、5,494 段（含留出任务，同一个冻结的提示词）198 秒生成完。目检图：`outputs/report/figures/segments_<suite>.png`，每个套件随机 5 条训练任务回合（`segments_episodes.json`）。
- **微示范**（`data/microdemos.json`）：每条回合从第 0 帧起每 25 帧一段，最后不足 25 步用最后一个动作补齐；记开始帧、开始帧所在的段（子任务）、所属划分。共 11,733 段。
- **统计量和文本**（`data/stats.json`、`iv/text.py`）：照 VLA-0（`rv_train/models/qwen/model.py`、RoboVerse `stats_utils.get_dataset_stats`）用每一维的最小、最大值线性映射到 0–1000 取整，统计量只用训练任务的策略训练 + 建库两部分（207,681 帧）。VLA-0 对训练动作断言在范围内；状态和别的划分的值可能出界，所以我们加了截断到 0–1000。动作范围 xyz ±0.9375、转角 −0.258…0.375、夹爪 ±1。一段 175 个整数的文本平均 683.4 个字符（574–749）；Qwen 的分词器每个数字和每个空格各一个 token，所以预期长度 684.4 个 token（含 `<|im_end|>`），`max_new_tokens` = ⌈1.3 × 684.4⌉ = **890**（`data/text_lengths.json`）。
- `data/task_map.json`：LIBERO 4 个套件 40 个任务按指令和 LeRobot 的 `task_index` 一一对上（spatial 30–39、object 20–29、goal 10–19、libero_10 0–9；S1/S2/O1/O2 = 35/36/25/28 核对过）。

### $LR 的路径（17:2x–17:3x 修正，提交 e8de31d）

- 用户指出：任务书路径记法里的 `$LR` 在 07:11 改成了 `/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot`，原来的 `/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero` 是指向旧 shared 目录（`/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot`）的软链接，不能用。我们的 `iv/consts.py` 第 11 行和 `env.sh` 第 11 行还是这个旧路径。
- 影响：只有 `iv/build_index.py` 用 `LR`。M0 的数据核对（`meta/info.json`）、08:2x 建索引（`data/index/{episodes.json, frames.npz}`）和 08:2x–09:24 建帧（`data/frames/{top,wrist}.u8`，`logs/m1/build_frames.log`）以及当时抽帧重新解码的核对，都是通过这个软链接读的旧目录。`data/index/episodes.json` 的 `source` 字段记的就是这个旧路径（数据没重建，字段没改）。之后的所有步骤（切分、起名、检索器、策略训练、服务端）只读 `$IV/data`，不读 `$LR`。
- 改动：`iv/consts.py` 的 `LR` 和 `env.sh` 的 `export LR` 都改成新路径（提交 e8de31d）。`$IV` 的代码、配置、环境脚本里 `grep` 旧 shared 目录和 `users/fuhu/.cache`，只剩注释和 `/proc` 检查脚本里要比对的前缀。
- 没有重建 `data/`：两边内容逐个文件比过 md5（`$ZW/reports/shared_migration_check_20261208/hash/md5.tsv`，`datasets/libero_lerobot` 1,698 个文件，两列 md5 全部相同）。另外只读新路径核对了一遍（`scripts/check_lr_new_path.py`，客户端环境，`outputs/m1/lr_new_path_check.json`，**ok**，25 秒）：`meta/info.json`（v2.0，1,693 条、273,465 帧、40 个任务）、`tasks.jsonl`、`episodes.jsonl` 和 `episodes.json` 一致；全部 1,693 条回合的非图像列（state、actions、frame_index、episode_index、task_index、index）和 `frames.npz` 逐个相同；按 seed 0 抽 36 条回合、每条首中尾 3 帧、两个相机共 216 张图，重新解码 + `resize_with_pad` 后和 `data/frames` 逐像素相同；4 个 meta 文件的 md5 和迁移核对的两列相同。
- 正在跑的 R3 训练没停（它只读 `$IV/data`；进程环境里的 `LR` 变量是旧值，但没有代码用它）。R1、R2 的训练由 `scripts/train.sh` 重新 source `env.sh`，拿到新值。
- `/proc` 检查改成同时数旧 shared 目录和 `/high_perf_store3/users/fuhu/.cache`（软链接在那下面；`/proc` 里显示的是解析后的路径，经软链接打开的文件会显示在旧 shared 目录下）下的路径；另写 `scripts/proc_scan.sh` 扫一遍所有正在跑的 ici_vla 进程。17:28 扫了 58 个进程（R3 训练的 8 个 rank、数据加载进程、torchrun、链式脚本）：旧 shared 目录 0、`~/.cache` 0。修正之后重跑的三种 `/proc` 检查见“进程打开的文件”。

### 3.3 单元测试

- `tests/test_data.py`（客户端环境 `python -m pytest -p no:cacheprovider -q tests/test_data.py`，09:1x）：**9 passed**。
  - 五个划分在回合层面两两不相交，合起来正好 1,693 条；训练任务的四个划分没有 task 25/28/35/36，留出划分只有这 4 个；每个训练任务的位置切法和 `splits.json` 一致；训练任务集合等于 B0 的 `text_train_task_indices`；
  - 统计量：重算策略训练 + 建库的 207,681 帧（不含留出任务），最小最大值和 `stats.json` 逐位相同；策略训练查询、检索器锚点（retriever 划分）、候选（建库）、离线 val 都没有留出任务；
  - 库：`train` = `L0` = 360 条建库回合；留出任务的 `L1` 只多出它的第 0 条，`L_all` 只多出它自己的全部回合；训练任务没有 L1；
  - 动作 → 文本 → 动作：在 [min, max] 里随机 200 段，误差都 ≤ 0.5 个刻度（≤ 1 的要求）；边界映射到 0 和 1000；
  - 读出：175 个正好；170 个（24 步 + 2 个零头，第 25 步复制第 24 步，记修补）；超过 175 取前 175；> 1000 截断；没有数字时取中值并记 fallback；
  - 切分覆盖整条回合、开合交替、段长 ≥ 5；微示范从 0 起每 25 帧、最后一段的 `n_real`、开始帧所在的段都对；目标动作越过回合末尾时复制最后一个动作。
- `tests/test_server_session.py`（VLM 环境，服务端的会话逻辑 `IciBackend.ainfer`，vLLM 引擎和 RD-Encoder 用替身）：**4 passed**。
  - **连续两次试验**：第 1 次试验 4 个查询，规划器每次说"完成"，指针 0→1→2；第 2 次试验（新的回合号）第一个查询指针回到 0、`retrieve_reason == ["first"]`、重新生成计划；回合的第一个查询不问规划器，指针到最后一个子任务以后也不再问；
  - 置信度 0.5 < 0.65 时下一个查询重新检索（`["confidence"]`），新回合里不沿用上一回合的置信度；
  - 真值规划器：客户端发 0,1,0,2,5 → 指针 0,1,1,2,2（不后退、不超过最后一个）；
  - 留出任务 L1 的检索结果都在 `L1` 库里（训练任务的建库段或这个任务的第 0 条）。
- 训练文件里没有留出任务、训练查询检索到的示范都来自建库划分：M2 算完检索以后在 `tests/test_training_files.py` 里查（见 M2）。

### 服务端和客户端

- 代码：`iv/wsserver.py`（openpi 的 websocket + msgpack 协议，每个连接一个会话；推理在事件循环外：异步后端直接 await，同步的进线程池；`ping_interval=None`；只绑 127.0.0.1），`iv/server.py`（策略：vLLM `AsyncLLM`；RD-Encoder：transformers；规划器：vLLM Qwen3-VL-8B；一张卡一个进程，可以同时放 R1/R2/R3 三个策略，多个客户端），`iv/client.py` + `iv/eval_main.py`（从 `$IV/clones/pa/lib/pc_client.py`、`pc_eval.py` 复制后改，先原样提交 4de5979 再改），`iv/fake_server.py`（回放示范动作），`iv/gt_planner.py`（真值规划器），`iv/vla0_server.py`（VLA-0 官方检查点）。
- 客户端照 `$PA` 的做法：评测循环 `libero_icl.eval_libero.run_task`（pb_code，不改）、`layout_eval.install(--perturb none)`、`eicl.cf_colorspace_eval.patch_texture_colorspace()`（颜色修正）、float64 的状态；openpi-client 的 websocket 客户端按路径从 `cf_official/code_official` 加载（只读）。
- **每次试验重置**：`eval_main` 在 layout_eval 之后再包一层 `common.make_env`：返回的 env 的 `set_init_state` 先调原来的（含 layout_eval 的记录），再调 `policy.new_episode(初始状态号, env)`；`step` 之后调 `policy.on_step`（数策略步、更新真值规划器）；`close` 之前调 `policy.end_task`（把最后一次试验的真值规划器事件写进 `demo_info`）。每次请求带回合号、策略步、查询序号；服务端看到新回合号就清掉子任务指针、计划、缓存的示范、上一次的置信度。
- **VLA-0 这一行的补丁**：`--send_raw_256 1` 时包一层 `common.obs_to_images`，把转正后、缩放之前的 256 图存下来随请求发出去（返回的 224 图不变）。
- **假服务端冒烟**（08:4x，`outputs/smoke/fake/gt/libero_spatial/task_06.json`）：libero_spatial 6 × 2 次，`--replan_steps 25`，两次试验的回合号 0、1，服务端看到 2 个回合；结果文件、`.layout.json` 都写出来了；代码版本、`layout_m1`、纹理颜色空间 `{auto: 2, linear: 14}`（和 b0h 的 spatial 相同）都记在结果里。
- **不用模型的核对**（09:0x，`scripts/pipeline_check.py`，`outputs/m1/pipeline_check.json`）：**通过**。
  - 不经网络：全部 11,733 段微示范（25 × 7）动作 → 文本 → 服务端的读出函数，训练范围内的值最大误差 [0.43, 0.43, 0.43, 0.50, 0.50, 0.50, 0] 个刻度；范围外的值只有 retriever 划分 2 段里 12 个、val 划分 2 段里 4 个（统计量不用这两个划分），按设计截断到边界；8 维状态 273,408/273,465 帧在范围内，误差 ≤ 0.5 个刻度；
  - 经 websocket（官方客户端 → 假服务端 → 客户端）：40 个任务各自计划回合（训练任务的建库第 0 条、留出任务的 L1 回合）的每一帧发一次请求，共 6,632 次；客户端自己从 `frames.npz` 读的 LeRobot 动作和收到的动作最大误差 [0.43, 0.43, 0.43, 0.50, 0.50, 0.50, 0] 个刻度。
- **真值规划器冒烟**（09:2x，`outputs/m1/gt_smoke/`，假服务端回放第 0 条示范的动作，2 个训练任务 × 2 次）：

  | 任务 | 初始状态 | 合夹爪指令 | 真值规划器切换（策略步，原因） | 模拟器 |
  |---|---|---|---|---|
  | libero_spatial 6（TS1） | 0 | 47 | 58 抓住 → 63 放开 | 碗没被抬起（`lifted` 空），失败 |
  | libero_spatial 6 | 1 | 47 | 59 抓住 → 102 放开 | 碗被抬起；示范在第 102 帧张开夹爪 |
  | libero_object 9（TO1） | 0 | 52 | 54 抓住 → 137 目标谓词为真 | 成功（第 137 步） |
  | libero_object 9 | 1 | 52 | 54 抓住 → 136 目标谓词为真 | 成功（第 136 步） |

  第一次冒烟时 TO1 在第 41 步就切到"搬运"（合夹爪指令之前 11 步）：StepLabeler 把张开的两指都碰到瓶子也算抓住。改成"抓住"还要求当前的夹爪指令是合（`action[-1] > 0`），之后切换时刻都在合夹爪之后 2–12 步（手指合拢要几步），放开在示范张开夹爪的那一步或物体滑落 / 进篮子时。改动写在 `iv/gt_planner.py` 的说明里。

### 规划器的提示词（只在训练任务上调）

- 拆解（`DECOMPOSE`，L0 用）：36 个训练任务的指令拆成的子任务和第 0 条示范的子任务列表并排放在 `outputs/m1/planner_check.json`（拆解没有"放下之后离开"那一段，段数一般比示范少一段）。
- 判断完成（`DONE`）：在训练任务的离线 val 回合（每任务 2 条，72 条）上，每段（最后一段除外）取段中间一帧（应答"没完成"）和下一段中间一帧（应答"完成"），共 336 个问题（`scripts/planner_tune.py`，`outputs/m1/planner_tune.json`）：

  | 写法 | 贪心准确率 | 该说"完成"时说了 | 不该说时说了 | AUC |
  |---|---|---|---|---|
  | 版本 1：当前的俯视 + 腕部画面，问完成了没有 | 0.562 | 26/168 | 5/168 | 0.690 |
  | 加上"下一个子任务是…" | 0.542 | 20/168 | 6/168 | 0.668 |
  | 加上"抓取 / 放置算完成的标准" | 0.560 | 25/168 | 5/168 | 0.679 |
  | 二选一："现在在做 A 还是 B" | 0.533 | 62/168 | 51/168 | 0.528 |
  | **版本 2：再加这个子任务开始时的俯视图** | **0.696** | **90/168** | **24/168** | **0.766** |

  第一轮（`planner_check.py`）用"段末之后 5 帧"当"完成"的帧，准确率 0.551；看了以后发现夹爪指令变了以后手指还要几步才合上 / 张开，段末之后 5 帧多数还没完成，改用下一段中间一帧。选版本 2（贪心，不加阈值；按分数取最好的阈值也只到 0.711）。服务端在会话里存"当前子任务开始时（指针移到它的那个查询）的俯视图"，第一个子任务用回合第一个查询的图。规划器引擎每个提示 3 张图。`PLANNER_VERSION = 2`。

## M2 检索器（2026-12-08 09:46 – 10:09）

- 代码：`iv/retriever.py`（输入和池化照模型卡的参考实现 `scripts/qwen3_vl_embedding.py`：system 是指令，user 是 [俯视图, 腕部图, 文本]，`add_generation_prompt=True`，右补齐，取最后一个有效 token 的隐状态，L2 归一化；指令是我们写的；图 224、每张 49 个 token；文本 = "Task: T / Subtask: T_sub / State: 8 个整数"），`iv/train_retriever.py`（8 卡 DDP，InfoNCE 在全局 batch 上：每卡 16 个锚点，候选是这一批锚点的正例和负例去重后分到 8 卡上带梯度编码、all-gather，每个锚点对全部候选打分；AdamW lr 1e-5，第 1 轮前 5 步预热，weight decay 0.01，bf16 autocast，梯度裁剪 1.0，梯度检查点）。
- 调试（09:49–09:55，2 卡和 8 卡、每轮 2 步，输出写在 `.cache/tmp/`，用完删了）：transformers 5.5.4 的 Qwen3-VL 要 `mm_token_type_ids`（处理器给的）才能算 M-RoPE，补上；2 卡时每卡 64 个锚点 + 约 1,000 个候选会 OOM，8 卡时每卡 16 + 约 170 个，峰值约 78 GB 以内。
- 正式训练（`torchrun --nproc_per_node 8 -m iv.train_retriever --out outputs/retriever`，日志 `logs/m2/train_retriever.log`，09:55–10:01）：1,321 个锚点、2,640 段库、536 段离线 val（523 段在库里有同子任务键的段，Recall 只算这 523 段）。

  | 轮 | 用来挖掘和测 Recall 的编码器 | Recall@1 | Recall@5 | 正例变化 | 同键负例不足 15 个的锚点 | 池里没有同键段的锚点 | 训练 |
  |---|---|---|---|---|---|---|---|
  | 1 | 原始 Qwen3-VL-Embedding-2B | **20.1** | **59.5** | — | 142 | 21 | 20 步，loss 4.01 → 1.70，225 s |
  | 2 | 第 1 轮之后 | **27.9** | **74.8** | **1.6%** | 160 | 16 | 没训（停止） |

  - 第 2 轮挖出来的正例只有 1.6% 和第 1 轮不同，少于 5%，按规则停，**最终的 RD-Encoder 是第 1 轮的**（`outputs/retriever/round_1`，fp32 保存，8.5 GB）。原因：语义候选池限定在锚点自己的任务里，每个任务的库只有约 73 段，64 段的池几乎就是整个任务的库，DTW 选出的正例基本不随编码器变。这一条写进报告的差别表。论文在 RoboTwin 上是原始 27.8 / 52.4 → 5 轮后 70.8 / 90.1。
  - 每个锚点同键负例的平均数 13.9；不足 15 个时用同任务的其他段补足（池里的先、按余弦从高到低）。挖掘结果 `outputs/retriever/mined_round_{1,2}.json`，每轮汇总 `outputs/retriever/rounds.json`。
- **全部策略训练查询的检索**（`torchrun ... -m iv.retrieve_policy`，日志 `logs/m2/retrieve_policy.log`，10:02–10:08）：146,036 个查询（策略训练划分的每一帧，T_sub 用这一帧所在段的名字）从训练任务的 2,640 段库里取余弦最高的 3 段，362 秒。第 1 段来自查询自己任务的比例 99.97%；用到了 2,634 段；三段的平均余弦 0.845 / 0.809 / 0.783。`data/retrieval/policy_top3.{npy,json}`、`policy_top3_sims.npy`。
- **训练文件的单元测试**（`tests/test_training_files.py` + `tests/test_data.py`，客户端环境）：**12 passed**：检索器的锚点都是 retriever 划分、正负例都是建库划分且同任务，没有留出任务；策略训练查询 146,036 个、没有留出任务，它们检索到的示范全部来自建库划分（也没有留出任务），库的回合和策略训练回合不相交；`train_policy.sample_sequence` 只索引这些查询，一遍是全部查询的一个排列。
- sha256（`logs/m2/sha256.txt`）：RD-Encoder `model.safetensors`、`policy_top3.npy`、`subtask_names.json`、`stats.json`、`splits.json`、`segments.json`、`microdemos.json`。

### 训练和推理的提示词一致（`tests/check_prompt_tokens.py`，10:2x，`outputs/m1/prompt_tokens.json`）

- Qwen3-VL-4B-Instruct：8 个随机的策略训练查询，各做 R1 和 R3 的提示：训练时 HF 处理器给的 token（`iv.policy_data.tokenize`，不遮挡）的前缀和 vLLM 在服务端算出的提示 token（`iv.server.vllm_prompt`）**16/16 逐个相同**；每张图 49 个视觉 token。R1 提示约 240 个 token（训练样本连目标约 940 个），R3 提示约 2,740–3,045 个（训练样本约 3,390–3,770 个）。

### 吞吐（10:2x–10:33，`scripts/throughput.py`，`outputs/m1/throughput.json`，GPU 5）

- 服务端按 M4 的布局：三个策略引擎（这时还没有训好的模型，用 Qwen3-VL-4B-Instruct 原模型代替 r1 = r2 = r3；`--min_new_tokens 684` 让它生成和训练目标一样多的 token）各 `gpu_memory_utilization 0.14`（每个 KV 缓存 3.67 GiB，约 26,700 个 token），规划器 0.24，加 RD-Encoder。启动 290 秒（其中库的 3,613 段微示范编码 55 秒），服务端占 **73,122 MiB**。
- 客户端跑 R3 的格子（训练任务的库，VLM 规划器），libero_spatial 任务 0–2，每个 2 次；原模型的动作没有意义，每次都跑满 220 步（9 次查询）：

  | 每卡客户端数 | 每次查询：生成 / 规划器 / 检索 / 合计（s） | 每次生成的 token | 每次试验（s） | 显存峰值（MiB） |
  |---|---|---|---|---|
  | 1 | 4.00 / 0.25 / 0.03 / 4.27 | 861 | 44.8 | 73,594 |
  | 2 | 4.22 / 0.06 / 0.03 / 4.31 | 866 | 45.1 | 73,990 |
  | 3 | 4.37 / 0.06 / 0.04 / 4.48 | 836 | 46.8 | 73,990 |

- 每卡 3 对时每次查询只慢 5%，**定每卡 3 对**（任务书的上限）。M4 的估计：2,680 次试验全部失败跑满步数时，训练任务每次平均 13.5 次查询（spatial 9、object 12、goal 12、libero_10 21），留出任务 10.5 次，共约 31,000 次查询 × 4.5 s ÷ 24 个并发 ≈ **1.6 小时**，加上模拟和启动按 3 倍算也只有约 5 小时，远少于 20 小时，**不用砍格子**。
- 第一次测完以后服务端进程退出了，但它的 4 个 vLLM EngineCore 子进程（ppid 变成 1）还占着 GPU 5 的 65 GB，按 PID 杀掉。之后 `run_queue.py`、`throughput.py` 都把服务端放进自己的进程组，停的时候对整个进程组发信号。

### VLA-0 官方检查点的核对（10:11–10:32，`scripts/vla0_gate.sh`，`outputs/eval/vla0/none/none/`）

- 服务端 `iv/vla0_server.py`（`envs/vla0`，`third_party/vla0` b78db19）：VLA-0 自己的模型代码（`rv_train.train.get_cfg` / `get_model` 建 `QwenActor`，`from_pretrained(model_last)`、`set_dataset_stats(dataset_stats.pkl)`，即 `load_model` 对有 `from_pretrained` 的模型做的事；构造函数要的 hub 上的底座 `Qwen/Qwen2.5-VL-3B-Instruct` 改指向 `model_last`）和它的图像处理（`libero_to_lerobot_format` 和 `le_sample_to_rv_sample` 的几行照抄，因为这两个文件在模块层面导入 LIBERO 和 lerobot；`image_unifier_transform(eval=True)` 中心裁 0.875 → 224 直接导入），贪心（`generate_temperature 0`，它的 `NumberSpaceOnlyProcessor`），`eval_run` 的夹爪规则（不是 ±1 的变成 ±1）。不用 `torch.compile`（只影响速度）。
- 客户端：我们的评测循环 + layout_eval + 颜色修正，`--send_raw_256 1`（发转正后、缩放之前的 256 图），`--replan_steps 8`（检查点配置的 horizon 8），不做 ensemble。4 个门槛任务各一个服务端 + 客户端，GPU 0–3。
- 结果：**TS1 10/10、TS2 10/10、TO1 10/10、TO2 10/10，合计 40/40 = 100%**（要求 ≥ 85%），用时 21 分钟（8 小时的限制以内）。每次查询生成约 6.2 s（中位数，HF generate），632 次查询的 5,056 个夹爪值都已经是 ±1。
- 参照（VLA-0 自己在 hub 上放的评测录像，文件名里写着成败，`outputs/m1/vla0_hub_results.json`，每任务 50 次，它自己的评测循环）：horizon 8、不做 ensemble 时这 4 个任务 46 + 45 + 46 + 49 = 186/200（93%），四个套件 spatial 94.0%、object 97.0%、goal 92.8%、libero_10 84.0%；horizon 1 + 8 个预测 ensemble 时 97.0 / 97.8 / 96.2 / 87.6（和 VLA-0 论文的数相同）。
- 核对（`scripts/check_cells.py --vla0`，`outputs/report/cells_check_vla0.json`）：4/4 格通过（10 次、初始状态 0–9、seed 7、replan 8、`--perturb none`、`layout_m1`、颜色修正（纹理颜色空间 spatial `{auto: 2, linear: 14}`、object `{auto: 2, linear: 12}`，和 b0h 相同）、检查点 `models/vla0-libero/model_last`、客户端和服务端的代码版本 `iv_m2`（干净））。

### 进程打开的文件（旧 shared 目录和旧软链接）

`scripts/proc_files_check.sh <fake|vla0|ivserver> <gpu> <port>`：起一个服务端（假服务端；VLA-0 服务端；`iv.server` 按 M4 的样子放策略（未训练的 Qwen3-VL-4B-Instruct 当 r3，至少生成 684 个 token）、RD-Encoder、库和 VLM 规划器），跑一个客户端（libero_spatial 6，2 次试验），客户端运行期间每秒收集服务端进程组和客户端的 `/proc/<pid>/maps`、`/proc/<pid>/fd` 里的路径，最后数每个进程有多少条在旧 shared 目录下。`/proc` 里是解析后的路径，经 `~/.cache` 那个软链接打开的文件也会显示在旧 shared 目录下；修正 `$LR` 以后另外数 `/high_perf_store3/users/fuhu/.cache` 下的路径。局限：只看得到采样那一刻映射着或打开着的文件。

| 时间 | 检查 | 进程（不同路径数） | 旧 shared 目录 | `~/.cache` | 日志 |
|---|---|---|---|---|---|
| 10:53 | fake | 服务端 66，客户端 224 | 0 | （没数） | `logs/m1/proc_files_check.txt` |
| 10:54 | vla0 | 服务端 227，客户端 224 | 0 | （没数） | 同上；客户端用了 `--replan_steps 25`，VLA-0 只回 8 步，第一次查询后断言失败，作废重做 |
| 10:54 | ivserver | — | — | — | vLLM 启动时 R3 训练正在同一张卡上加载，显存在变，vLLM 的显存检查断言失败（`logs/m1/proc_ivserver_server.log`），作废重做 |
| 17:21 | vla0（replan 8） | 服务端 227，客户端 223（2/2 成功） | 0 | （没数） | `logs/m1/proc_files_check_vla0.txt` |
| 17:25 | ivserver（完整服务端） | 服务端 258，两个 EngineCore 269 / 269，resource tracker 12，客户端 223 | 0 | （没数） | `logs/m1/proc_files_check_ivserver.txt` |
| 17:28 | `scripts/proc_scan.sh`：正在跑的全部 58 个 ici_vla 进程（R3 训练的 8 个 rank、数据加载进程、torchrun、链式脚本） | — | 0 | 0 | 输出见上面“$LR 的路径” |
| 17:29 | fake（`$LR` 修正后） | 服务端 66，客户端 224 | 0 | 0 | `logs/m1/proc_files_check.txt` |
| 17:34 | vla0（`$LR` 修正后） | 服务端 227，客户端 224 | 0 | 0 | 同上 |
| 17:38 | ivserver（`$LR` 修正后） | 服务端 259，两个 EngineCore 270 / 269，resource tracker 12，客户端 223 | 0 | 0 | `logs/m1/proc_files_check_ivserver2.txt` |

17:2x 以后的检查和 R3 训练共用 GPU 6、7（每次几分钟）。所有检查里没有进程打开旧 shared 目录或 `~/.cache` 下的文件。客户端的 LIBERO 来自 `$SH/libero/LIBERO`（M0 的渲染自检核对过 `libero.libero.__file__`）。

**M1 验收**：第 3.1–3.2 节做完，第 3.3 节的单元测试通过（`test_data.py` 9 个、`test_training_files.py` 3 个、`test_server_session.py` 4 个，另有提示词一致性 16/16）；服务端和客户端接通，假服务端冒烟、每次试验重置的测试、解析函数的测试、真值规划器的冒烟都通过；吞吐测好（每卡 3 对，M4 估计 2–5 小时）；不用模型的核对通过；VLA-0 官方检查点 40/40。进程打开的文件核对通过（上表）。17:4x 在提交 e8de31d 之后打 tag **`iv_m1`**（M1 的最后几项——吞吐、VLA-0 核对、`/proc` 检查——是在 M2 之后做完的，任务书允许 VLA-0 核对和 M2 并行，所以 `iv_m1` 指向的提交比 `iv_m2` 新）。

## M3 策略（2026-12-08 10:34 – ）

### 测速和预算 S（10:34–10:55，`scripts/train.sh r3 4000 speed --stop_after 50`，日志 `logs/m3/train_speed_r3*.log`）

- 训练代码 `iv/train_policy.py`：FSDP2（每个解码层、每个视觉块各一个 `fully_shard`，bf16 计算、fp32 主权重和梯度归约），梯度检查点，AdamW（weight decay 0.01，betas 0.9 / 0.999），峰值 2e-5，warmup 3%，cosine 到 0，梯度裁剪 1.0，全局 batch 64；loss 是全局 batch 里所有目标 token（没被遮的动作 token 和助手的 `<|im_end|>`）的平均交叉熵。`[MASK]` 加进分词器（id 151669，在 151,936 行的词表矩阵里面，不改矩阵大小）。
- 第 1 次（10:35，micro-batch 4 × 累积 2）：第一步 OOM（每卡 93 GB）。原因：`from_pretrained` 返回 eval 模式，transformers 在 eval 模式下不做梯度检查点。加 `wrapper.train()`（提交 1d263ad），`logs/m3/train_speed_r3_try1_oom.log`。
- 第 2 次（10:37，micro-batch 4 × 累积 2，12 步）：15.5 s/步，每卡峰值 17.1 GB（`outputs/policy/speed_r3_mb4/train_log.jsonl`）。
- 第 3 次（10:41–10:55，micro-batch 8 × 累积 1，50 步）：中位数 **15.6 s/步**，每卡峰值 22.2 GB，每步约 33,100 个算 loss 的 token（`outputs/policy/speed_r3/train_log.jsonl`）。两种 micro-batch 一样快，用 8（少一次累积）。
- **S = 4000**：20 小时 ÷ 15.6 s = 4,615 步，取整到 4000（R3 约 17.3 小时，留出存检查点和波动的余量；实测每 500 步存一次续训检查点约 15 秒）。全局 batch 64，4000 × 64 = 256,000 个样本：
  - R3、R2：策略训练划分 146,036 个查询，**1.753 遍**；
  - R1：建库 + 策略训练 207,681 个查询（第 3.1 节），**1.233 遍**；
  - 都超过一遍，不用停下来问。第 S/2 = 2000 步和第 S = 4000 步各存一个 HF 检查点，测试只用第 4000 步。warmup 120 步。
- 链式脚本 `scripts/m3_chain.sh 4000`（10:55 用 setsid nohup 启动，日志 `logs/m3/chain.log`）：R3 训练 → R3 闭环 val → R1 训练 → R1 val → R2 训练 → R2 val → val 汇总。训练中途停了（没有第 S 步的检查点）就从续训检查点接着训，最多再试 2 次；loss 不是有限值（`ALERT_nonfinite`）就停。

### R1 的训练数据（17:1x 修正，提交 66ae9de）

- 看代码时发现 `train_policy` 对三个模型都只取策略训练划分（146,036 个查询），R1 应该用建库 + 策略训练（第 3.1 节）。R1 还没开始训，改成 R1 用 `Corpus.policy_queries(("library", "policy"))`（207,681 个查询，就是 `stats.json` 的那些帧），R2、R3 的路径一字不改（正在训的 R3 从 1d263ad 启动，续训时用新代码也得到同一组查询：`tests/test_training_files.py::test_r1_queries` 核对 R2 / R3 的查询和 `policy_top3.npy` 对应的那组逐个相同）。
- 测试（客户端环境）：`python -m pytest -p no:cacheprovider -q tests/test_training_files.py tests/test_data.py` **13 passed**（新加的 `test_r1_queries`：207,681 个、没有留出任务、正好是训练任务的建库和策略训练回合）。CPU 上造了 4 个 R1 样本：886–913 个 token（目标 623–667 个），4000 步里来自建库回合的样本占 29.67%（建库帧占 29.68%）。

### R3 训练进行中；M3 之后要用的脚本（17:4x）

- R3（`outputs/policy/r3`，从提交 1d263ad 启动）：10:56 开始，17:40 到第 1510 步，中位数 15.85 s/步，峰值 22.5 GB/卡，loss 每 100 步的平均 0.777 → 0.542，没有非有限值；第 500、1000 步的续训检查点各花约 15 秒。预计第 2000 步约 19:50、第 4000 步约 04:40（12-09）。
- 每个 ICL 模型可以有自己的重新检索阈值：`iv.server --model_threshold r3=<t>`（`run_queue.py` 透传，`check_cells.py --threshold r3=<t>` 核对结果文件里服务端记的阈值）。阈值规则按 `scripts/val_summary.py` 的写法对 R2、R3 各自的 val 分别用（任务书第 4.3 节的规则本身没改）。`tests/test_server_session.py` 4 passed（桩对象补了 `min_new_tokens`，它是测吞吐时加的参数；新加“阈值 0.4 时置信度 0.5 不重新检索”）。
- `scripts/freeze.py`：`--write` 在打 `iv_m3` 的提交上记下全部受版本管理的代码、提示词、阈值、`data/` 里服务端和客户端读的文件（含切分和起名的输出、224 帧）、RD-Encoder、规划器模型、三个策略第 S 步检查点的 sha256（`outputs/m3/freeze.json`）；`--verify` 全部重算比对。
- `scripts/m4.sh`：先 `freeze.py --verify`，再按 `make_cells.py m4` 的顺序（留出任务的格子各模型交错排在前，训练任务居中，第 4.4 节先砍的 L_all 格子在最后）用 8 卡 × 每卡 3 个客户端跑 2,680 次，最后 `check_cells.py` 写 `outputs/report/cells_check_m4.json`。
- `scripts/make_report.py`（VLM 环境）：在现有结果上试跑过，缺的格子显示“—”。已有模型的数和任务书第 1.3 节的表一致（B0 27、B36 13、B32 83、CF* 138、A40 193 /200），B0、B32 在 O1、O2 上的去向表和 `$PC/C/outputs/report/REPORT_C.md` 第 4 节逐格相同。

### 用第 2000 步的 R3 检查点冒烟（19:58–20:08，只核对管线，不用于任何选择）

- `scripts/run_queue.py --cells outputs/smoke/ckpt2000/cells.json --gpus 7 --slots 2 --tag smoke_ckpt2000 --policy r3=outputs/policy/r3/step_2000 --encoder outputs/retriever/round_1`（GPU 7 和训练共用；日志 `logs/smoke_ckpt2000/`，结果 `outputs/smoke/ckpt2000/`）：两个训练任务、初始状态 20–21（测试用 0–9、val 用 40–44，都不重叠）：libero_object 9 + 训练任务的库 + VLM 规划器；libero_spatial 6 + 训练任务的库 + 真值规划器。
- 管线：vLLM 能直接加载我们存的 HF 检查点（单个 bf16 `model.safetensors`，处理器和带 `[MASK]` 的分词器）；每次生成 650–733 个 token、`finish_reason` 都是 stop、没有修补；置信度 0.84–0.98；第一次查询检索、T_sub 变了重新检索（VLM 规划器在第 75 步说“完成”，换成放置段的示范）都按设计发生；真值规划器的指针一直在 0（没抓住）；每次查询 9–15 秒（和训练共用一张卡）。
- 结果 0/2、0/2：机械臂都走到了对的物体（第一次合夹爪时最近的是目标碗、橙汁）并合上夹爪，但没抓稳（`.layout.json`：手指几乎合拢、只有一次把碗抬起 8.7 cm）。这是训练到一半（0.88 遍、学习率还在 1.05e-5）的检查点，没发现管线的问题；没有据此改任何东西。

### R3 训练完成，R3 的闭环 val（05:08–05:29）

- R3：4000 步，10:56 → 05:08（18.2 小时，`outputs/policy/r3/train_log.jsonl` 每步用时之和 18.2 小时，中位数 16.2 s/步，后半程比测速时慢约 6%），峰值 22.9 GB/卡，loss 没有非有限值；每 100 步平均 loss：第 0–99 步 0.777，第 1000 步起 0.564，第 2000 步起 0.453，第 2282 步（第一遍结束）起 0.386，第 3900 步起 0.271；遮掉的目标 token 占 24.95%（[0, 0.5] 均匀的期望 25%）。检查点 `outputs/policy/r3/step_2000`、`step_4000`（各 9.1 GB）。
- 闭环 val（链式脚本，`run_queue.py --slots 1 --threshold 0.65`，8 个训练任务 × 初始状态 40–44，`outputs/val/r3/train/vlm/`，日志 `logs/val_r3/`）：**3/40 = 7.5%**（libero_10 4: 0/5，libero_10 6: 0/5，goal 8: 2/5，goal 9: 0/5，object 9: 1/5，object 4: 0/5，spatial 6: 0/5，spatial 4: 0/5）。8 个服务端同时起，库的 3,613 段编码用了约 590 秒（单独起时 55–176 秒）。
- 链式脚本里的 `val_summary.py` 在 R3 的 val 之后崩了（`glob("*/task_*.json")` 把 `task_XX.layout.json` 也读进来，KeyError），链式脚本照常进到 R1 训练（05:29 开始）。修好（提交见 git log：`fix: val_summary skips task_XX.layout.json`）以后手动跑：`outputs/m3/val_r3.json`：528 次查询，1 次修补；置信度没有一次低于 0.65（0%），中位数 0.906，按第 4.3 节的规则阈值应改成 0.906。
- **这是第 9 节的情况**（R3 的闭环 val 低于 60%）：先报告、问要不要继续 M4。R1、R2 的训练照链式脚本继续（第 9 节只要求 M4 之前停下来）。
- 失败的样子（`task_XX.layout.json` 和每次查询的记录）：
  - 40 次里 39 次 VLM 规划器在第 1–3 次查询（第 25–75 步，多数是第 50 步）就说第一个子任务（抓）完成了，指针进到“放 / 搬运”段，之后一直说没完成；T_sub 一变就换成放置段的示范，夹爪随即合上（第一次合夹爪多在第 50 步，正好是新动作块的开头），合的时候离目标物体最近，但多数没抓住（手指合拢）。
  - 训练时的输入和评测时的输入对得上：libero_spatial 6 初始状态 0 的仿真画面（转正 + `resize_with_pad`）和 LeRobot 训练帧方向、颜色、布局一致（`.cache/tmp/sim_vs_lerobot_ts1.png`），状态文本 `399 443 863 840 506 514 917 76` 对训练回合第 0 帧的 `401 440 859 840 506 515 919 75`；VLA-0 检查点用同一评测循环 40/40；不用模型的核对通过。

### R3 val 之后的诊断（05:3x–06:2x；只为第 9 节的报告，不改任何设置，不碰测试用的初始状态）

- **换成真值规划器**（同样的 8 个任务 × 初始状态 40–44，`run_queue.py --tag diag_r3`，GPU 0–3 和 R1 训练共用，`outputs/diag/gt_r25/`）：**3/40**（goal 8: 2/5，spatial 4: 1/5，其余 0/5），和 VLM 规划器的 3/40 一样。所以主要不是规划器的问题。
- **真值规划器 + 每次只执行 8 步**（`--replan_steps 8`，只作诊断，`outputs/diag/gt_r8/`）：到 06:2x 为 0/30（还在跑）。
- **离线拟合**（`scripts/offline_fit.py`，`outputs/m3/offline_fit_r3.json`）：随机 96 个策略训练样本，用训练时的提示（同样的 3 段示范）贪心生成，和目标比：xyz + 转角的平均绝对误差 **52.3 个刻度**（0–1000），第一步 41.9；照抄第一段示范 79.9；目标离中值 500 的平均偏离 112.1；夹爪符号对 95.5%。模型比照抄示范好，但离拟合训练数据还远，像是没训够（1.75 遍；VLA-0 训了 64 遍）。

### 第 9 节：停下来问（12-09 06:2x）和用户的决定（12-10 06:1x）

- 12-09 06:2x 按第 9 节报告 R3 的闭环 val 3/40 < 60%，给了三个选项：A 照原计划（R1、R2 训完 → 阈值按规则定 → 冻结 → M4 → 报告），B 加预算重训或接着训，C 停在 M3。
- 12-10 06:1x 用户回复“1”，按第一个选项 **A** 理解：照原计划继续。训练任务上的数会远低于论文，留出任务上的比较意义有限，报告里照实写（任务书第 9 节的原话：“模型没训好，留出任务上的结论没有意义”）。
- 等回复期间链式脚本照常跑完了 R1、R2 的训练和 val（没有改任何东西）。

### R1、R2 训练和三个模型的闭环 val（链式脚本，12-09 05:29 – 12-10 04:17）

| 模型 | 训练查询 | 步数 | 遍数 | 每步（中位数） | 用时 | 峰值显存 | 前 100 步 / 最后 100 步的平均 loss | 遮掉的目标 token | 启动时的代码版本 |
|---|---|---|---|---|---|---|---|---|---|
| R3 | 146,036 | 4000 | 1.753 | 16.23 s | 18.2 h（12-08 10:56 – 12-09 05:08） | 22.9 GB | 0.777 / 0.271 | 24.95% | iv_m2-2-g1d263ad |
| R1 | 207,681（建库 + 策略训练） | 4000 | 1.233 | 3.37 s | 4.1 h（05:29 – 09:33） | 17.9 GB | 0.849 / 0.351 | 24.95% | iv_m1-3-g238be60 |
| R2 | 146,036 | 4000 | 1.753 | 16.23 s | 18.2 h（09:40 – 12-10 03:52） | 24.0 GB | 0.575 / 0.057 | 0 | iv_m1-5-g9374de0 |

- 三个模型都是 4000 条记录、第 0–3999 步、没有重复、没有非有限值，没有续训（`logs/m3/train_{r1,r2,r3}.log` 里没有 `resumed`）。第 2000、4000 步的检查点都在（`outputs/policy/{r1,r2,r3}/step_{2000,4000}`）。R2 不遮挡，它的 loss 是看着前面的正确数字接着写的 loss，和 R1、R3 不可比。
- 闭环 val（8 个训练任务 × 初始状态 40–44，阈值 0.65，`outputs/val/`，`outputs/m3/val_summary.json`；`scripts/check_cells.py` 对三份 val 格子都是 8/8 通过：`outputs/m3/cells_check_val_{r1,r2,r3}.json`）：

  | 模型 | libero_10 4 | libero_10 6 | goal 8 | goal 9 | object 4 | object 9 | spatial 4 | spatial 6 | 合计 | 查询 | 修补 | 低于 0.65 | 置信度中位数 | 阈值 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | R3 | 0/5 | 0/5 | 2/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | **3/40** | 528 | 1 | 0% | 0.906 | **0.906** |
  | R1 | 2/5 | 4/5 | 2/5 | 1/5 | 0/5 | 3/5 | 2/5 | 5/5 | **19/40** | 426 | 0 | — | — | — |
  | R2 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | **1/40** | 537 | 0 | 0% | 0.945 | **0.945** |

- **阈值**（第 4.3 节的规则：val 上低于 0.65 的查询占 10%–90% 就用 0.65，否则用 val 上置信度的中位数）：R3、R2 的 val 上都没有一次低于 0.65，所以 **R3 = 0.906，R2 = 0.945**（各自用自己的 val，12-08 17:4x 记下的做法）。M4 之前定下来，不再改。
- 看得到的现象（只记录，不据此改任何东西）：R1 第一次合夹爪的时刻分散在第 41–108 步；R2、R3 有一大半正好在一个动作块的开头（第 25、50、75 步），也就是 VLM 规划器说“抓完成了”、T_sub 换成放置段、换上放置段的示范（夹爪是合着的）之后的第一步。训练时每个查询帧都按自己的画面检索（示范和当前相位对得上），评测时同一子任务里沿用第一次检索到的示范（第 4.3 节：只在回合开头、T_sub 变了、置信度低于阈值时重检索），这是训练和评测之间的一个差别，报告里写出来。
- 诊断（R3，同样的 40 次 val，`outputs/diag/`，只用于报告）：真值规划器 3/40（第一次合夹爪不再落在块的开头，40 次里 24 次真值规划器判定抓住了物体）；真值规划器 + 每次执行 8 步 0/40；离线拟合见上。
- 补充（12-10 06:2x）：离线拟合对 R1、R2 也做了（`outputs/m3/offline_fit_{r1,r2}.json`，同样 96 个样本）：xyz + 转角的平均绝对误差 R1 **52.2**（52.25）、R3 **52.3**（52.29）、R2 **63.5**（63.55），第一步 R1 40.1、R3 41.9、R2 39.7，夹爪开合对的比例 R1 96.2%（96.25%）、R3 95.5%、R2 94.2%（94.17%）。R1 和 R3 离线拟合得一样好，闭环 val 却是 19/40 对 3/40。所以 12-09 给用户的报告里说的“模型没训够”只解释了绝对水平；R3 比 R1 差不能用离线拟合得更差来解释。闭环时和训练时的两处不同（沿用的示范、规划器给的 T_sub）可能是原因，M4 之后在 val 的初始状态上做了诊断（见 M4 之后的诊断）。这一条写进报告。

### 冻结（12-10 06:21–06:22，tag `iv_m3`）

- 提交 `de9e60b5931f9cb34b90805ea407385397f4e77c`（`de9e60b`），工作区干净；`scripts/freeze.py --write --steps 4000` 写 `outputs/m3/freeze.json`（121 个文件的 sha256，36 秒），然后 `git tag -a iv_m3`。冻结之前在这个提交上重跑了单元测试：`test_data.py` + `test_training_files.py` 13 passed（客户端环境），`test_server_session.py` 4 passed（VLM 环境）。
- S = 4000；阈值 R3 = 0.906289，R2 = 0.944810；规划器提示词版本 2。检查点：R1 / R2 / R3 = `outputs/policy/{r1,r2,r3}/step_4000`，RD-Encoder = `outputs/retriever/round_1`，规划器 = `models/Qwen3-VL-8B-Instruct`。
- 提示词的 sha256：`SYSTEM_VLA0` 1c9e67aa9ff96bd777ae5ed8fdf617ad601a317c2581dc7b4fad62cff509a7dd，`SYSTEM_ICL` 0abfba13f9cd4203b8a2016d2d6d87e722ddb755df5e0b17bfad5762fe6e28e5，`DECOMPOSE` e578ea09df9784699f0a26578225e682f46501e40c3549431d33d65453205a81，`DONE` d51621f0877161e5002790aeb3ad98d386c02624e432b34463f825a256ca471f。
- 受版本管理的 59 个代码文件（逐个在 freeze.json 里）；把“路径 sha256”逐行排好再取 sha256：`c21a5c81e439c25d53ca7f5b9047f2284c36bc25fce676db868b08acaf15750f`。
- 其余文件（子任务切分和起名的输出、数据、配置、模型）：

| 文件 | sha256 |
|---|---|
| `data/frames/frames.json` | `d1ce1b2cdbd8820dd4272876fc78576735d5ac7fcd3a241f378ceff2f1bf1aba` |
| `data/frames/top.u8` | `a5bad1826f9c7a91fd5409f3c86782f2183a65153351248cc6c40dcd659fc837` |
| `data/frames/wrist.u8` | `3d5cc3fc34dc3ae6a8645b11aacaf1498b7f588c97582dec1c796827f6e78f33` |
| `data/index/episodes.json` | `3d6c22a5f3a7782ac2a0704abe4719840e7d0de4aceff23a22c46bd93763552a` |
| `data/index/frames.npz` | `a508d26cef93239127a299c4703ca6e3213615cc1642aae50c251bdb0506a622` |
| `data/microdemos.json` | `04852e4a85a4f31fda014973b7841aa2576bbe42d83e8e3d024ddd0d0dfdd1fd` |
| `data/retrieval/policy_top3.json` | `391d3a65ba3dbe0bb940d3d851aecfb24d164d3f9533d6d1cf8f468d446e0ed1` |
| `data/retrieval/policy_top3.npy` | `5c6f3e7b3f426a4776c15c038444ebe00f5bafd421ecaba01fcc7f166623f7f0` |
| `data/segments.json` | `e75740d88229ea64df04fff41f419557b68fa7f588901bef70929a637540dabf` |
| `data/splits.json` | `54bf52586df51a9f98a127076be93a0dd0db80f0c036c22cb567465216818f9e` |
| `data/stats.json` | `2536860f925483b2c839b4f837ad110f2f589f16f79ecb9270a38a2fa684d073` |
| `data/subtask_names.json` | `c36a697a3e3668647f262768ca40f53df62e9a70468a9c91124e0df91607775d` |
| `data/task_map.json` | `01efc58d352c73d1993214cc8f71a7ec800d55ca83ae0a1acbd9698d266e2111` |
| `data/text_lengths.json` | `1aab1b29533c11326fe54e5000a21b3c1331c55e5746363f89ad43cad11f0f9a` |
| `env.sh` | `503d6855db65f1f973982189d35328375a340400239d291c26ca1c6546b16a8e` |
| `env_client.sh` | `f635274e9a995e6542dc3b1aa23e3c5aa6409cbf9039e0f7728497dcffad799a` |
| `libero_config/config.yaml` | `ba3d3f4a733498b6836a75483825bc41ca29dde94dcc68ed943691cbd3494b5c` |
| `planner/VERIFY.json` | `d46d498f92140c04d6999f48144dc078300fecc965a6dd21c0acf44c38e10867` |
| `planner/chat_template.json` | `5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce` |
| `planner/config.json` | `5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661` |
| `planner/generation_config.json` | `8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44` |
| `planner/model-00001-of-00004.safetensors` | `d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa` |
| `planner/model-00002-of-00004.safetensors` | `8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5` |
| `planner/model-00003-of-00004.safetensors` | `83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192` |
| `planner/model-00004-of-00004.safetensors` | `0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5` |
| `planner/model.safetensors.index.json` | `520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070` |
| `planner/preprocessor_config.json` | `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516` |
| `planner/tokenizer.json` | `a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7` |
| `planner/tokenizer_config.json` | `c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399` |
| `planner/video_preprocessor_config.json` | `7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13` |
| `planner/vocab.json` | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| `r1/chat_template.jinja` | `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4` |
| `r1/config.json` | `2316cbde6563332fe23e6c8551defa3d0902f578720fecdc6d203b7dcb87ca62` |
| `r1/generation_config.json` | `eee75954f89496bbb4183e9a21eb09595811168522575795a2b99e8087616d8a` |
| `r1/ici_vla_train.json` | `70a203c64033031e7e6cf9a3c7874b289c6787f8c6c6fa14719851bd8a860c28` |
| `r1/model.safetensors` | `2844319d4ba8420512a479ef6e8ad4cdc9466252630fbc3fe65fb4b8d1562ac0` |
| `r1/processor_config.json` | `fc83cd9623cc7440ddefbe56490ba9ed57f128b4aed2953c44fc02e088b1d1a1` |
| `r1/tokenizer.json` | `e7f40d827f0979b590df2ea423fde10697383a274695ce61932264248a658d01` |
| `r1/tokenizer_config.json` | `fd42a0b35a8d13cd473e88e310b50cbf1bccaa9eb60ed0fd873af5f8f0c59307` |
| `r2/chat_template.jinja` | `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4` |
| `r2/config.json` | `2316cbde6563332fe23e6c8551defa3d0902f578720fecdc6d203b7dcb87ca62` |
| `r2/generation_config.json` | `eee75954f89496bbb4183e9a21eb09595811168522575795a2b99e8087616d8a` |
| `r2/ici_vla_train.json` | `3e8c65e7cc725e246a87081d35a0432e05a401d5ca993a649064199f8a358ee0` |
| `r2/model.safetensors` | `90a2bbd01e0c6272ffcf54934e2a4b50b78beda644f18eaa154483285eb9ab6b` |
| `r2/processor_config.json` | `fc83cd9623cc7440ddefbe56490ba9ed57f128b4aed2953c44fc02e088b1d1a1` |
| `r2/tokenizer.json` | `e7f40d827f0979b590df2ea423fde10697383a274695ce61932264248a658d01` |
| `r2/tokenizer_config.json` | `fd42a0b35a8d13cd473e88e310b50cbf1bccaa9eb60ed0fd873af5f8f0c59307` |
| `r3/chat_template.jinja` | `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4` |
| `r3/config.json` | `2316cbde6563332fe23e6c8551defa3d0902f578720fecdc6d203b7dcb87ca62` |
| `r3/generation_config.json` | `eee75954f89496bbb4183e9a21eb09595811168522575795a2b99e8087616d8a` |
| `r3/ici_vla_train.json` | `67f9b42853a40e16ff5609f890e8479f8976f496d8039b0d4300143a34f7b691` |
| `r3/model.safetensors` | `74f9c025abcd94fddd6a2e7adea5a1ea8aa59d2b0da7178c1a5c79ae31095f56` |
| `r3/processor_config.json` | `fc83cd9623cc7440ddefbe56490ba9ed57f128b4aed2953c44fc02e088b1d1a1` |
| `r3/tokenizer.json` | `e7f40d827f0979b590df2ea423fde10697383a274695ce61932264248a658d01` |
| `r3/tokenizer_config.json` | `fd42a0b35a8d13cd473e88e310b50cbf1bccaa9eb60ed0fd873af5f8f0c59307` |
| `rd_encoder/chat_template.jinja` | `a47e6afb389f86f45be7810f17d2686fd42b2bec7ba6e6958abf85845af258c5` |
| `rd_encoder/config.json` | `362ce946d28b7d936fde745b725583e3bc973f75794b578eb7b762873e3ce79c` |
| `rd_encoder/generation_config.json` | `f2eb2794d8f4895848602558c1e774d2f05ceeba404eea534c78ddce5c9a4619` |
| `rd_encoder/model.safetensors` | `7520df32f83842d217d43ba79622f57e0ae1542c17eacd7c8344d2a5083b73b6` |
| `rd_encoder/processor_config.json` | `9bad9ac695bc9ab19314bc9d21e889e4c3126b925f020ffeab1b8e046095e7ba` |
| `rd_encoder/tokenizer.json` | `c885aa3472589b15df8aaf95c2388c75b2542add53a49a7fb2d14117e0e5d2ab` |
| `rd_encoder/tokenizer_config.json` | `939aaf1c9c3521823a0e33b85fa66996a152ea040bfe762970854b2c99d4d491` |

- RD-Encoder 和 `data/` 里 7 个文件的 sha256 和 M2 记下的（`logs/m2/sha256.txt`）相同；规划器 4 个 safetensors 和 M0 记下的相同。
- **M3 验收**：测速定 S = 4000（R3 18.2 小时 ≤ 20 小时，1.75 遍 ≥ 1 遍）；R3 → R1 → R2 按顺序训完，第 2000、4000 步的检查点都在，loss 没有非有限值；三个模型各跑了 40 次闭环 val；阈值按规则定好；冻结、打 tag `iv_m3`。R3 的 val 3/40 < 60%，按第 9 节停下来问过，用户选择照原计划继续。

## M4 评测（2026-12-10 06:22 – ）

- 06:22 `setsid nohup bash scripts/m4.sh`（日志 `logs/m4/m4.log`）：`freeze.py --verify` 通过（121 个文件全部相同，HEAD = `iv_m3`，35.6 秒）；`make_cells.py m4` 写 `outputs/cells/m4.json`（2,680 次）；`run_queue.py` 8 卡 × 每卡 3 个客户端，每卡一个服务端放 R1、R2、R3、RD-Encoder 和规划器，`--model_threshold r2=0.9448… r3=0.9063…`（日志 `logs/m4/`）。冻结之后 M4 期间不改任何受版本管理的文件（客户端启动时记 `git describe --dirty`）。
- 10:10 队列做完：140 格全部 `done`，没有失败，每格只跑了一次（140 次启动 / 140 格）；`check_cells.py --expect_iv iv_m3`（客户端和服务端的 `git describe` 都必须正好是 `iv_m3`）加检查点和阈值：**140/140 格通过**，合计 **343/2680** 次成功（`outputs/report/cells_check_m4.json`）。用时 06:23 → 10:10，3.8 小时（含 8 个服务端启动约 20 分钟：06:23 → 06:43，服务端日志里最后一条 vLLM 时间戳；8 个服务端同时编码库要约 880 秒），平均每次查询约 8 秒（每卡 3 个策略引擎 + 规划器 + 24 个客户端，比 M1 吞吐测试时的 4.5 秒慢）。没有砍格子。
- 06:50 用 `scripts/proc_scan.sh` 扫了 M4 期间正在跑的 77 个 ici_vla 进程（8 个服务端及其 EngineCore、24 个客户端、队列）：旧 shared 目录下 0 个路径、`~/.cache` 下 0 个（`logs/m4/proc_scan.txt`）。
- 10:11 把 `logs/m4/m4.log`、`logs/m4/queue_status.json` 复制到 `outputs/m4/`（报告从那里读 M4 的用时）。
- 结果（成功次数；训练任务每格 10 次，留出任务每格 50 次）：

  | 格子 | 成功 |
  |---|---|
  | R1 | 122/360 |
  | R2 | 32/360 |
  | R3 | 73/360 |
  | R1（留出） | 7/200 |
  | R3-L0 | 0/200 |
  | R3-L1 | 10/200 |
  | R3-L_all | 31/200 |
  | R2-L1 | 7/200 |
  | R2-L_all | 10/200 |
  | R3-L1 真值 | 13/200 |
  | R3-L_all 真值 | 38/200 |

  训练任务上四个套件的平均：R1 34.0%，R2 8.5%，R3 19.9%（论文 ICI-VLA 97.7%、Naive ICL 71.5%）。
- **M4 验收**：第 5 节的 2,680 次（加 M1 的 VLA-0 核对 40 次，共 2,720 次）全部齐全，没有砍格子，140/140 格通过核对（次数、初始状态、seed 7、replan 25、`--perturb none`、`layout_m1`、颜色修正、检查点、库、规划器、阈值、代码版本 `iv_m3`）；用时 3.8 小时 ≤ 20 小时。

### M4 之后的诊断（10:12–10:37，只在 val 的初始状态 40–44 上，只为解释，不改任何格子）

- `run_queue.py --cells outputs/diag/cells_rr.json --tag diag_rr --policy r3=…/step_4000 --model_threshold r3=1.01`：阈值 1.01 时每次查询都重新检索（不改代码）。R3 + VLM 规划器 **10/40**（`outputs/diag/vlm_rr/`），R3 + 真值规划器 **15/40**（`outputs/diag/gt_rr/`）；对照：冻结的规则下 R3 val 3/40，R1 19/40。所以示范沿用（不按当前画面重检索）是 R3 闭环差的一个原因，但拿掉以后 R3 仍低于 R1。报告第 4 节和局限里写了，结论只作解释。

## M5 报告（2026-12-10 10:1x – 10:4x）

- `scripts/make_report.py`（VLM 环境，`source env.sh; envs/vlm/bin/python scripts/make_report.py`）生成 `outputs/report/REPORT.md`（37,595 个字符）、`REPORT_inline.md`（9 张图都内嵌成 base64，4.8 MB，没有剩下的相对路径图）、`numbers.json`、`figures/`（训练任务和留出任务的成功率条形图、loss 曲线、留出任务检索来源、6 条检索时间线、4 张切分目检图）和 `prompt_example.txt`。
- 冻结以后只改过报告脚本（提交 de04266，`iv_m3-1-gde04266`），它不影响任何格子；M4 的 140 格都是 `iv_m3` 跑的（核对要求客户端和服务端的版本正好是 `iv_m3`）。报告脚本在 M4 期间是在 `.cache/tmp/next/` 的副本上改的，没有动受版本管理的文件。
- 按第 6 节的规则回答第 0 节的 5 个问题（报告第 0 节）：
  1. R3 在训练任务上四个套件的平均 19.9%（360 次合并 73/360），**没有复现**（论文 97.7%）。
  2. Target Action Masking：训练任务上 R3 对 R2 +11.4 个点，**高于**（p = 2.2e-6；论文 +26.2）；留出任务 L1 没有明显差别，L_all 高于（+10.5）。
  3. 上下文：训练任务上 R3 对 R1 −13.6 个点，**低于**（p = 2.6e-5）；留出任务 L1 没有明显差别，L_all 高于（+12.0）。
  4. 没见过的任务：R3-L0 0/200、R3-L1 10/200、R3-L_all 31/200、R1 7/200；R3-L1 对 R3-L0 +5.0（p = 0.002，不确定），对 R1 没有明显差别，按第 6 节的表结论是**不确定**；R3-L_all 对 R3-L1 高于（+10.5）。和已有模型（只作参照）：B0 27、B32 83、CF* 138 /200。
  5. 检索：L1 时放进提示的示范 53.1% 来自这个留出任务，L_all 时 99.4%；真值规划器对 VLM 规划器 L1、L_all 都没有明显差别。
- 和论文不同、或论文没写而由我们定的做法列在报告 1.1 的表里（24 行，第 1.1 节“论文没写的”7 项都有着落）。
