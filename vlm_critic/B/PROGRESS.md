# vlm_critic B：执行记录（7qgg5）

任务书 `$VC/GOAL.md` 第 5 节（B）。时间都是 UTC，主机 `t-20261203164853-7qgg5-worker-0`（下称 7qgg5）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$VC=$ZW/vlm_critic`，`$VA=$VC/A`，`$VB=$VC/B`。B 只写 `$VB` 和 `$VC/report/`。

## M0 环境（2026-12-07 11:33 – 13:08）

**机器**（`logs/m0/gpus.txt`、`logs/m0/disk.txt`、`logs/m0/network.txt`）
- `hostname`：`t-20261203164853-7qgg5-worker-0`。8 张 NVIDIA H20，每张 97,871 MiB，驱动 535.261.03（`nvidia-smi` 显示 CUDA 12.2）。CPU Intel Xeon Platinum 8457C，180 核；内存 1,882 GB；Ubuntu 20.04.5，内核 5.4.250。
- GPU 空闲（11:41 和 12:05 两次 `nvidia-smi`）：每张卡 3 MiB、利用率 0%，`--query-compute-apps` 没有进程。容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 716，`--auto-pause --process-scope nvml`）在，不算占用。
- 磁盘：`$VB` 所在的 vePFS（`/high_perf_store3/users`）9.7 PB，剩 2.3 PB；根目录 overlay 剩 1.2 TB。
- 网络（12:05，`curl` 走 `HTTPS_PROXY`）：hf-mirror.com 200，pypi.org 200，github.com 200，download.pytorch.org 200；huggingface.co 不通（000）。火山引擎 PyPI 镜像 `mirrors.ivolces.com/pypi/simple/` 不走代理直连 200，速度快。
- 代理是到 10.62.16.61 的 SSH 隧道，单连接只有约 0.1 MB/s（hf-mirror 的 LFS 文件 302 到 `cas-bridge.xethub.hf.co`，直连不通）。48 个并发连接测到约 1 MB/s，64 个并发的分段下载实际 2.6–6.7 MB/s。

**驱动和 CUDA 版本**
- 驱动 535 只能跑 CUDA 12 的版本（任务书第 1.5 节）。PyPI 上 torch 2.10.0 是最后一个默认 CUDA 12（12.8）的版本：2.11.0 起依赖 `cuda-toolkit==13.0.x`（`pypi.org/pypi/torch/<版本>/json` 的 `requires_dist`，12:00 查）。
- vLLM 0.19.1 是最后一个钉 torch 2.10.0 的版本（0.20.0–0.26.0 钉 2.11.0，0.28.0–0.32.0 钉 2.13.0，0.34.0 钉 2.14.0，都是 CUDA 13）。所以用 vllm 0.19.1 + torch 2.10.0+cu128（A 的零样本环境也是这一组，`$VA/logs/env/install_vlm.sh`）。
- TRL：1.13.0 是 vllm 附加依赖范围（`>=0.19.1,<=0.28.0`）包含 0.19.1 的最新版本；1.14.0 起要求 vllm ≥ 0.20。transformers 5.5.4（vllm 0.19.1 排除 5.0–5.4 和 5.5.0）。PEFT 0.22.0（任务书第 1.5 节的最新版）。
- 实测（`scripts/gpu_check.py`，`logs/m0/gpu_check.log`）：8 张卡上 torch 2.10.0+cu128 都能跑，bf16 8192×8192 矩阵乘 136–138 TFLOPS，Triton 3.6.0 内核、`torch.compile`、SDPA 都正常。

**训练环境** `$VB/envs/train`（`code/scripts/install_env.sh`，日志 `logs/m0/install_env.log`）
- Python 3.11.18（uv 的独立构建，装在 `$VB/envs/uv_python`），uv 0.13.11（`$VB/envs/tools`，pip 装的工具环境）。
- 包从火山引擎镜像装；镜像缺的（trl 1.13.0、peft 0.22.0 当时镜像上最高只有 1.9.0、0.19.1；mistral-common ≥ 1.10）从 pypi.org 下载：trl、peft 的 wheel 先下到 `$VB/.cache/wheels`，核对 PyPI 给的 sha256 后用 `UV_FIND_LINKS` 装；其余用 `UV_EXTRA_INDEX_URL=https://pypi.org/simple/`。
- 主要版本：torch 2.10.0（CUDA 12.8，cuDNN 9.10.2），triton 3.6.0，vllm 0.19.1，flashinfer 0.6.6，transformers 5.5.4，trl 1.13.0，peft 0.22.0，accelerate 1.16.0，datasets 5.2.0，numpy 2.2.6，pillow 13.0.0，h5py 3.16.0，pyarrow 26.0.1，scipy 1.17.1，qwen-vl-utils 0.0.14。完整 `pip freeze`（209 个包）见本文末尾附录，也存在 `logs/m0/pip_freeze_train.txt`。
- 没装 deepspeed：LoRA 用 DDP；如果 M1 决定全量微调，用 accelerate 的 FSDP。
- 环境脚本 `code/env.sh`：`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_HOME`、`TORCHINDUCTOR_CACHE_DIR`、`VLLM_CACHE_ROOT`、`FLASHINFER_WORKSPACE_BASE`、`CUDA_CACHE_PATH`、`MPLCONFIGDIR` 都在 `$VB/.cache/` 下；`HF_HUB_OFFLINE=1`（只在下载那一步设 0）；`PYTHONDONTWRITEBYTECODE=1`；`PYTHONPATH=$VB/vc_code:$VB/code`。

**模型下载**（`code/scripts/dl_hf.py`，日志 `logs/m0/download_qwen3vl8b_v2.log`）
- `Qwen/Qwen3-VL-8B-Instruct`，固定版本 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`（hf-mirror `/api/models/.../revision/...` 当时的 main，和 A 用的同一个），放在 `$VB/models/Qwen3-VL-8B-Instruct`。
- 11:33 先用 curl 每个文件一个连接下（`code/scripts/download_model.sh`），约 0.8 MB/s；11:50 停掉，改成 64 线程、32 MB 分段并发下载（`dl_hf.py`），curl 已下的前缀按完整分段接着用。不用 token。
- 12:34 下完（2,600 秒），4 个 safetensors 的大小和 sha256 都和镜像给的 LFS sha256 一致（`models/Qwen3-VL-8B-Instruct/DOWNLOAD.json`，`bad: []`）。每个文件的 sha256 在 `models/Qwen3-VL-8B-Instruct/SHA256SUMS`：
  - `model-00001-of-00004.safetensors` d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa
  - `model-00002-of-00004.safetensors` 8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5
  - `model-00003-of-00004.safetensors` 83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192
  - `model-00004-of-00004.safetensors` 0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5
  - 其余 11 个小文件（config、tokenizer、chat_template 等）也在 `SHA256SUMS` 里。

**vc 克隆**（12:06）：`/usr/bin/git clone --no-hardlinks $VA/code $VB/vc_code`，push 地址改成 `DISABLED_no_push`，当时 A 的 HEAD 是 a166a5e（还没打 `vc_a_m1`）。克隆前后 `$VA/code/.git` 和 `refs/heads/*` 的 mtime 不变（`logs/m0/va_git_mtime_{before,after}.txt`）。M1 之前只用它写代码和做冒烟，不用它出任何结果。

**冒烟测试**（第 5.2 节，`logs/m0/smoke/`）
- 遇到的两个问题，都已解决：
  1. `import vllm.model_executor.models.registry` 段错误（vLLM 起引擎时在子进程里检查模型结构，`LLM(...)` 因此失败）。二分导入顺序（`logs/m0/smoke/import_trace.log`）：我额外装的 scikit-learn 让 transformers 先导入 sklearn，之后 pandas 再导入 pyarrow 26.0.1 时崩溃；单独导入都正常，A 的环境同版本的 pyarrow 但没有 sklearn。12:44 卸掉 scikit-learn（用不到，打分用 scipy），`install_env.sh` 也去掉了。
  2. TRL 1.13 的 GRPO 和 vLLM 0.19.1 配合有两处错，都在 `scripts/grpo.py` 里绕开（不改 TRL）：
     - Qwen3-VL 的 M-RoPE 位置按 `mm_token_type_ids` 分段。TRL 自己把 prompt 左补齐，但前向时另调一次处理器生成 `mm_token_type_ids`，处理器默认右补齐，两者错位，`get_rope_index` 报形状不符。处理器改成 `padding_side="left"`（TRL 自己建处理器时也是左补齐）。
     - TRL 交给 vLLM 的 `prompt_token_ids` 里每张图已经展开成 64 个 `<|image_pad|>`，vLLM 0.19.1 又按每个 `<|image_pad|>` 展开一次，模型看到的提示是错的。`scripts/diag_logprob.py` 单卡核对：同一批回答，vLLM 和 HF 模型逐 token 对数概率的平均差，按文本给提示是 0.02–0.03，按展开后的 token 给是 0.22–0.52（最大 12.3），把连续的 `<|image_pad|>` 收成一个再给 vLLM 又回到 0.02–0.03，vLLM 返回的 `prompt_token_ids` 和处理器展开的逐个相同。GRPO 里包一层 `LLM.generate` 做这个收缩。修好前 TRL 的 `sampling_logp_difference/mean` 是 0.31–0.34、重要性采样比均值 1e-5（几乎所有回答被屏蔽），修好后 0.023、0.68–0.80。
- **vLLM 读 9 张图生成**（`scripts/smoke_vllm.py`，GPU 0，`outputs/smoke/vllm_smoke.json`）：A 的 `demo_gx` val 里 64 个有 8 张俯视图的 `done` 查询，每个 9 张 256×256 图，提示平均 729 个 token（每张图 64 个视觉 token）。模型加载 22 秒、占 16.97 GiB，`gpu_memory_utilization` 0.85 时 KV 缓存 61.4 GiB（446,880 个 token），起引擎共 112 秒。只答模式 64 个查询 11.0 秒（第一批含编译），64 个都读出了 yes/no；推理模式 6.1 秒（10.6 个/秒，共生成 16,371 个 token），62 个有 `<answer>`，2 个没有（读出 0.5）。底座模型的推理不写 `<think>` 标签：64 个回答都以 "Let's think step by step." 开头，62 个以 `<answer>yes|no</answer>` 结尾。
- **SFT 走 3 步**（`scripts/sft.py`，8 卡，`outputs/smoke/sft/run.json`）：LoRA r 64（可训练 174.6M / 8.94B 参数），全局 batch 64（每卡 8），bf16，梯度检查点。每卡峰值显存 23.2 GiB；第 1 步 7.7 秒，之后约 3.5 秒一步（含数据读取，每卡 6 个读数进程）。
- **GRPO 走 3 步**（`scripts/grpo.py`，8 卡，vLLM 同卡，`outputs/smoke/grpo/`）：每步 32 个提示 × 8 个回答，回答最长 384 token。每步 38–42 秒（第 1 步含 vLLM 预热），每卡 torch 峰值显存 56 GiB（另有 vLLM 的 0.3 × 97.5 GiB）。回答平均 242–263 个 token，截断 3–7%；准确率奖励均值 0.60–0.73，格式奖励 0（底座不写 `<think>`），8 个回答奖励全相同的组占 19–47%；KL 第 3 步 0.0011。
- 按这个速度估：SFT 6 万个查询 938 步约 55 分钟；GRPO 400 步约 4.5 小时（不含 val）。

**M0 验收**：8 卡空闲；训练环境装好、版本见上；Qwen3-VL-8B-Instruct 下好、sha256 和镜像一致；读 9 张图生成、SFT 1 步、GRPO 1 步都通过，显存和速度见上。没有第 9 节的情况（8 张卡、每张 97,871 MiB；hf-mirror 和 PyPI 能访问；模型在 535 驱动上用 CUDA 12.8 的 torch 能跑）。代码提交 230f0de、5242d32。

## M1 训练代码和两个先导模型（2026-12-07 13:08 – 17:00）

**vc 版本**（13:10）：`$VA/DONE_STAGE1.json`（12:48 写）出来后，`git -C $VB/vc_code fetch --tags origin`，`checkout --detach vc_a_m1`（4730ddd）。fetch 前后 `$VA/code/.git` 顶层的 mtime 不变（`logs/m0/va_git_{before,after}_fetch.txt`）。`vc/prompts.py` 的 sha256 1542ad41…、`episodes.jsonl` 的 d5464eca…、三个 val 查询文件的 sha256 都和 `DONE_STAGE1.json` 相同。

**训练前定好的做法**（13:15，任何训练和 val 之前）
- 代码：`code/vcb/`（`guard` 审计钩子、`chat` 提示和画面、`trainq` 训练查询、`sft_data` SFT 输入）和 `code/scripts/`（`make_train_queries`、`sft`、`grpo`、`merge_lora`、`infer`、`score`）。数据、查询规则、提示词、读出和打分全部来自 `vc_code`（不改）。
- **训练查询**（`vcb/trainq.py`，第 5.3 节）：只用 `role == "train"` 的回合（留出任务的回合 role 都是 test_unseen）。查询字典由 `vc.queries` 的同一套字段和规则逐个时间点生成；和测试的两处不同：时间点在回合里随机取；`sub` 的参照在同任务其余有子任务的训练示范里随机取（不含自己）。每个查询按（来源，类型，标签）分格抽：
  - `done` hdf5：只用最后一帧满足目标的示范（和测试集一样，27 条不满足的不进 `done`）；正例 t 在 [成功帧, T−1] 均匀取，负例在 [0, 成功帧) 均匀取。
  - `done` gxllll：都是负例，t 在 [0, T−1] 均匀取。
  - `done` 新回合（M2）：正例取成功回合，t 在 [成功帧, T−1]；负例回合在全部训练回合里均匀取，t 在它标签为 0 的帧里均匀取。
  - `done` Minhao（M2）：只有第 0 帧和最后一帧有标签。正例 = 成功续写的最后一帧；负例一半是随机续写的第 0 帧，一半是失败续写的最后一帧。
  - `sub`（hdf5、新回合）：回合均匀取，参照均匀取，k 在参照的子任务里均匀取；正例 t 在 [回合自己同名子任务的结束帧, T−1]，负例 t 在 [0, 结束帧)，回合没有这个子任务时 t 在全部帧里取。
- **分层**：查询按块排列，SFT 每块 64 个（正好一个全局 batch），GRPO 每块 32 个（正好一步的提示）；每块里每个格子的个数固定，块内打乱，训练时按顺序读（SFT 用顺序采样器，accelerate 把第 i、i+8、… 个 micro-batch 给第 i 张卡，所以一步正好用掉一块；GRPO 用 `shuffle_dataset=False`）。每块正负各半。
  - `demo`（sft_demo）：done 正 16 / 负 16，sub 正 16 / 负 16，全是 hdf5。
  - `x`（sft_x）：done 正 16（hdf5）/ 负 8（hdf5）+ 8（gxllll），sub 同 demo。和 `demo` 只差 done 负例的一半换成 gxllll 失败。
  - `s`（sft_s，M2）：done 正 = hdf5 5 + 新回合 6 + Minhao 5，done 负同样 5 + 6 + 5；sub 正 = hdf5 8 + 新回合 8，负同样。Minhao 10/64 = 15.6%（≤ 20%）。
  - `s32`（rl_base、rl_sft 的 GRPO 提示，M2）：done 正 = 3 + 3 + 2，负同样；sub 正 = 4 + 4，负同样。Minhao 4/32 = 12.5%。
  - 规模：每个 SFT 文件 60,000 个查询（938 块），GRPO 文件 25,600 个提示（800 步 × 32，够加到 800 步）。抽样种子 = crc32(数据名)。
- **SFT**（`scripts/sft.py`）：TRL 1.13 `SFTTrainer`，自写 collator（只答模式提示，回答是 `yes<|im_end|>` 或 `no<|im_end|>`，loss 只算这 2 个 token；提示的 token 和推理时逐个相同，`tests/test_rewards_and_inputs.py` 核对）。LoRA r 64、alpha 128、dropout 0.05，目标是语言模型每层的 q k v o gate up down（视觉塔和 merger 冻结，lm_head 不加）；学习率 1e-4，cosine，warmup 3%，全局 batch 64（8 卡 × 8），bf16，SDPA 注意力，梯度检查点，1 遍，取最后的检查点；梯度裁剪 1.0，不加 weight decay。
- **LoRA 还是全量微调**（第 5.4 节，只在这里决定一次）：`sft_demo` 用两种做法各训一次，只看 val 选。全量微调：同样的数据和步数，语言模型全部参数可训（视觉塔和 merger 冻结），学习率 1e-5（LoRA 的 1/10），其余相同，FSDP。记 V = `demo_gx` val 的 AUC_end、`demo_gx` val 的 F1@10、`branch` val 的 AUC_end 三者的平均。全量的 V 比 LoRA 高 0.02 以上才换全量，否则用 LoRA（默认、便宜，GRPO 也简单）。选定后 5 个模型都用这一种。
- **评测**（`scripts/infer.py`）：A 的零样本方法同样的引擎设置和读出（vLLM 0.19.1，bf16，`max_model_len` 6144，前缀缓存，batch 192，只答模式贪心 1 个 token 取 top-20 对数概率，推理模式贪心最多 1024 个 token，读出函数 `answer_prob` 直接从 `vc_code/scripts/run_vlm.py` 导入）。LoRA 先合并进底座再给 vLLM（`scripts/merge_lora.py`）。打分用 `vc.score.score_method`（`scripts/score.py`，预测在 `outputs/predictions/`，指标写 `outputs/metrics/`）。
- **防泄漏**：训练、造数据和 val 的脚本都先装 `vcb.guard` 审计钩子：train 模式下打开任何 `*_test_seen_*` / `*_test_unseen_*` 查询文件、B 的测试预测或 A 的 `outputs/predictions`、`outputs/metrics` 都直接报错；val 模式同样不许碰测试预测和 A 的结果（vc.score 要读一个集合的全部查询文件来认回合，所以查询文件可读）。

**训练查询**（13:10，`scripts/make_train_queries.py --datasets demo x`，`data/train_queries/summary.json`）：`sft_demo.jsonl` 和 `sft_x.jsonl` 各 60,032 个查询（938 块 × 64），全是 train 角色；`sft_demo` 碰到 5,040 条训练示范（参照 5,024 条），`sft_x` 另有 605 条 gxllll 训练失败里的 7,504 个 `done` 负例。文件 sha256 分别是 57f2a60b… 和 5e9638f4…。
**第 5.3 节的测试**（`tests/`，13:10，vc_a_m1）：12 个通过，5 个跳过（要新回合的 `s`/`s32` 和 `rollout` val 文件，M2 再跑）。通过的包括：采样器的所有回合池都是 train 角色、生成的查询（含参照）都是 train 角色且标签和 vc 的标签函数一致、每块的格子个数和正负各半、训练文件里的回合都是 train 角色、按测试规则生成的 `demo_gx` val `done`/`sub` 和 `branch` val `done` 与 A 的文件逐条相同（14,006 / 45,397 / 1,440 条）、train 模式下打开任何测试查询文件都报错、整个测试过程没打开过测试查询文件。

**sft_demo（LoRA）**（13:10–14:01，`logs/m1/sft_demo.log`，`outputs/checkpoints/sft_demo/`）：938 步，3.2 秒/步，共 50 分钟；平均 loss 0.083，最后 5 步的回答 token 准确率 0.995；每卡峰值显存 23.2 GiB。
- val（14:05–14:14，`scripts/eval_model.sh`，`outputs/metrics/sft_demo.json`）：合并 LoRA 进底座（`models/sft_demo`，处理器和底座逐项相同，100 个查询 × 两种模式的提示文本相同）。`demo_gx` val：AUC_end 0.965，AUC_first 0.532，F1@10 0.872，F1@5 0.703，ρ 0.940；`branch` val：AUC_end 0.876，AUC_first 0.549，分叉排序 0.883。61k 个查询的读出状态全是 ok。速度：`done` 每卡 9.7 个/秒，`sub` 27 个/秒。
- V（三项平均）= (0.965 + 0.872 + 0.876) / 3 = 0.904。

**全量微调的冒烟**（14:03）：FSDP full_shard，fp32 主权重，语言模型 8,190.7M 参数可训，3 步每卡峰值 23 GiB，保存出一个 35 GB 的 fp32 safetensors，能用。14:15 起训 `sft_demo_full`（同样数据，学习率 1e-5），约 4.8 秒/步。
- 推理模式下的回答格式（14:20，GPU 7，`scripts/probe_format.py`，64 个训练提示 × 8 次采样，温度 1.0，最长 384 token，照 GRPO 的取样；`logs/m1/probe_format_*.log`）：
  - 底座：512 个回答里 482 个有 `<answer>`，357 个答对；0 个符合完整格式（底座不写 `<think>`，用 "Step 1: …" 写推理）；64 组里 39 组奖励不全相同。
  - sft_demo：506 个只回一个 `yes`/`no`，6 个有 `<answer>`，0 个符合完整格式；64 组里只有 5 组奖励不全相同。贪心解码时 64 个 val 查询全部没有 `<answer>`（`outputs/smoke/vllm_sft_demo_reason.jsonl`）。
  - 含义：只答模式的 SFT 模型基本不再按推理提示的格式回答，`rl_sft`（从 `sft_s` 起）开始时几乎拿不到准确率奖励（准确率奖励要求有 `<answer>`，和推理模式的读出一致：没有 `<answer>` 读出就是 0.5）。按任务书照做，不改奖励；报告里写明这一点。

**sft_demo_full（全量微调）**（14:15–15:36，`logs/m1/sft_demo_full.log`）：938 步，5.1 秒/步，共 81 分钟；平均 loss 0.088；每卡峰值 23 GiB。val（15:37–15:53，`outputs/metrics/sft_demo_full.json`）：`demo_gx` AUC_end 0.981，F1@10 0.886，F1@5 0.769，ρ 0.933，AUC_first 0.525；`branch` AUC_end 0.887，分叉排序 0.895，AUC_first 0.458。

**LoRA 还是全量：用 LoRA**（15:54，按 13:15 定的规则）：V(全量) = (0.9808 + 0.8864 + 0.8869) / 3 = 0.9180，V(LoRA) = (0.9650 + 0.8722 + 0.8761) / 3 = 0.9044，差 0.0136 < 0.02，不换。之后 5 个模型都用 LoRA r 64。`sft_demo_full` 只用来做这个决定，不进报告的比较；检查点留在 `outputs/checkpoints/sft_demo_full/`。

**sft_x（LoRA）**：15:55 起训。
- 15:55–16:46 训完（`logs/m1/sft_x.log`）：938 步，3.2 秒/步，共 50 分钟；平均 loss 0.075；每卡峰值 23.2 GiB。
- val（16:47–16:57，`outputs/metrics/sft_x.json`）：`demo_gx` AUC_end 1.000，AUC_first 0.99995，F1@10 0.863，F1@5 0.700，ρ 0.937；`branch` AUC_end 0.829，AUC_first 0.536，分叉排序 0.867。读出状态全是 ok。
- 读法（只看 val）：加了 gxllll 失败以后，`demo_gx` 的第 0 帧就能把示范和 gxllll 分开（AUC_first 从 sft_demo 的 0.532 到 1.000），也就是学到了来源；同来源的 `branch` 上 AUC_end 从 0.876 降到 0.829。

**M1 小结**（17:00）

| 模型 | 做法 | demo_gx val AUC_end | AUC_first | F1@10 | F1@5 | ρ | branch val AUC_end | AUC_first | 分叉排序 |
|---|---|---|---|---|---|---|---|---|---|
| sft_demo | LoRA | 0.965 | 0.532 | 0.872 | 0.703 | 0.940 | 0.876 | 0.549 | 0.883 |
| sft_x | LoRA | 1.000 | 1.000 | 0.863 | 0.700 | 0.937 | 0.829 | 0.536 | 0.867 |
| sft_demo_full | 全量（只用于决定） | 0.981 | 0.525 | 0.886 | 0.769 | 0.933 | 0.887 | 0.458 | 0.895 |

数字来自 `outputs/metrics/<模型>.json`；`outputs/report/REPORT_B.md` 由 `scripts/make_report_b.py` 生成。

**M1 验收**：vc 克隆在 `vc_a_m1`，第 5.3 节的测试通过（12 项，另 5 项要第二阶段数据）；`sft_demo`、`sft_x` 训完，在 `demo_gx`、`branch` 的 val 上测完；定下用 LoRA；`$VB/code` 打 tag `vc_b_m1`。没有第 9 节的情况（loss 没有 NaN 或发散；测试没发现测试数据进训练；没发现 vc 的 bug）。

## M2 SFT 主模型（2026-12-07 17:01 – 18:34）

**vc 版本**（17:01）：`$VA/DONE_DATA.json`（15:25 写）出来后，`git -C $VB/vc_code fetch --tags`，`checkout --detach vc_a_m2`（452d269）。fetch 前后 `$VA/code/.git` 顶层 mtime 不变（`logs/m0/va_git_{before,after}_fetch2.txt`）。`episodes.jsonl`（33,500 行，sha256 1bba174a…）、`vc/prompts.py`（和 vc_a_m1 相同）、5 个 val 查询文件（`demo_gx` done/sub、`branch` done、`rollout` done/sub）的 sha256 都和 `DONE_DATA.json` 相同。M1 的 `sft_demo`、`sft_x` 是在 vc_a_m1 上训和测的；第一阶段的 16,700 行和 10 个查询文件在 vc_a_m2 里逐字节不变（`DONE_DATA.json`），所以不重训。

**第 5.3 节的测试**（17:02，vc_a_m2）：17 项全部通过，比 M1 多出的是：`s`、`s32` 两个数据的抽样（回合和参照都是 train 角色、标签对、每块格子个数和正负各半），按测试规则生成的 `rollout` val `done`（33,415 条）和 `sub`（44,706 条）与 A 的文件逐条相同。

**训练查询**（17:03，`make_train_queries.py --datasets s s32`，`data/train_queries/summary.json`）
- `sft_s.jsonl`：60,032 个查询（938 块），hdf5 24,388（40.6%）、新回合 26,264（43.8%）、Minhao 9,380（15.6%）；碰到 19,376 条训练回合；全是 train 角色；sha256 de157268…。
- `grpo_s.jsonl`：25,600 个提示（800 块 × 32），hdf5 11,200、新回合 11,200、Minhao 3,200（12.5%）；sha256 06edcb63…。
- 两个文件生成后再跑一次“训练文件只含 train 角色”的测试：通过。

**sft_s（LoRA）**：17:04 起训（`logs/m2/sft_s.log`），约 3.2 秒/步。

**M3 事先定好的做法**（17:05，任何 RL 训练之前）
- `rl_base`：起点 Qwen3-VL-8B-Instruct；`rl_sft`：起点是合并后的 `sft_s`（`models/sft_s`）。提示 `data/train_queries/grpo_s.jsonl`，按顺序读，400 步用前 12,800 个，加到 800 步时用到 25,600 个。
- 推理模式提示（`vc.prompts`，和 `zs_qwen3vl8b_cot` 相同）；每个提示 8 个回答，温度 1.0，回答最长 384 token，每步 32 个提示（8 卡 × 每卡 8 个回答 × 梯度累积 4），400 步，每 50 步存检查点（含优化器状态，能接着训）。
- 奖励：答对 1 分（第一个 `<answer>` 后面的词是 yes/no，和标签一致）+ 格式 0.1 分（整段是 `<think>…</think><answer>yes|no</answer>`）。TRL 1.13 没有 DAPO 的动态采样，所以用普通 GRPO；奖励全相同的组没有梯度，比例记作 `frac_reward_zero_std`。
- LoRA 和 SFT 相同（r 64、alpha 128、dropout 0.05、语言模型的 q k v o gate up down，视觉塔冻结）。任务书没定的：学习率 1e-5（TRL 的 VLM GRPO 例子的 LoRA 学习率），warmup 3% 之后不变（这样能接着训到 800 步）；beta 0.001（为了记录到起点的 KL；DeepSeek-R1 的值，TRL 文档里写的）；其余用 TRL 默认（loss_type dapo、epsilon 0.2、组内奖励标准化、vLLM 重要性采样修正 sequence_mask）。
- 记录：每步的 loss、奖励（总的、准确率、格式）、`frac_reward_zero_std`、回答长度和截断比例、KL、熵（`outputs/checkpoints/<模型>/log_history.jsonl`），每 10 步记一组回答的原文（`completions_sample.jsonl`）。
- **选检查点**（`scripts/sweep_ckpts.py`）：每个检查点合并进起点，在 `rollout` val 的最后一帧 `done` 查询（1,440 条，每条回合一条，AUC_end 只用这些）上用推理模式跑（贪心、最多 1024 token、A 的读出），用 `vc.score` 算 AUC_end，取最高的，平局取更早的步。也记平衡准确率（阈值 0.5）和回答长度，作“val 准确率”曲线。
- **加到 800 步**：只在选中的是第 400 步（最后一个检查点）时，从 checkpoint-400 接着训到 800 步（学习率不变），再测 450–800 的检查点，在全部 16 个里按同一规则选。每个 RL 模型（含选检查点）不超过 12 小时；时间不够先不加 800 步，再砍 `rl_sft`。
- 选定以后：用 `scripts/plan_fraction.py` 按 A 的子集规则（`DONE_STAGE1.json` 的 `subset_rule`，`vc.queries.choose_fraction`）从该模型自己的 val 吞吐估全部 val 和测试查询的时间，定 f；然后在全部 val 文件上跑（val 和 test_seen 用同一个 f，test_unseen 不缩），算阈值。
- 17:04–17:50 训完（`logs/m2/sft_s.log`）：938 步，3.2 秒/步，共 50 分钟；平均 loss 0.093；每卡峰值 23.2 GiB。
- val（17:51–18:10，`outputs/metrics/sft_s.json`，5 个 val 文件 139k 个查询，1,082 秒，读出状态全是 ok）：
  - `demo_gx`：AUC_end 0.998，AUC_first 0.476，F1@10 0.842，F1@5 0.660，ρ 0.933。
  - `rollout`：AUC_end 0.978，AUC_first 0.541，F1@10 0.826，F1@5 0.669，ρ 0.928。
  - `branch`：AUC_end 0.979，AUC_first 0.520，分叉排序 0.940。
- `sft_demo`、`sft_x` 在 `rollout` val 上（18:10–18:34，`logs/m2/eval_sft_{demo,x}_rollout.log`，指标文件里 demo_gx、branch 的 val 数不变）。

**M2 小结**（18:34，`rollout` val，`outputs/metrics/<模型>.json`）

| 模型 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | θ_sub | θ_done |
|---|---|---|---|---|---|---|---|
| sft_demo | 0.777 | 0.521 | 0.736 | 0.613 | 0.930 | 0.438 | 0.133 |
| sft_x | 0.900 | 0.526 | 0.659 | 0.555 | 0.865 | 0.0019 | 2.1e-7 |
| sft_s | 0.978 | 0.541 | 0.826 | 0.669 | 0.928 | 0.531 | 0.469 |

- `sft_x` 在新回合上的分数整体压得很低（val 上选出的 θ_done 是 2.1e-7、θ_sub 是 0.0019）：它把 gxllll 失败都学成了“没完成”，同一个策略的新回合（π0 类回合）大多也被判成没完成；AUC_end 仍有 0.900，说明排序还在。
- 读法只看 val，测试集在 M4 才跑。

**M2 验收**：`sft_s` 训完；三个 SFT 模型在 `rollout` val 上测完（还有 `demo_gx`、`branch` val）。没有第 9 节的情况。

## M3 RL（2026-12-07 18:34 – 12-08 03:02，训练和选检查点）

**rl_base**（18:34 起，`logs/m3/rl_base.log`，`outputs/checkpoints/rl_base/`）：从底座起，`grpo_s.jsonl` 按顺序读。每步约 38–41 秒（8 卡；vLLM 同卡生成 256 个回答，再算对数概率、参照模型和 4 次梯度累积），400 步约 4.5 小时。
- 前 150 步（每 25 步平均，`log_history.jsonl`）：

  | 步 | 准确率奖励 | 格式奖励 | 奖励全相同的组 | 回答长度 | KL |
  |---|---|---|---|---|---|
  | 1–25 | 0.644 | 0 | 0.35 | 251 | 0.003 |
  | 26–50 | 0.663 | 0 | 0.41 | 217 | 0.102 |
  | 51–75 | 0.695 | 0 | 0.42 | 184 | 1.256 |
  | 76–100 | 0.705 | 0 | 0.54 | 132 | 0.857 |
  | 101–125 | 0.723 | 0 | 0.52 | 142 | 1.661 |
  | 126–150 | 0.744 | 0 | 0.53 | 205 | 0.470 |

- 格式奖励一直是 0：底座和训练中的模型都不写 `<think>` 标签（用 "Step 1: …" 推理），但几乎都以 `<answer>yes|no</answer>` 结尾（第 65、102、107 步各 256 个回答里 254–256 个），所以准确率奖励照常起作用。
- KL（TRL 的 k3 估计，逐 token 平均）有尖峰（第 65 步 15.7、第 102 步 4.0），看那几步的回答（`completions/completions_000xx.parquet`）没有重复或乱码；loss 和梯度范数平稳（梯度范数 0.08 → 0.04），没有 NaN，不算发散。beta = 0.001，KL 项对梯度的影响很小。
- vLLM 和训练模型逐 token 对数概率的平均差从 0.023 升到 0.055，序列级重要性采样比的均值 0.4–0.75（TRL 的 `sequence_mask` 把比值超过 3 的回答屏蔽；比值是逐 token 差的和，长回答更容易超出），一部分回答因此不进梯度。这是 TRL 默认的做法，没改。
- 151–400 步（每 50 步平均；KL 用中位数，因为有尖峰：第 116 步 24.7、第 208 步 200.6，同样没有 NaN、梯度范数正常）：

  | 步 | 准确率奖励 | 奖励全相同的组 | 回答长度 | KL 中位数 |
  |---|---|---|---|---|
  | 151 – 200 | 0.735 | 0.51 | 228 | 0.318 |
  | 201 – 250 | 0.733 | 0.51 | 227 | 0.319 |
  | 251 – 300 | 0.750 | 0.59 | 214 | 0.553 |
  | 301 – 350 | 0.759 | 0.63 | 208 | 0.576 |
  | 351 – 400 | 0.764 | 0.64 | 229 | 0.622 |

- 18:35–22:58 训完 400 步（15,718 秒，39.3 秒/步，每卡 torch 峰值 56.6 GiB）。
- **选检查点**（22:58–23:24，`outputs/sweeps/rl_base/summary.json`，rollout val 最后一帧 `done`，1,440 条回合，1,003 条成功，推理模式，读出状态全是 ok）：

  | 步 | val AUC_end | 平衡准确率 @0.5 | 回答平均 token |
  |---|---|---|---|
  | 50 | 0.8215 | 0.711 | 200 |
  | 100 | 0.8503 | 0.741 | 202 |
  | 150 | 0.8472 | 0.727 | 231 |
  | 200 | 0.8508 | 0.756 | 248 |
  | 250 | 0.8551 | 0.745 | 229 |
  | 300 | 0.8675 | 0.775 | 232 |
  | 350 | **0.8739** | 0.788 | 220 |
  | 400 | 0.8722 | 0.783 | 244 |

  选第 350 步。最高的不是最后一个检查点，按事先的规则不加到 800 步。共用 17,390 秒（4.8 小时）。

**rl_sft**（23:24 起，`logs/m3/rl_sft.log`）：从 `models/sft_s` 起。开头和 M1 的预测一致：sft_s 在推理提示下只回一个词，前 9 步回答平均 2–4 个 token，准确率奖励 0–0.07，84–100% 的组奖励全相同；第 10 步起开始写 `<answer>`，第 12 步准确率奖励 0.70、第 20 步 0.98，回答长到约 60 个 token（简短推理后给 `<answer>`）。每步约 27–30 秒（回答短）。

**子集规则的 f（SFT 模型）**（23:50，任何测试之前，`scripts/plan_fraction.py`，`outputs/plans/<模型>.json`）：按各模型自己 val 跑时每卡的吞吐（每个 val 文件取最慢那张卡的整体速度，再按 `done`/`sub` 取最慢的文件）和 `DONE_DATA.json` 的查询数估全部 val + 测试查询在 8 卡上的时间（test_unseen 另加 240 秒起引擎），2 小时以内取 f = 1：

| 模型 | done 个/秒/卡 | sub 个/秒/卡 | test_unseen 估计（秒） | val + test_seen 估计（秒） | f |
|---|---|---|---|---|---|
| sft_demo | 10.98 | 26.79 | 1,411 | 1,960 | 1 |
| sft_x | 12.24 | 26.90 | 1,326 | 1,842 | 1 |
| sft_s | 10.25 | 26.77 | 1,469 | 2,040 | 1 |

RL 模型的 f 在选好检查点以后、跑 val 之前用推理模式的吞吐（每个 val 文件均匀取 1,200 个查询，`outputs/throughput/`）算。
- 记录（00:10）：为了估 A 什么时候写 `DONE_A.json`，读了 `$VA/PROGRESS.md` 的 M3 一节（过滤掉了含测试指标的行）。看到的是 A 的 val 数和 A 测试运行的读不出比例，没有测试指标；B 的模型和检查点在此之前已按事先的规则定好（`rl_base` 第 350 步），`rl_sft` 也按同一规则选，不受影响。M5 以前不再读 A 的进度文件。
- rl_sft 前 84 步（每 25 步平均）：准确率奖励 0.558 → 0.942 → 0.936 → 0.951；奖励全相同的组 0.76 → 0.90；回答长度 31 → 57 → 32 → 14 token（越来越短，基本只剩 `<answer>…</answer>`）；KL 中位数 0.16–0.57；每步 28–30 秒。
- rl_sft 85–203 步：准确率奖励 0.95–0.96，奖励全相同的组 0.92–0.96（大多数组 8 个回答都对，梯度很少），回答 8–13 个 token：模型直接输出 `<answer>yes</answer>` 或 `<answer>no</answer>`，不写推理（`completions_sample.jsonl` 第 200 步）。也就是 RL 只教会了它用 `<answer>` 标签，判断仍是 sft_s 的直答。KL 中位数缓慢升到 1.1；每步 25–26 秒。
- 23:24–02:39 训完 400 步（11,473 秒，28.7 秒/步，每卡 torch 峰值 54–56.5 GiB）。201–400 步每 50 步：

  | 步 | 准确率奖励 | 奖励全相同的组 | 回答长度 | KL 中位数 |
  |---|---|---|---|---|
  | 201 – 250 | 0.960 | 0.97 | 8 | 0.908 |
  | 251 – 300 | 0.962 | 0.97 | 8 | 0.836 |
  | 301 – 350 | 0.966 | 0.98 | 9 | 0.771 |
  | 351 – 400 | 0.965 | 0.97 | 9 | 0.774 |

- **选检查点**（02:39–03:02，`outputs/sweeps/rl_sft/summary.json`，同 rl_base 的做法，读出状态全是 ok）：

  | 步 | val AUC_end | 平衡准确率 @0.5 | 回答平均 token |
  |---|---|---|---|
  | 50 | 0.9551 | 0.928 | 53.9 |
  | 100 | **0.9840** | 0.952 | 8.0 |
  | 150 | 0.9813 | 0.951 | 8.0 |
  | 200 | 0.9811 | 0.950 | 8.0 |
  | 250 | 0.9821 | 0.942 | 8.0 |
  | 300 | 0.9820 | 0.945 | 8.0 |
  | 350 | 0.9801 | 0.944 | 8.0 |
  | 400 | 0.9796 | 0.950 | 8.0 |

  选第 100 步，不加到 800 步。共 13,094 秒（3.6 小时）。第 100 步以后的回答都是 8 个 token（`<answer>yes|no</answer>`），读出位置的 yes 概率仍是连续值。

**选定的 RL 模型、f 和 val**（03:02 起，`logs/m3/finalize_*.log`，`scripts/finalize_rl.sh`）
- `rl_base` = checkpoint-350 合并进底座（`models/rl_base`，`CHOSEN.json`）。推理模式吞吐（03:03–03:05，每个 val 文件均匀取 1,200 个，`outputs/throughput/rl_base/`）：done 5.31、sub 8.13 个/秒/卡；估计 test_unseen 3,107 秒，val + test_seen 5,089 秒，合计超过 2 小时，**f = 1/2**（3,107 + 2,545 ≤ 7,200），`outputs/plans/rl_base.json` 03:05:47 写出，早于它的任何测试。val 和 test_seen 都按 `vc.queries.subset` 取一半回合（每个任务里按 id 的 sha256 排序取前一半），test_unseen 不缩。
- `rl_base` val（03:06–03:26，f = 1/2）：`demo_gx` AUC_end 0.828、AUC_first 0.643、F1@10 0.392（θ_sub 选到 0.99999999993）、ρ 0.798；`rollout` AUC_end 0.867、AUC_first 0.442、F1@10 0.394、ρ 0.820；`branch` AUC_end 0.588、分叉排序 0.609。推理模式下 `<answer>` 后的 yes 概率几乎都是 0 或 1，sub 分数的阈值只能选在接近 1 的地方，边界 F1 低。
- `rl_sft` = checkpoint-100 合并进 `models/sft_s`（`models/rl_sft`）。吞吐 done 7.69、sub 13.42 个/秒/卡；估计 test_unseen 2,119 秒，val + test_seen 3,279 秒，**f = 1**（`outputs/plans/rl_sft.json` 03:28:34 写出，早于它的任何测试）。
- `rl_sft` val（03:29–03:47，f = 1）：`demo_gx` AUC_end 0.997、AUC_first 0.462、F1@10 0.803、ρ 0.948；`rollout` AUC_end 0.984、AUC_first 0.511、F1@10 0.787、ρ 0.951；`branch` AUC_end 0.978、分叉排序 0.936。

**M3 验收**：`rl_base`（第 350 步）、`rl_sft`（第 100 步）训完，按 `rollout` val 的 AUC_end 选好检查点，训练曲线（奖励、准确率、回答长度、KL、奖励全相同的组）和每个检查点的 val 都记在上面，图在 `outputs/report/figures/curves_rl_*.png`。两个模型都不加到 800 步（选中的都不是第 400 步）。没有第 9 节的情况（loss 没有 NaN；KL 有尖峰但训练没有发散）。

## M4 评测（2026-12-08 03:50 – 07:27）

5 个模型都定下来了（03:47）。每个模型在 A 的全部 10 个测试查询文件（`demo_gx`、`rollout` 的 test_seen/test_unseen 的 done 和 sub，`branch` 的 test_seen/test_unseen 的 done）上跑一次（`scripts/run_tests.sh`），f 用上面定好的（SFT 3 个和 rl_sft 是 1，rl_base 是 1/2），然后用 `vc.score`（vc_a_m2）算全部角色的指标。顺序：sft_demo、sft_x、sft_s（只答模式），rl_base、rl_sft（推理模式）。
- 只答模式的 3 个模型（`logs/m4/tests_<模型>.log`，每个 10 个测试文件共 288,785 个查询，f = 1，worker 退出码都是 0，没有漏掉的查询，读出状态全是 ok）：sft_demo 03:54–04:29（2,103 秒），sft_x 04:30–05:07（2,222 秒），sft_s 05:08–05:46（2,263 秒）。
- 05:11 看到 `$VA/DONE_A.json` 已经写出；按规则 M4 做完（5 个模型都测完、`REPORT_B.md` 写好）以前不打开它。
- 推理模式的 2 个模型：rl_base 05:47–06:44（3,420 秒，f = 1/2，225,115 个查询；读不出 22 个，全是截断，每个文件 ≤ 0.03%），rl_sft 06:44–07:22（2,265 秒，f = 1，288,785 个查询，全部读出）。worker 退出码都是 0，没有漏掉的查询。
- 打分：每个模型测完以后 `scripts/score.py --test`（vc_a_m2，bootstrap 1000 次），`outputs/metrics/<模型>.json`。
- `REPORT_B.md`（07:27，`scripts/make_report_b.py`，`outputs/report/REPORT_B.md`，图在 `outputs/report/figures/`）：环境和版本、6 次训练的表（含只用于 LoRA/全量决定的 sft_demo_full）、SFT loss 曲线、两个 RL 模型的奖励/长度/KL/全相同组/loss 曲线和每个检查点的 val AUC_end、全部集合 × 角色的指标表（带区间）、每个留出任务的表、每个文件的读出状态。

**M4 小结**（`rollout` test_unseen，主指标；`outputs/metrics/<模型>.json`）：AUC_end sft_demo 0.426 [0.404, 0.446]，sft_x 0.810 [0.791, 0.827]，sft_s 0.933 [0.921, 0.942]，rl_base 0.700 [0.677, 0.723]，rl_sft 0.955 [0.946, 0.962]。和 A 的方法比的结论在 M5 的合并报告里。

**M4 验收**：5 个模型都在 A 的全部测试查询上跑了一次（f 在测试之前定好），用 vc 打了分，`REPORT_B.md` 写好。

## M5 合并报告（2026-12-08 07:26 – 09:21）

**vc 版本**（07:26）：M4 做完（07:26 `REPORT_B.md` 写好、提交 4a67f2b）以后才打开 `$VA/DONE_A.json`（12-07 21:43:54 在 p5wsv 写）。它写的版本是 `vc_a_m4`（4b8475d）。`git -C $VB/vc_code fetch --tags`，07:26:59 `checkout --detach vc_a_m4`（`vc_code` 的 reflog）；fetch 前后 `$VA/code/.git` 顶层的 mtime 不变（`logs/m0/va_git_{before,after}_fetch3.txt`）。`git diff vc_a_m2 vc_a_m4 -- vc/` 是空的，和 `DONE_A.json` 的 `vc_package_identical_to_vc_a_m2: true` 一致。

**重算 B 的指标**（07:28–07:30，`logs/m5/rescore.log`）：用 vc_a_m4 的 `vc.score`（bootstrap 1000 次）把 5 个模型的全部预测重新打分，写到 `outputs/metrics_final/`，只重算分数，不重跑推理。和 M4 用 vc_a_m2 算的 `outputs/metrics/` 比，5 个文件除 `vc_version` 以外逐项相同（`make_report.py` 的输入检查，`$VC/report/numbers.json` 的 `checks/inputs.b_rescore`）。

**第 5.3 节的测试**（08:53，vc_a_m4，`logs/m5/pytest_vc_a_m4.log`）：17 项全部通过。

**合并报告**（`code/scripts/make_report.py`，提交 e71cf61、1537960；最后一次运行 09:18–09:20，`logs/m5/make_report.log`）
- 07:33 的第一版报告缺了几样东西，这次补上：总表里 FPR_wrong 的区间；`numbers.json` 只存了点估计（区间、选方法用的 val 数、θ_done、计数都没存）；图里 20 个方法只用 10 种颜色，示例曲线把 SOLE-R1（0–100）、RoboReward（1–5）的分数画出了坐标轴；问题 2–6 的回答只是复述表格；critic 的分叉排序（动作块）和 VLM 的 `success_any` 版本 branch AUC 没有列出来（第 3.3、3.6 节要求和 critic 对照时写明）。
- 输出：`$VC/report/REPORT.md`、`REPORT_inline.md`（3 张图内嵌成 base64，其余和 `REPORT.md` 逐字相同）、`numbers.json`（839 项，每项有值、区间和来源）、`figures/`（`roc_rollout_unseen.png`、`example_curves.png`、`rl_curves.png`；`REPORT.md` 用相对路径引用）。sha256：`REPORT.md` 6a5be83d…，`REPORT_inline.md` 03c82dad…，`numbers.json` a88cc2be…。
- 写报告以前先检查输入，任何一项不过就停：`vc_code` 在 `DONE_A.json` 写的提交上（4b8475d）、没有本地改动；A 的 16 个指标文件的 sha256 和 `DONE_A.json` 记的一致；B 的 5 个重算文件的 `vc_version` 是 vc_a_m4，且和 M4 的逐项相同。三项都通过。
- 写完以后检查可追溯：`REPORT.md` 里的 3 位小数（2,303 个，783 个不同的值）都能在 `numbers.json` 里找到对应的值或区间端点，找不到的 0 个。1–2 位小数只有第 6 节的判定常数（0.05、0.02、0.1、0.7、0.8、0.5）。`numbers.json` 里每一项的来源是 `$VA/outputs/`、`$VB/outputs/` 下的文件，`$CR/outputs/eval/metrics.json`（第 1 节），或者写明由哪几项 `numbers.json` 算出来（选方法、计数、结论）。
- 第 6 节以外加了 3 个补充比较，表里和回答里都标了“补充”，不进结论：不含 LIBERO 的零样本方法里最好的（`zs_qwen35_9b`）对 critic（A 的报告也这样做）；`sft_s` 对 `sft_x`（问题 3 问“和加入 gxllll 失败比呢”）；`rl_sft` 对 `rl_base`（问题 4 问“哪个好”）。
- 示例曲线的回合按固定规则取（sub 子集里 O1 按回合编号的第一条成功、普通失败、抓错物体），不是挑出来的。
- 看到测试结果以后（第一次跑测试是 12-08 03:53:59），`$VB/code` 只改了 `scripts/make_report.py` 和 `scripts/make_report_b.py`（4a67f2b、e71cf61、1537960），推理、读出、打分和训练的代码没有改过；每个模型的 10 个测试查询文件都只跑了一次（`outputs/predictions/<模型>/run_*.meta.json`）。这些也由脚本写进报告。

**结论**（第 6 节事先定好的规则，数字来自 `numbers.json`）
- 总结论：最好的 VLM 按 rollout val AUC_end 是 `rl_sft`（0.984）。它对 critic（`critic@head`，rollout val 0.799 高于最终进度读出的 0.490）在 rollout unseen 上“高于”，差 0.399 [0.377, 0.422]；它自己的 rollout unseen AUC_end 0.955 ≥ 0.8；demo_gx unseen 上没有来源线索（AUC_first 0.470 [0.413, 0.527]）。按表取第一条：**VLM 当 critic 在没见过的任务上明显好于 critic，值得接进 A、B。**
- 问题 1：最好的零样本方法 `zs_robometer`（训练数据含 LIBERO，标“可能见过”）对 critic 在 rollout unseen 上“高于”（0.327 [0.298, 0.354]），demo_gx unseen 上“低于”（−0.213 [−0.258, −0.168]）；F1@10：`zs_qwen3vl8b` 在 demo_gx unseen 上“低于”（−0.166），rollout unseen 上“高于”（0.050，刚到门槛）。
- 问题 2：20 个方法里 10 个在 demo_gx unseen 上有来源线索；rollout unseen 的 AUC_first 在 0.384–0.571 之间，都低于初始状态先验的 0.607。
- 问题 3：`sft_s` 对 `sft_demo` “高于”（0.507），对 `zs_qwen3vl8b` “高于”（0.231）；`sft_x` 对 `sft_demo` “高于”（0.384）；补充 `sft_s` 对 `sft_x` “高于”（0.122）。
- 问题 4：`rl_base` 对 `sft_s` “低于”（−0.232）；`rl_sft` 对 `sft_s` “不确定”（0.022 [0.019, 0.025]）；`rl_base` 对 `zs_qwen3vl8b_cot` “不确定”（0.036）；补充 `rl_sft` 对 `rl_base` “高于”（0.254）。差距 `sft_s` 0.053、`rl_sft` 0.035、`rl_base` 0.155；“RL 泛化更好”不成立。
- 问题 5：20 个方法里 15 个“会被抓错物体骗”，包括 B 的 5 个模型；`rl_sft` 的 FPR_wrong 0.275、其余失败 0.080。
- 问题 6：达到 E1.3 的是 `sft_x`、`sft_s`、`rl_sft`（其中 `sft_x` 有来源线索）；critic 0.412 / 0.536 没有达到。

**其他**
- `$VC` 总量 423 GB（A 244 GB、B 179 GB、report 1 GB，08:12–08:15，`logs/m5/du_vc.log`），低于 1.5 TB。
- M5 没用 GPU（09:21 `nvidia-smi`：8 张卡都是 3 MiB、0%）。
- M0 一节写“完整 pip freeze 见本文末尾附录”，但附录当时没写进来，包数也写成了 210；09:21 补上附录，按 `logs/m0/pip_freeze_train.txt` 是 209 个包。M5 时的环境和这个文件逐行相同（`uv pip freeze` 对 `envs/train` 的输出和文件 diff 为空）。
- 试跑报告的输出放在 `.cache/tmp/report_try/`（`VC_REPORT_DIR` 覆盖），不是正式结果。

**M5 验收**：`DONE_A.json` 出来以后用它写的 vc 版本重算了 B 的全部指标（和 A 同一个版本）；`$VC/report/REPORT.md` 和 `REPORT_inline.md` 由 `code/scripts/make_report.py` 生成，按第 6 节逐条回答了第 0 节的 6 个问题；报告里的每个数都能在 `numbers.json` 里找到来源（检查 0 个查不到）。只写了 `$VB` 和 `$VC/report/`。没有第 9 节的情况。

## 附录：训练环境的 pip freeze

`$VB/envs/train`，209 个包（`logs/m0/pip_freeze_train.txt`，M0 12:45 存；M5 09:21 核对没有变化）。

```
absl-py==2.5.1
accelerate==1.16.0
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anthropic==2.17.0
anyio==4.16.0
apache-tvm-ffi==0.1.16
astor==0.8.1
attrs==26.1.0
av==18.1.1
blake3==1.0.12
cachetools==8.0.5
cbor2==6.3.0
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
compressed-tensors==0.15.0.1
contourpy==1.3.3
cryptography==51.0.1
cuda-bindings==12.9.4
cuda-pathfinder==1.9.1
cycler==0.12.1
datasets==5.2.0
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
diskcache==5.6.3
dnspython==2.9.2
docstring-parser==0.18.0
einops==0.8.2
email-validator==2.4.0
fastapi==0.165.2
fastapi-cli==0.0.34
fastapi-cloud-cli==0.29.0
fastar==0.12.0
filelock==4.3.3
flashinfer-cubin==0.6.6
flashinfer-python==0.6.6
fonttools==4.69.1
frozenlist==1.8.0
fsspec==2026.9.0
gguf==0.19.0
googleapis-common-protos==1.76.0
grpcio==1.86.0
h11==0.16.0
h5py==3.16.0
hf-xet==1.8.0
httpcore==1.0.9
httpcore2==2.18.0
httptools==0.9.0
httpx==0.29.0
httpx2==2.18.0
huggingface-hub==1.33.0
idna==3.21
ijson==3.6.0
iniconfig==2.3.1
interegular==0.3.3
jinja2==3.1.6
jiter==0.19.0
jmespath==1.1.0
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.1
lark==1.2.2
llguidance==1.3.0
llvmlite==0.44.0
lm-format-enforcer==0.11.3
loguru==0.8.0
markdown==3.11.4
markdown-it-py==4.3.0
markupsafe==3.0.4
matplotlib==3.11.2
mcp==2.3.0
mcp-types==2.3.0
mdurl==0.1.2
mistral-common==1.13.1
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.23.0
multidict==7.2.1
multiprocess==0.70.19
narwhals==2.30.0
networkx==3.6.1
ninja==1.13.2
numba==0.61.2
numpy==2.2.6
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cudnn-frontend==1.18.0
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-cutlass-dsl==4.9.0
nvidia-cutlass-dsl-libs-base==4.9.0
nvidia-cutlass-dsl-libs-core==4.9.0
nvidia-cutlass-dsl-libs-cu12==4.9.0
nvidia-ml-py==13.615.71
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
openai==3.65.0
openai-harmony==0.0.8
opencv-python-headless==5.1.0.95
opentelemetry-api==1.46.1
opentelemetry-exporter-http-transport==0.67b1
opentelemetry-exporter-otlp==1.46.1
opentelemetry-exporter-otlp-common==0.67b1
opentelemetry-exporter-otlp-proto-common==1.46.1
opentelemetry-exporter-otlp-proto-grpc==1.46.1
opentelemetry-exporter-otlp-proto-http==1.46.1
opentelemetry-proto==1.46.1
opentelemetry-sdk==1.46.1
opentelemetry-semantic-conventions==0.67b1
opentelemetry-semantic-conventions-ai==0.5.1
outlines-core==0.2.11
packaging==26.4
pandas==3.1.2
partial-json-parser==0.2.1.1.post7
peft==0.22.0
pillow==13.0.0
pluggy==1.7.0
prometheus-client==0.26.0
prometheus-fastapi-instrumentator==8.1.0
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
py-cpuinfo==9.0.0
pyarrow==26.0.1
pybase64==1.5.2
pycountry==26.2.16
pycparser==3.12
pydantic==2.14.4
pydantic-core==2.50.5
pydantic-extra-types==2.11.1
pydantic-settings==2.16.4
pygments==2.21.0
pyjwt==2.15.1
pyparsing==3.3.3
pytest==9.2.0
python-dateutil==4.0.0
python-dotenv==1.2.4
python-json-logger==4.2.0
python-multipart==0.0.34
pyyaml==6.0.4
pyzmq==27.3.0
quack-kernels==0.6.5
qwen-vl-utils==0.0.14
referencing==0.37.0
regex==2026.12.6
requests==2.34.2
rich==15.0.0
rich-toolkit==0.20.6
rignore==0.8.1
rpds-py==2026.9.1
safetensors==0.8.0
scipy==1.17.1
sentencepiece==0.2.3
sentry-sdk==3.0.2
setproctitle==1.3.8
setuptools==84.2.1
shellingham==1.5.4
sniffio==1.3.1
sse-starlette==3.7.1
starlette==1.10.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
tensorboard==2.22.0
tensorboard-data-server==0.7.2
threadpoolctl==3.8.0
tiktoken==0.14.0
tokenizers==0.22.2
torch==2.10.0
torch-c-dlpack-ext==0.1.5
torchaudio==2.10.0
torchvision==0.25.0
tqdm==4.70.1
transformers==5.5.4
triton==3.6.0
trl==1.13.0
truststore==0.10.5
typer==0.29.3
typing-extensions==4.16.0
typing-inspection==0.4.5
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.55.0
uvloop==0.23.0
vllm==0.19.1
watchfiles==1.3.0
websockets==17.4
werkzeug==3.1.9
xgrammar==0.2.9
xxhash==4.1.0
yarl==1.25.1
```
