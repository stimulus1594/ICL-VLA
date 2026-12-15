# CapPro 在 LIBERO-Ego 上的复现：执行记录

任务书：`cappro/GOAL.md`（不执行 `GOAL_robotwin.md`）。时间都是 UTC。主机 `t-20261202200040-r5hcz-worker-0`（下称 r5hcz），8×H20。
代码：`cappro/code`，分支 `cappro`（从 `contextflow_pi05/code` 的 tag `video_icl_m2` = 05f398a 开出），按里程碑打 tag `cappro_m<N>`。

## M0 环境（2026-12-02 17:17–17:40，r5hcz）

**机器**
- `hostname` = `t-20261202200040-r5hcz-worker-0`。
- 17:17 `nvidia-smi`：8 张 H20，每张显存占用 3 MiB / 97871 MiB，GPU-Util 0%，`--query-compute-apps` 为空（没有计算进程）。满足"每张低于 4 GB、没有别的计算进程"。

**代码**
- `git clone $CF/code $CP/code`；`git checkout -b cappro video_icl_m2`，HEAD 05f398a。
- M0 提交 078bddf（tag `cappro_m0`）。clone 的 origin 指向 `$CF/code`，从不 push。

**openpi 合并树** `$CP/code/third_party/openpi/src/openpi`
- 做法照 GOAL.md 3.2：`rsync` 复制 `$ZW/icl/openpi/src/openpi`（上游 215abfb，工作区干净，排除 `__pycache__`），再用 `$CP/code_official/cappro/src/openpi/` 下的全部 22 个文件覆盖（`cp -p`，包括新增的 `policies/support_video.py`）。
- CapPro 的 `tokenizer.py` 从 `Path(__file__).resolve().parents[3]/assets/paligemma_tokenizer.model` 读 tokenizer，所以把发布的 `assets/paligemma_tokenizer.model` 复制到 `third_party/openpi/assets/`。它和上游用的 `icl/.cache/openpi/big_vision/paligemma_tokenizer.model` sha256 相同（8986bb4f…）。
- openpi-client 仍用上游的 `$ZW/icl/openpi/packages/openpi-client/src`（和 video_icl 相同）。CapPro 发布的 openpi_client 只有 3 个文件：`image_tools.py` 和上游逐字节相同，`base_policy.py` 只多一个空行。
- 清单（`python -m contextflow.cappro_tree manifest`，结果 `outputs/report/merged_tree_manifest.json`）：57 个文件，35 个来自上游，21 个被 CapPro 覆盖，1 个是 CapPro 新增；每个文件都和它的来源逐字节相同，0 个问题。
  - 被覆盖的 21 个里，9 个和上游逐字节相同：`__init__.py`、`py.typed`、`models/__init__.py`、`policies/policy.py`、`shared/{__init__,array_typing,image_tools,nnx_utils,normalize}.py`。
  - 内容不同的 12 个：`models/pi0.py`、`models/pi0_config.py`、`models/model.py`、`models/tokenizer.py`、`models/gemma.py`（多了 `decode`）、`models/siglip.py` 和 `models/lora.py`（只改注释）、`transforms.py`、`policies/aloha_policy.py`、`policies/policy_config.py`、`training/config.py`（换成 RoboTwin 推理配置，没有 `TrainConfig`）、`training/sharding.py`（只改 docstring 一个字）。
  - 来自上游、没被覆盖的 35 个：`conftest.py`、`transforms_test.py`、`models/{gemma_fast,lora_test,model_test,pi0_fast,pi0_test,tokenizer_test,vit}.py`、`models/utils/fsq_tokenizer.py`、`models_pytorch/` 下 8 个、`policies/{droid_policy,libero_policy,policy_test}.py`、`serving/websocket_policy_server.py`、`shared/{download,download_test,image_tools_test,normalize_test}.py`、`training/{checkpoints,data_loader,data_loader_test,droid_rlds_dataset,optimizer,utils,weight_loaders}.py`、`training/misc/{polaris_config,roboarena_config}.py`。
  - 合并树里的 CapPro 文件一个字节都没改。

| 合并树文件 | 来源 |
| --- | --- |
| `__init__.py`、`py.typed` | CapPro（覆盖上游，内容相同） |
| `models/__init__.py`、`models/gemma.py`、`models/lora.py`、`models/model.py`、`models/pi0.py`、`models/pi0_config.py`、`models/siglip.py`、`models/tokenizer.py` | CapPro（覆盖上游） |
| `policies/aloha_policy.py`、`policies/policy.py`、`policies/policy_config.py` | CapPro（覆盖上游） |
| `policies/support_video.py` | CapPro（新增） |
| `shared/__init__.py`、`shared/array_typing.py`、`shared/image_tools.py`、`shared/nnx_utils.py`、`shared/normalize.py` | CapPro（覆盖上游，内容相同） |
| `training/config.py`、`training/sharding.py`、`transforms.py` | CapPro（覆盖上游） |
| 其余 35 个（见上） | 上游 215abfb |
| `third_party/openpi/assets/paligemma_tokenizer.model` | CapPro 发布的 `assets/` |

**合并树带来的接口不兼容，以及在 contextflow 代码里的适配**（合并树一个文件都没改）
- 上游 `training/data_loader.py` 在函数注解里写了 `_config.TrainConfig`，导入时就会求值。合并树里的 `training/config.py` 是 CapPro 的推理配置，没有这个类，所以 `import openpi.training.data_loader`（以及导入它的 `checkpoints.py`）报 `AttributeError`。
  - 适配：新文件 `contextflow/cappro_compat.py`，导入后给已加载的 `openpi.training.config` 模块对象加一个占位类 `TrainConfig`（只用于注解，从不实例化）；`contextflow/train.py` 在导入 `openpi.training.checkpoints` 之前导入它。上游 openpi 有这个类时它什么都不做。
- `contextflow/train.py` 的 JAX 编译缓存原来固定在 `~/.cache/jax`，改成优先用 `JAX_COMPILATION_CACHE_DIR`（env.sh 指到 `$CP/.cache/jax`）。

**`$CP/env.sh`**：照 `$VID/env.sh` 抄，改了要求的三处：
1. PYTHONPATH 第一项是 `$CP/code`；
2. openpi 源码换成合并树 `$CP/code/third_party/openpi/src`（`ICL_CODE=$CP/code/third_party/openpi`）；
3. 末尾保留 `$ZW/embodied_icl`。

另外按第 2 节的规则加了：
- `PYTHONDONTWRITEBYTECODE=1`；
- `XDG_CACHE_HOME=$CP/.cache`、`TMPDIR=$CP/.cache/tmp`、`JAX_COMPILATION_CACHE_DIR`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、`OPENPI_DATA_HOME`、`HF_HOME` 都指到 `$CP/.cache/` 下；
- `ICL_ROOT=$CP`（video_icl 是 `$CF`），让默认输出目录不落在只读目录。`OPENPI_DATA_HOME` 下放了一份上游 tokenizer，只给 M1 里跑上游 openpi 的进程用；
- PYTHONPATH 第二项 `$CP/code/cappro_site`，里面的 `sitecustomize.py` 阻止 numpydantic 在 import 时改写 conda env 里的 `numpydantic/ndarray.pyi`。
  - 这个改写是 numpydantic 1.8.1 的 `__init__.py` 在每次 import 时做的（`openpi.shared.normalize` 会 import 它），B0、video_icl 等项目每次运行也都会改写它。
  - 本任务在加这个保护之前，17:29:58 的一次导入测试改写过一次。内容是库按已安装的包重新生成的同一段类型存根（612 字节），没有装包、也没改别的文件。
  - 加保护以后再导入，这个文件的 mtime 不再变化。

**检查**
- `JAX_PLATFORMS=cpu python -m contextflow.cappro_envcheck`：30 个模块全部能导入，openpi 来自合并树（`outputs/report/m0_envcheck.json`，日志 `logs/m0_envcheck.log`）。
  - 版本：jax 0.5.3、flax 0.10.2、orbax 0.11.13、optax 0.2.8、torch 2.7.1+cu126、av 17.0.1、h5py 3.16.0、robosuite 1.4.1、mujoco 3.8.1。
  - 没有缺包，不需要 overlay venv。
- `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7`（`outputs/report/render_check.json`）：8 张卡全部 `top_sum` 17989059、`wrist_sum` 18617173、top_std 50.26、wrist_std 63.29，和 `$VID/outputs/report/render_check.json` 相同，`all_identical: true`。
- 只读目录核对：`find <目录> -newer $CP/env.sh` 在 `$SH/libero`、`icl`、`embodied_icl`、`contextflow_pi05`、`video_icl`、`code_official` 下都是空的。conda env 下只有上面说的 `ndarray.pyi`。

**CapPro 发布文件的 sha256**
- `python -m contextflow.cappro_tree sha` 算了 `$CP/code_official/cappro` 下全部 40 个文件（commit bcc8e62，不含 `.git`），写进 `outputs/report/cappro_release_sha256.json`。
- 合并树里的 23 份拷贝（`src/openpi` 的 22 个和 tokenizer）和发布文件逐个相同。
- M6 用 `cappro_tree verify` 再核对一次。

| 文件（相对 `code_official/cappro/`） | sha256 |
| --- | --- |
| `.gitattributes` | `1950c298123a62c7194b6c1f8a4fe2115df27e31d3b9dee6020f742787afc43b` |
| `.gitignore` | `6b282fecc052643d38478c1c52bdf2c5ecaae2310b16a0b9a836396a869ec315` |
| `LICENSE` | `43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1` |
| `README.md` | `9bd702ac12434b55d2304fbbc0680503dd66922f77274063f9baff7dcc967293` |
| `__init__.py` | `559dfd499a5fa98c7c1523e45c4d5374cab6b0a3e2010fcd38fda96d149dfaf2` |
| `assets/paligemma_tokenizer.model` | `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` |
| `deploy_policy.py` | `6b06bf3ce109b2c5fa9e6574c82e561386ab8f5f88f5a690e2eae7caa81554e9` |
| `deploy_policy.yml` | `ee8139731ca07bc27ee01e4a1b7004a5d428fc0d08f6b5b88527315d9e66f742` |
| `eval.sh` | `4f5652cd5cc1e8ffaef565c3dd707354e3d298b8d2b59e3f14dd317cc62b8956` |
| `packages/openpi-client/src/openpi_client/__init__.py` | `91447944015cec709e8aa7655f7e9d64e1e4508e7023a57fe3746911c0fc6fed` |
| `packages/openpi-client/src/openpi_client/base_policy.py` | `331a37b42978704915cc2bf2040931a1d123e3d4adf6c441a1348a2ba4d843ed` |
| `packages/openpi-client/src/openpi_client/image_tools.py` | `d48b4bd7f44e79fe6db8a8e07c9161144fa250be686e1245014a8b47e6171977` |
| `pi_model.py` | `f8f83808fea82e6d551641e2037a73e33bd54f1c4a4ff539f535f69900da7438` |
| `requirements.txt` | `4c45ed8b944dff26ec9ff206a4d755fb57cc2579bf76210df46f013b6c6feac1` |
| `scripts/check_eval_setup.py` | `95e05ee995bca050c6620819516a28ae4740ea2fa8426e152659b1650de05ce3` |
| `smoke_infer.py` | `268603416ef2a42205ae4474f5c6c58f127b5606809d8c7156e2de3eb37719ba` |
| `src/openpi/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/openpi/models/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/openpi/models/gemma.py` | `15c94132ab86eeb124b22b8ef1196f80ceb2fb8e6b38bf3082dee446d6ccffdb` |
| `src/openpi/models/lora.py` | `7d4aa04ecaea09c1b7d3ad5ad47af9edb2913a312ffdc74f67c640e3763330c4` |
| `src/openpi/models/model.py` | `4a416cec5b29b1d50b06cacb51cc20d731e330a49776b81a9c113f2977f4b14d` |
| `src/openpi/models/pi0.py` | `8bf3623782e215e9a9d5caee4db3f154c8e39b1510437cb7d6f0727b6cfb2bbc` |
| `src/openpi/models/pi0_config.py` | `78f5fca030af2f47a046f676a6f96d2e06d1cf1d3e17153f961ff38396163f4d` |
| `src/openpi/models/siglip.py` | `c07ef3a28e7f4e37a38ea9bd581d9197cf6768f1cced009f9d0cba2e51af3faf` |
| `src/openpi/models/tokenizer.py` | `3a0f190fe1c7cd8512c203d58768f69ecede5cabc3e9b65d32036072b94f8a6a` |
| `src/openpi/policies/aloha_policy.py` | `8e93a37fac385285b8a4c595dbebaca017304ca059d3b03574567fdab23522d6` |
| `src/openpi/policies/policy.py` | `a2ac5236e23b11d0f5a840d4a8fef148d89dba921d5452ec5dfcd5a6ffa46f20` |
| `src/openpi/policies/policy_config.py` | `bf0db6209c9ad82e28d6af55391b68f2514f3f1fb32c65455f01bee5e72d67d0` |
| `src/openpi/policies/support_video.py` | `e3fbaefb3e43e9cba9cc17c818b4184d19f40bbd9bd3c9c9f6cf6bae61409d79` |
| `src/openpi/py.typed` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/openpi/shared/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/openpi/shared/array_typing.py` | `6524945566eab3eb97b75a6280ba4724617b4d028c55f05172b283c3de68a026` |
| `src/openpi/shared/image_tools.py` | `0f8fcb355288119e56acb56d550c1cc1f3a9edddceb0dc5b319f955943ef7767` |
| `src/openpi/shared/nnx_utils.py` | `4da7111ba3011c4d1c381c9ed17257771df6a50ed89182647c3fb6f79208005e` |
| `src/openpi/shared/normalize.py` | `6c2cea4946fb07e51801530400d2b2fd94730e195cd290d6b6960114eca9739d` |
| `src/openpi/training/config.py` | `3896f8e8c6c32200e5af34ee80e19800ea1eb480fcf7eea357098a97e24ca36f` |
| `src/openpi/training/sharding.py` | `2384acbb4c33b1796294efdb088c6cd1a1f6100f505e636434e3c0c894f7def6` |
| `src/openpi/transforms.py` | `0ee726964bcb9ce56e7ee151d0a5fe205bc4d681cf04306870ae8e16e463c940` |
| `support_bank/human/click_alarmclock/demo_clean/human_demo_000/ego/frames.npy` | `b42eba8bec54802e3fa723908d14d71b801ac1d53bea2f9ae927599645cfa9c6` |
| `support_bank/human/click_alarmclock/demo_clean/human_demo_000/ego/meta.json` | `66ad3c696a32537f6af6985fb25dca030c36b9f440059637649cdd2e30e6d2e2` |

**M0 验收**：8 卡空闲；代码已克隆、合并树建好、sha256 已记录；env.sh 能导入需要的模块；render_check 8 卡通过，像素和与 video_icl 相同。M0 通过。

## M1 代码通路（2026-12-02 17:44–18:31，r5hcz）

代码：`contextflow/cappro_m1.py`（提交 35a6b57）。批次 `outputs/m1/batch.npz` 是 4 帧真实训练数据：每个套件取第一个训练任务的 ep_00 第 length//3 帧，即任务 130、120、110、100。格式见下面 M3 的数据说明，每帧带本任务 LIBERO-Ego demo_00 和对应阶段的 caption。

**合并树一致性**（`python -m contextflow.cappro_m1 consistency`，`outputs/m1/consistency.json`，日志 `logs/m1/`）
- 设置：8 个进程各占一张卡。上游进程的 PYTHONPATH 用 `$ZW/icl/openpi/src` 替换合并树，其余相同。
  - 两边各自用自己的 tokenizer 重新编码 prompt，都和存下的 token 相同。
  - 模型都是 `Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=128)`。合并树这边 CapPro 字段取默认值，即 `use_support_context=False`、`use_caption_supervision=False`。
  - 参数：`create(key 0)` 以后用 pi05_base 覆盖所有同名同形状的张量；`compute_loss(key(rng), batch, train=False)`。
  - 两边全部参数的 sha256 指纹相同。
- 结果：

| 比较 | 合并树 | 上游 | 相对差 | 逐元素最大差 |
| --- | --- | --- | --- | --- |
| float32（`JAX_DEFAULT_MATMUL_PRECISION=highest`），gemma_2b / gemma_300m | 0.07989714 | 0.07989714 | 0（逐位相同） | 0 |
| bfloat16，同上 | 0.07990652 | 0.07990652 | 0（逐位相同） | 0 |
| float32，LoRA 变体（20 个 LoRA 张量随机初始化，两边相同） | 0.08012891 | 0.08012891 | 0（逐位相同） | 0 |
| 对照：合并树 float32，rng 0 对 rng 1 | 0.07989714 | 0.10430084 | 30.5% | 0.223 |
| 对照：合并树 bfloat16，rng 0 对 rng 1 | 0.07990652 | 0.10388753 | 30.0% | 0.219 |
| 参考：合并树 bfloat16 对 float32 | 0.07990652 | 0.07989714 | 1.17e-4 | 6.6e-3 |

- 结论：float32 相对差 0 < 1e-5，通过。bf16 的实际相对差也是 0：关掉视频和 caption 后，CapPro 的 `_compute_action_loss` 和上游 `compute_loss` 是同一个计算图，所以不像 necessity 比较不同结构时那样有 0.13%–1.13% 的差。换 rng 的差是 30%，远大于两者。
- B0 的评测策略（`contextflow.policy`，b0/run/29999）在合并树和上游下对这 4 帧给出逐位相同的动作（`outputs/m1/b0_merged_vs_upstream.json`）。所以 B0 可以用本任务的环境重测。

**未训练的 CapPro**（`python -m contextflow.cappro_m1 untrained`，`outputs/m1/untrained.json`）
- 做法：`cappro_l36` 的模型配置，`create(key 42)`，再合并 pi05_base；冻结的参数转 bf16，可训练的转 float32，和训练时相同。
- 参数清单：51 个张量从 pi05_base 加载，没有形状不匹配，checkpoint 里也没有用不上的张量。33 个是新建的，随机初始化：
  - VLM 的 LoRA 10 个、动作专家的 LoRA 10 个；
  - `caption_action_gate`、`caption_query_tokens`、`support_role_embeddings`；
  - `support_grid_coord_proj`、`support_grid_mlp_in`、`support_grid_mlp_out`、`support_progress_mlp_in`、`support_progress_mlp_out` 的 kernel 和 bias。
  - 可训练 472.2M。
- `compute_loss_with_metrics(train=True)`：总 loss 1.1077；action_loss 0.3985；caption_loss 7.092，caption token 准确率 0.170（47 个 token）；tanh(γ) = 0.09976。
- `sample_actions`：输出 (4, 50, 32)，全部有限，batch 4 每次 0.84 s。
- 基线 `pi05lora_l36`：loss 0.0739，有 20 个新张量（只有 LoRA），采样正常。

**按 h1 在 S1 上跑通一次评测**
- 命令：`vid_eval run --policy cappro --config cappro_l36 --checkpoint checkpoints/cappro_l36_untrained/run/0 --conds h1 --tasks S1`。协议和 video_icl 相同：颜色修正、50 次、初始状态 0–49、seed 7、每 5 步重规划。
- 结果 `outputs/eval/cappro_l36_untrained/0/held/h1/libero_spatial/task_03.json`：0/50，和预期一样，pi05_base 没在 LIBERO 上训过。
  - 共 2,200 次推理，用时 1,219 s，约 21–26 s 一次试验。
  - `vid_eval check` 0 个问题（`outputs/report/check_m1_untrained_h1_S1.json`）。
  - 结果 json 里记下了视频 `libero_spatial/task03/demo_00`、bank 里的文件路径和 8 个进度值。
- **每次推理的耗时**：H20，batch 1，10 步 flow 采样，每次调用都完整跑 `sample_actions`：
  - 8 帧视频的 SigLIP、caption 分支和动作前缀每次都重算；
  - 第一次 10.96 s（含编译），之后中位数 0.275 s，均值 0.276 s，p95 0.279 s。

**M1 验收**：合并树一致性通过（float32 和 bf16 都逐位相同，换 rng 差 30%）；未训练的 CapPro 能算 loss、能采样；h1/S1 跑通，测了推理耗时。M1 通过。

## M2 数据（2026-12-02 17:39–18:25，r5hcz）

**支持视频库**（`contextflow/cappro_bank.py`）
- `extract --workers 64`：2,000 条，14 s，0 个帧数不一致。
- `check`：0 个问题（`outputs/report/support_bank_summary.json`，日志 `logs/m2_bank_check.log`）。
  - 2,000 条都能用公开的 `SupportVideoBank.load` 读出，(8, 224, 224, 3) uint8，进度在 [0, 1] 内。
  - 解码帧数 = 视频流帧数 = manifest 的 `n_frames`，2,000/2,000。帧下标是 round(linspace(0, n−1, 8))，进度是 j/(n−1)，首帧 0、末帧 1。
  - 没有黑屏帧：画面区域（第 28–195 行）每帧均值最小 63.3，标准差最小 31.4，判断标准是均值 ≥ 10 且标准差 ≥ 5。上下 28 行黑边的最大像素值是 0。
  - 首帧和末帧和 video_icl 的 16 帧抽取（同一解码器、同一缩放）逐字节相同，2,000/2,000。
  - 每个任务 50 条，40 个任务。每个任务的 50 条视频用的是同一只手。用左手的只有 libero_goal 的 task00 和 task09，和 GOAL.md 一致。
  - 占用 2.41 GB，路径 `data/support_bank/human/<suite>_task<NN>/libero/demo_<KK>/ego/{frames.npy, meta.json}`。meta 里记了 progress、frame_indices、n_frames 和 acting_hand。
- 缩略图：每个套件 2 条视频，各拼成 8 帧的长条，`outputs/report/support_bank_check_<suite>.png`。
  - 我逐张看过：8 帧覆盖视频从头到尾，能看到人手伸向、拿起、放下物体。goal 的两条是左手。画面上下是黑边。

**单子任务的任务按首次接触拆成两段**（`contextflow/cappro_contact.py`，`data/phases/first_contact.json`）
- 涉及 3 个任务：open the middle drawer（物体 `wooden_cabinet_1`）、push the plate（`plate_1`）、turn on the stove（`flat_stove_1`）。
- 做法照 embodied_icl 的标注器：把原始 hdf5 里记录的仿真状态逐步设进去（不重放动作），用 robosuite 的 `check_contact(gripper, 物体)` 找第一次接触。
- 规则：[0, 首次接触) 是"接近"，其余是"完成"。
- 150 条原始示范都找到了接触，位置分别在 T 的 0.39–0.70（抽屉）、0.20–0.38（推盘子）、0.43–0.60（灶台）。
- 推盘子任务的 libero4 动作里夹爪从不闭合，所以不能用"第一次闭合"做规则，三个任务统一用接触。

**阶段描述**（`contextflow/cappro_captions.py write`，`data/captions/<suite>_task<NN>.json`，36 个文件）
- 阶段是任务子任务标签里最常见的那个子任务序列。
- 句子用模板加少量单独写的句子：
  - `grasp X` → "Reach for and grasp the X with the <hand> hand"；
  - `on X Y` → "Move the X and place it on the Y"；
  - `in X Y` → "Move the X and put it in the Y"；
  - 开关、开关门和拆出的"接近/完成"单独写。
- 物体名取自任务指令；指令里没有的，取自 BDDL，例如 `moka_pot_1`/`moka_pot_2` 的初始区域名是 right/left。
- 手来自 `acting_hand`。手出现在开始接触一个新物体的那一段。
- 8 个 spatial 训练任务的描述和 GOAL.md 的例子完全相同：两个阶段都只说 "the black bowl"，不说是哪只碗。
- 全部描述用公开的 `tokenize_caption_teacher_forcing`（max_len 96）处理都没报错，最长 15 个 token。凡是提到手的描述，`caption_hand_side_mask` 都正好标出 1 个 token。

| 任务 | 视频任务名 | 手 | K_T | 子任务标签 | 阶段描述 | 最长 token |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | libero_10_task04 | right | 4 | `grasp porcelain_mug_1`, `on porcelain_mug_1 plate_1`, `grasp white_yellow_mug_1`, `on white_yellow_mug_1 plate_2` | 0. Reach for and grasp the white mug with the right hand / 1. Move the white mug and place it on the left plate / 2. Reach for and grasp the yellow and white mug with the right hand / 3. Move the yellow and white mug and place it on the right plate | 14 |
| 101 | libero_10_task06 | right | 4 | `grasp porcelain_mug_1`, `on porcelain_mug_1 plate_1`, `grasp chocolate_pudding_1`, `on chocolate_pudding_1 living_room_table_plate_right_region` | 0. Reach for and grasp the white mug with the right hand / 1. Move the white mug and place it on the plate / 2. Reach for and grasp the chocolate pudding with the right hand / 3. Move the chocolate pudding and place it to the right of the plate | 14 |
| 102 | libero_10_task09 | right | 3 | `grasp white_yellow_mug_1`, `in white_yellow_mug_1 microwave_1_heating_region`, `close microwave_1` | 0. Reach for and grasp the yellow and white mug with the right hand / 1. Move the yellow and white mug and put it in the microwave / 2. Close the microwave door with the right hand | 14 |
| 103 | libero_10_task02 | right | 3 | `turnon flat_stove_1`, `grasp moka_pot_1`, `on moka_pot_1 flat_stove_1_cook_region` | 0. Reach for the stove knob with the right hand and turn on the stove / 1. Reach for and grasp the moka pot with the right hand / 2. Move the moka pot and place it on the stove | 15 |
| 104 | libero_10_task07 | right | 4 | `grasp alphabet_soup_1`, `in alphabet_soup_1 basket_1_contain_region`, `grasp cream_cheese_1`, `in cream_cheese_1 basket_1_contain_region` | 0. Reach for and grasp the alphabet soup with the right hand / 1. Move the alphabet soup and put it in the basket / 2. Reach for and grasp the cream cheese box with the right hand / 3. Move the cream cheese box and put it in the basket | 13 |
| 105 | libero_10_task00 | right | 4 | `grasp alphabet_soup_1`, `in alphabet_soup_1 basket_1_contain_region`, `grasp tomato_sauce_1`, `in tomato_sauce_1 basket_1_contain_region` | 0. Reach for and grasp the alphabet soup with the right hand / 1. Move the alphabet soup and put it in the basket / 2. Reach for and grasp the tomato sauce with the right hand / 3. Move the tomato sauce and put it in the basket | 12 |
| 106 | libero_10_task08 | right | 4 | `grasp moka_pot_2`, `on moka_pot_2 flat_stove_1_cook_region`, `grasp moka_pot_1`, `on moka_pot_1 flat_stove_1_cook_region` | 0. Reach for and grasp the left moka pot with the right hand / 1. Move the left moka pot and place it on the stove / 2. Reach for and grasp the right moka pot with the right hand / 3. Move the right moka pot and place it on the stove | 14 |
| 107 | libero_10_task01 | right | 4 | `grasp cream_cheese_1`, `in cream_cheese_1 basket_1_contain_region`, `grasp butter_1`, `in butter_1 basket_1_contain_region` | 0. Reach for and grasp the cream cheese box with the right hand / 1. Move the cream cheese box and put it in the basket / 2. Reach for and grasp the butter with the right hand / 3. Move the butter and put it in the basket | 13 |
| 108 | libero_10_task03 | right | 3 | `grasp akita_black_bowl_1`, `in akita_black_bowl_1 white_cabinet_1_bottom_region`, `close white_cabinet_1_bottom_region` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and put it inside the bottom drawer of the cabinet / 2. Push the bottom drawer of the cabinet closed with the right hand | 15 |
| 109 | libero_10_task05 | right | 2 | `grasp black_book_1`, `in black_book_1 desk_caddy_1_back_contain_region` | 0. Reach for and grasp the book with the right hand / 1. Move the book and put it in the back compartment of the caddy | 14 |
| 110 | libero_goal_task08 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the bowl with the right hand / 1. Move the bowl and place it on the plate | 11 |
| 111 | libero_goal_task09 | left | 2 | `grasp wine_bottle_1`, `on wine_bottle_1 wine_rack_1_top_region` | 0. Reach for and grasp the wine bottle with the left hand / 1. Move the wine bottle and place it on the rack | 12 |
| 112 | libero_goal_task03 | right | 3 | `open wooden_cabinet_1_top_region`, `grasp akita_black_bowl_1`, `in akita_black_bowl_1 wooden_cabinet_1_top_region` | 0. Reach for the top drawer with the right hand and pull it open / 1. Reach for and grasp the bowl with the right hand / 2. Move the bowl and put it inside the top drawer | 14 |
| 113 | libero_goal_task06 | right | 2 | `grasp cream_cheese_1`, `on cream_cheese_1 akita_black_bowl_1` | 0. Reach for and grasp the cream cheese with the right hand / 1. Move the cream cheese and put it in the bowl | 12 |
| 114 | libero_goal_task02 | right | 2 | `grasp wine_bottle_1`, `on wine_bottle_1 wooden_cabinet_1_top_side` | 0. Reach for and grasp the wine bottle with the right hand / 1. Move the wine bottle and place it on top of the cabinet | 13 |
| 115 | libero_goal_task05 | right | 2 | `on plate_1 main_table_stove_front_region` (按首次接触拆成两段) | 0. Reach toward the plate with the right hand / 1. Push the plate to the front of the stove | 10 |
| 116 | libero_goal_task07 | right | 2 | `turnon flat_stove_1` (按首次接触拆成两段) | 0. Reach for the stove knob with the right hand / 1. Turn the knob to switch on the stove | 10 |
| 117 | libero_goal_task01 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 flat_stove_1_cook_region` | 0. Reach for and grasp the bowl with the right hand / 1. Move the bowl and place it on the stove | 11 |
| 118 | libero_goal_task04 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 wooden_cabinet_1_top_side` | 0. Reach for and grasp the bowl with the right hand / 1. Move the bowl and place it on top of the cabinet | 12 |
| 119 | libero_goal_task00 | left | 2 | `open wooden_cabinet_1_middle_region` (按首次接触拆成两段) | 0. Reach for the handle of the middle drawer with the left hand / 1. Pull the middle drawer of the cabinet open | 13 |
| 120 | libero_object_task09 | right | 2 | `grasp orange_juice_1`, `in orange_juice_1 basket_1_contain_region` | 0. Reach for and grasp the orange juice with the right hand / 1. Move the orange juice and put it in the basket | 12 |
| 121 | libero_object_task04 | right | 2 | `grasp ketchup_1`, `in ketchup_1 basket_1_contain_region` | 0. Reach for and grasp the ketchup with the right hand / 1. Move the ketchup and put it in the basket | 11 |
| 122 | libero_object_task01 | right | 2 | `grasp cream_cheese_1`, `in cream_cheese_1 basket_1_contain_region` | 0. Reach for and grasp the cream cheese with the right hand / 1. Move the cream cheese and put it in the basket | 12 |
| 123 | libero_object_task03 | right | 2 | `grasp bbq_sauce_1`, `in bbq_sauce_1 basket_1_contain_region` | 0. Reach for and grasp the bbq sauce with the right hand / 1. Move the bbq sauce and put it in the basket | 12 |
| 124 | libero_object_task00 | right | 2 | `grasp alphabet_soup_1`, `in alphabet_soup_1 basket_1_contain_region` | 0. Reach for and grasp the alphabet soup with the right hand / 1. Move the alphabet soup and put it in the basket | 12 |
| 126 | libero_object_task02 | right | 2 | `grasp salad_dressing_1`, `in salad_dressing_1 basket_1_contain_region` | 0. Reach for and grasp the salad dressing with the right hand / 1. Move the salad dressing and put it in the basket | 12 |
| 127 | libero_object_task06 | right | 2 | `grasp butter_1`, `in butter_1 basket_1_contain_region` | 0. Reach for and grasp the butter with the right hand / 1. Move the butter and put it in the basket | 11 |
| 129 | libero_object_task08 | right | 2 | `grasp chocolate_pudding_1`, `in chocolate_pudding_1 basket_1_contain_region` | 0. Reach for and grasp the chocolate pudding with the right hand / 1. Move the chocolate pudding and put it in the basket | 12 |
| 130 | libero_spatial_task06 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 131 | libero_spatial_task04 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 132 | libero_spatial_task05 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 133 | libero_spatial_task07 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 134 | libero_spatial_task00 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 137 | libero_spatial_task01 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 138 | libero_spatial_task02 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |
| 139 | libero_spatial_task09 | right | 2 | `grasp akita_black_bowl_1`, `on akita_black_bowl_1 plate_1` | 0. Reach for and grasp the black bowl with the right hand / 1. Move the black bowl and place it on the plate | 12 |

**阶段边界**（`contextflow/cappro_phases.py write`，`data/phases/phases.json`，检查 `outputs/report/phases_check.json`）
- 对应关系：libero4 `meta.json` 的 `src` → LeRobot `episode_index` → manifest 的 `hdf5_file`、`demo_key` → 子任务标签。
- 每条示范的阶段就是它自己的子任务序列，按子任务名配描述，边界 b_k = start_k / T_orig。
  - 5 条示范的子任务顺序和最常见的不同：101/0、101/21、101/32、106/24（先抓另一个物体）、112/10（少了"开抽屉"）。按名字配描述，它们拿到的是机器人当时在做的那一段的描述。
- 1,516 条训练示范全部找到标签，缺标签 0 条（0%），不需要等分。
  - 1,390 条直接用标签，126 条是单子任务的任务按首次接触拆分。
  - 阶段数：2 段 1,143 条，3 段 145 条，4 段 228 条。
  - 1,326 条的长度和原始示范相同，190 条差 1–21 帧（去掉了 no-op），都按归一化进度直接用。
- 训练时第 t 帧的进度是 t/(T−1)，它所在的阶段是满足 b_k ≤ p 的最后一个 k，最后一段包含 1。
- **一处标签修正**（13 条示范）：标注器把 "grasp X" 的结束定在放置前最后一段抓取的开始。抓着物体时手指接触信号断断续续超过 10 步，会被拆成几段，抓取结束点就跳到后面一段，最多晚了 100 步。
  - 修正规则：如果原始动作里夹爪指令从前一段的结束到这一段的开始一直是闭合的，就算同一次抓取，结束点退回前一段的开始。
  - 真正的重新抓取（中间张开过夹爪）不改。
  - 原值保存在 `label_end`/`label_start`，被修正的示范列在 `phases_check.json` 的 `corrections`。
- **和夹爪事件核对**（1,390 条有 grasp 子任务的示范；"差值"指 |grasp 结束 − 夹爪事件|，都用归一化进度）：

| 比较对象 | 中位数 | 第 95 百分位 | 差值 < 0.05 的比例 |
| --- | --- | --- | --- |
| libero4 动作第 7 维第一次闭合（整条示范） | 0.069 | 0.279 | 34.9% |
| libero4 第一次闭合，从这个 grasp 子任务开始算（主口径） | 0.064 | 0.188 | 37.1% |
| 同上，用修正前的标签 | 0.065 | 0.212 | 37.1% |
| 原始 hdf5 动作第一次闭合，从 grasp 子任务开始算 | 0.066 | 0.186 | 35.0% |
| libero4 状态里手指停止合拢的时刻（闭合指令之后，宽度每步变化 < 1 mm） | 0.006 | 0.123 | 88.9% |

- **不满足"95% 的示范差值 < 0.05"，查了原因**：
  1. 原始 hdf5 和 libero4 给出几乎相同的结果（35.0% 对 37.1%），所以不是 LeRobot 转换或对应关系的问题。
  2. 差值有符号，grasp 结束点几乎总在闭合指令之后：中位数 +0.064，第 5 百分位 +0.019，第 95 百分位 +0.188。
     - 从闭合指令到标签上的抓取，原始步数中位数是 11 步（第 5 百分位 5，第 95 百分位 34）。这是手指合拢所需的时间，原始示范每步约 0.05 s。
     - 原始示范长度的中位数是 148 步，11 步约等于 0.074 的进度。
     - 标签的抓取要求两个指垫都接触物体，或物体被抬起，所以比"发出闭合指令"晚。
  3. 改成和"手指停止合拢"的时刻比，中位数降到 0.006，88.9% < 0.05。剩下的 204 条（14.7%，按原始步数统计）：
     - 68 条（4.9%）是重新抓取：第一次没抓住，张开后再闭合；
     - 126 条（9.1%）是手指停在物体上，但标签的抓取判定（两个指垫接触或抬起）更晚；
     - 10 条手指在标签之前已经完全合拢（< 1 cm）。
- 结论和决定：标签的 grasp 结束点是"物体真的被抓住"的时刻，正好是 "Reach for and grasp" 和 "Move ... and place" 两段的语义分界。和闭合指令之间是有符号的系统性滞后，原因是手指合拢的时间和重新抓取，不是标签错位。所以照用标签（加上面 13 条的修正），在报告里列为差异。

**M2 验收**：2,000 条视频全部写出并通过检查，缩略图看过；36 个任务的描述写好、都不超过 96 个 token；阶段边界算完，缺标签 0%。夹爪核对按要求报告了中位数和第 95 百分位，未达到 95% < 0.05，原因如上：闭合指令到抓住物体约 11 步的系统性滞后，加上重新抓取。M2 完成。

## M3 训练代码和试跑（2026-12-02 18:00–19:31，r5hcz）

代码在提交 2b301a5（tag `cappro_m3`）。

**模型配置**（`contextflow/cappro_model.py`、`contextflow/cappro_config.py`）
- `cappro_l36` 的 CapPro 字段逐个照抄公开的 `_CONFIG.model`。和发布配置比，只有 `max_token_len` 不同：发布配置是 200，这里是 128。另外 `action_dim=32`、`action_horizon=50`。单元测试会比对。
- `pi05lora_l36` 只把 `use_support_context`、`use_caption_supervision` 设成 False。
- `cappro_l36_nocap` 只把 `caption_loss_weight` 设成 0。
- 配方和 `contextflow.config` 的 b0 逐项相同，单元测试会比对：batch 32、30k 步、AdamW（b1 0.9、b2 0.95、wd 1e-10、裁剪 1.0）、cosine（warmup 1,000，2.5e-5 → 2.5e-6）、不用 EMA、seed 42，数据目录、归一化统计量、36 个训练任务都相同。
- checkpoint 每 2,000 步存一次，保留最新一个和每 10,000 步的，最后存 29999。

**数据**（`contextflow/cappro_data.py`）
- 机器人样本：和 B0 的 `CFDataset` 同一个索引，同一个 `EpochSampler(len, seed)`，当前观测也一样：
  - 俯视、腕部 224×224 uint8，作为 `base_0_rgb`、`left_wrist_0_rgb`；
  - 8 维 quantile 归一化状态离散后写进 prompt；
  - 动作是 7 维归一化后补零到 32 维的 50 步动作块。
- 第三个相机键 `right_wrist_0_rgb`：openpi 的 `preprocess_observation` 要求有这个键，放全零图，mask 为 False。它的 token 在所有注意力里都被屏蔽，也不占位置，等于没有第三路相机。
- 视频：`np.random.default_rng([seed, epoch, 帧下标])` 先抽一次 CFDataset 的指令丢弃硬币（抽了不用，CapPro 一直给指令），再从这个任务的 50 条里均匀抽一条。所以种子相同时，每个样本抽到的视频和 video_icl 的相同。
- caption：按 t/(T−1) 找阶段（`data/phases`），用 `tokenize_caption_teacher_forcing`（96）处理。
- 留出任务的机器人数据和视频池都有断言。

**训练循环**（`contextflow/cappro_train.py`，从 `contextflow/train.py` 改出来：同样的 train state、sharding、checkpoint 格式和日志）
- loss 是公开的 `compute_loss_with_metrics`：动作 flow loss（32 维平均，包括补零的维度，和上游 openpi 相同）加上 0.1 × caption loss。
  - 记作差异：B0 的 loss 只算前 7 维。
- 冻结用 `get_freeze_filter()`：`.*llm.*` 里除 LoRA 以外冻结，SigLIP 和新模块训练。可训练 472.2M，总参数 3,408.7M。
- **一个决定：可训练参数用 float32 存，冻结参数用 bf16 存**。
  - 公开代码用模型 dtype（bf16）创建 `caption_action_gate`、`caption_query_tokens` 和 `support_role_embeddings`。
  - 在 bf16 里，0.1 附近的间隔是 2^-11 ≈ 4.9e-4。AdamW 一步的更新约为 lr = 2.5e-5，小于间隔的一半，会被舍入掉，门控就永远动不了。
  - 用 float32 存，这三个参数才能训练。模型代码在用到它们的地方会转成计算 dtype，所以不用改发布的文件。
  - 冻结参数用 bf16，和 contextflow/train.py、openpi 相同。
- 参数清单写进每个 run 的 `param_report.json`，开头的日志里也有：
  - 51 个张量从 pi05_base 加载：可训练的有 SigLIP 23 个、action_in/out_proj 4 个、time_mlp 4 个；冻结的有 llm 20 个。
  - 33 个是新建的，随机初始化：LoRA 20 个、`caption_action_gate`、`caption_query_tokens`、`support_role_embeddings`、`support_grid_*` 6 个、`support_progress_*` 4 个。
  - checkpoint 里没有用不上的张量。

**评测策略**（`contextflow/cappro_policy.py`）
- 接到 `eval_libero --policy cappro` 和 `vid_eval --policy cappro`。
- `--demo human/human_mismatch/none`、`--demo_index`、`--no_prompt` 和 video_icl 相同。屏蔽视频用公开的 `make_null_video_support`。支持字段用公开的 `attach_video_support` 接上。
- 参数按 bf16 恢复，和公开的 `create_trained_policy` 相同。
- `chunk_progress` 传 0，模型不读它，单元测试验证过。
- `vid_eval` 加了条件 p1（不看视频的模型，给指令），check 时也核对 `--policy`。结果 json 里有视频路径和每次推理的耗时。

**单元测试**
- 命令：`JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_cappro.py`，9 个全部通过，532.77 s，日志 `logs/m3/unit_tests.log`。
- 前两次运行各失败过一个测试，都是测试代码本身的错：LoRA 张量名的写法，以及 monkeypatch 泄漏到下一轮循环。日志保留在 `unit_tests_run1_failed.log` 和 `unit_tests_run2_8passed_1failed.log`。
- 覆盖的内容：
  1. 配置和发布版、B0 的配方一致。
  2. 真实尺寸的参数清单和可训练集合：从 pi05_base 加载 51 个，CapPro 新建 33 个，基线新建 20 个。
  3. **留出任务不进训练**：36 个任务、251,068 帧、1,516 条示范、1,800 条视频里没有留出任务或留出视频；前 2,000 个样本抽到的任务和视频都不是留出的；传入留出任务会触发断言。
  4. **样本顺序和基线相同**：seed 42 下前 200 个样本，cappro_l36、pi05lora_l36 和 B0 的任务、示范、帧逐个相同，图像、token、动作逐位相同；只有 CapPro 多了视频和 caption 字段。这 200 个样本覆盖 36 个任务、188 条不同的视频。
  5. 视频的抽取和 video_icl 相同（前 300 个样本）。
  6. **caption 标签按进度选对**：先用合成边界测 `phase_of`；再取 9 条真实示范共 1,881 帧，每一帧的描述都等于从标签文件重新推出来的那一段，caption 字段等于该描述的 token；每条示范的每一段都被选到过。
  7. **屏蔽视频时换掉视频内容，loss 逐位不变**：caption 指标、采样出的动作也逐位不变。不屏蔽时换内容，loss 会变（4.458760 对 4.459989）。
  8. `chunk_progress` 不影响输出。
  9. 调试配置训 3 步：门控参数是 float32 且变了；存档、重新加载、策略在三种视频模式、给不给指令下都输出有限的动作；基线只接受 `--demo none`。

**试跑**（`cappro_l36`，前 2 个训练任务 100、101，18,827 帧，300 步，batch 32，4 卡 FSDP 4，cosine warmup 30）
- 检查：`cappro_trial check`，`outputs/report/m3_trial_check.json`；曲线 `outputs/report/m3_trial_curves.png`；日志 `logs/m3/trial_cappro_4gpu_fsdp4.log`。

| 条件 | 结果 |
| --- | --- |
| action loss 下降 | 前 3 次记录的均值 0.338 → 后 3 次 0.031 |
| caption token 准确率高于"每次都猜最常见 token" | 最常见 token（id 573）占全部监督 token 的 16.5%，按 18,827 帧、237,844 个 token 统计。准确率 0.183 → 0.920，第 100 步以后稳定在 0.89–0.92。另一个更强的参照是"每个位置猜该位置最常见的 token"，为 51.3%，也明显低于 0.92 |
| caption 准确率在上升 | 是，见上 |
| 门控 tanh(γ) 离开初值 0.0997 | 0.09977 → 最低 0.09940 → 最后 0.09952，一直在变 |
| 没有 NaN | 全部有限 |

- caption loss 7.17 → 0.76；手的 token（left/right）准确率从 0.06 升到 1.00（约第 70 步）。
- 存档、重新加载、采样：
  - 第 299 步存档；`--resume` 从 299 恢复完整训练状态，第 300、301 步 action loss 0.031/0.030，caption 准确率 0.921/0.920，和中断前接得上（`logs/m3/trial_resume.log`）。
  - 用 299 的 checkpoint 按 h1 跑 S1：0/50，全流程跑通。只在 2 个 libero_10 任务上训了 300 步，本来就不会做 S1（`outputs/eval/cappro_l36_m3_trial/299/held/h1/`）。

**测速**（H20，batch 32，每个设置 41 步，取第 10–40 步的记录）

| 模型 | 卡数 | 并行方式 | 秒/步 | 峰值显存/卡 | 30k 步 |
| --- | --- | --- | --- | --- | --- |
| cappro_l36 | 4 | FSDP 4 | 5.25 | 16.6 GB | 43.8 h |
| cappro_l36 | 4 | 数据并行 | 5.27–5.35 | 23.6 GB | 44 h |
| cappro_l36 | 8 | 数据并行 | 2.74–2.76 | 23.6 GB | 23.0 h |
| pi05lora_l36 | 8 | 数据并行 | 1.20 | 23.4 GB | 10.0 h |
| pi05lora_l36 | 4 | FSDP 4 | 3.74（同时 GPU 6 上在跑一个评测进程，偏慢） | 16.4 GB | — |

- 8 卡跑 30k 步要 23 h，远低于第 11 节的 72 h。
- 你的粗估是 4 卡 4–5 秒/步，实测 5.3。

**M3 验收**：单元测试 9 个通过，覆盖了要求的四项；试跑的五个条件全部满足；存档、重新加载、采样、h1/S1 评测都正常；4 卡和 8 卡的速度、显存都测了。M3 通过。

## M4 正式训练（2026-12-02 19:31 开始，r5hcz）

- **安排**：按实测速度，两个 T1 模型先后各用 8 卡，比 4 卡加 4 卡并行早完成。
  - 先后各用 8 卡：cappro_l36 约 23 h，再训 pi05lora_l36 约 10 h，T1 约 33 h 完成。
  - 4 卡加 4 卡并行：cappro_l36 要 44 h。
  - 驱动程序 `contextflow/cappro_pipeline.py` 按这个顺序执行：
    1. train_cappro；
    2. eval_cappro_t1，评测 h1–h6 和训练任务 h1；
    3. train_lora；
    4. eval_lora_t1，评测 p1；
    5. eval_cappro_t2，评测 h7 和 10000/20000 步的 h1、h3；
    6. train_nocap；
    7. eval_nocap_t2。
  - 每个阶段完成后写 `state/stage_*.done`，中断后可以接着跑，训练从最后一个 checkpoint 恢复。
- 启动：19:30:59 `setsid nohup python -m contextflow.cappro_pipeline >> logs/pipeline.log`（pid 1008874）。
  - cappro_l36 的训练日志 `logs/m4/train_cappro_l36.log`，8 卡数据并行，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`。
  - 第 0 步：action_loss 0.354，caption_loss 6.99。
- B0 的 p1 重测已经在 18:31–18:46 做完（见 M5）。

## 安排变更：两个对照模型交给别的机器（2026-12-03 02:20，r5hcz）

- 用户通知，任务书是 `cappro/GOAL_offload.md`：
  - `pi05lora_l36`（阶段 `train_lora`、`eval_lora_t1`）交给 d9r42（t-20261129233922-d9r42）；
  - `cappro_l36_nocap`（阶段 `train_nocap`、`eval_nocap_t2`）交给 p5wsv（t-20261203020019-p5wsv）。
  - 两台机器从本仓库的 tag `cappro_m3` 克隆代码，只读使用，就是 r5hcz 正在训练 cappro_l36 的版本。
  - 它们在 `cappro/state/` 写这 4 个阶段的标记，checkpoint 和评测结果写在原来的位置：`checkpoints/<配置>/run`、`outputs/eval/<配置>/29999`、`outputs/report/check_<配置>_29999_*.json`。
  - 过程记在 `cappro/PROGRESS_offload_d9r42.md` 和 `cappro/PROGRESS_offload_p5wsv.md`。
  - REPORT.md 仍由本会话写，直接读这些结果。
- **本机不再训练和评测这两个模型，也不动 `state/` 里的标记。**
- 对流水线的处理：
  1. 原来的驱动进程（pid 1008874，19:30 启动）在内存里有旧的阶段表。到 `train_lora` 时，如果标记还没写好，它会在本机开训，甚至用 `--overwrite` 清掉 d9r42 正在写的目录。
     - 所以 02:23 只给驱动进程发了 SIGTERM。训练进程 pid 1008876 不受影响，继续训练，当时在第 9,020 步，日志照常写。
  2. 驱动改成 `cef6d95` 的版本：
     - 这 4 个阶段列在 `OFFLOADED` 里，不管标记在不在，本机都不跑，只在日志里记一行；也不创建、不删除这些标记。
     - `train()` 发现本机已有同一配置的训练进程时，等它结束，不另开一个。
     - CapPro 自己的评测之后，加了离线 N̂ 两个阶段：cappro_l36 的 10000/20000/29999；nocap 的等 p5wsv 的 checkpoint 齐了再算。
  3. 02:23:17 启动新驱动（pid 1428262，`logs/pipeline.log`）。它记下 "cappro_l36: trainer already running (pids [1008876]); waiting for it"。
- 本机接下来的顺序：
  1. cappro_l36 训完（预计 12-03 18:10 左右）；
  2. `eval_cappro_t1`：h1–h6 和训练任务 h1；
  3. `eval_cappro_t2`：h7，以及 10000/20000 的 h1、h3；
  4. cappro_l36 的离线 N̂；
  5. 等 p5wsv 的 nocap checkpoint 齐了，再算 nocap 的 N̂。
  6. REPORT.md 读 d9r42、p5wsv 写到原位置的结果。
- 02:23 时 `cappro/state/` 还不存在，两台机器都还没有认领。
- 02:50 再看，4 个认领标记都已经写好（本机没有动它们）：
  - `stage_eval_lora_t1.done`：2026-12-03 02:26:29 claimed by t-20261129233922-d9r42-worker-0 (offload, see PROGRESS_offload_d9r42.md)
  - `stage_eval_nocap_t2.done`：2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md)
  - `stage_train_lora.done`：2026-12-03 02:26:29 claimed by t-20261129233922-d9r42-worker-0 (offload, see PROGRESS_offload_d9r42.md)
  - `stage_train_nocap.done`：2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md)

## M5 评测（r5hcz）

**B0 重测 p1**（2026-12-02 18:31–18:46）
- 命令：`vid_eval run --policy contextflow --config b0 --checkpoint $CF/outputs/checkpoints/b0/run/29999 --conds p1`，held 和 train 各一次。
- 协议：颜色修正（`eicl.cf_colorspace_eval`）、50 次、初始状态 0–49、seed 7、每 5 步重规划。每张卡跑 2 个进程，用 GPU 0、1、6、7。
- 代码提交 35a6b57。M1 验证过 B0 的策略在合并树和上游 openpi 下给出逐位相同的动作。
- 结果在 `outputs/eval/b0/29999/{held,train}/p1/`；`vid_eval check` 两组都是 0 个问题（`outputs/report/check_b0_29999_{held,train}.json`）。

| 任务组 | S1 / TS1 | S2 / TS2 | O1 / TO1 | O2 / TO2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 留出任务，重测（颜色修正） | 9 | 14 | 0 | 4 | 27/200 = 13.5% |
| 留出任务，原始渲染（$CF/outputs/eval/b0） | 9 | 9 | 0 | 2 | 20/200 = 10.0% |
| 训练任务，重测 | 50 | 48 | 48 | 47 | 193/200 = 96.5% |
| 训练任务，原始渲染 | 50 | 47 | 48 | 46 | 191/200 = 95.5% |

- 原始渲染的数字从 `$CF/outputs/eval/b0/<suite>/task_XX.json` 重新数过，和 GOAL.md 给的 20/200、191/200 相同。

## M4 过程检查（2026-12-03 10:49–11:45，r5hcz）

- 10:49 `nvidia-smi`：8 张卡上只有 cappro_l36 的训练进程（pid 1008876），每张 34.1 GB、100%。驱动进程 pid 1428262 还在等它（`logs/pipeline.log` 最后一行 02:23:17）。
- 三个正式训练的 `metrics.jsonl`（11:41 读）全部有限，没有 NaN：

| run | 主机 | 已到步数 | 秒/步（中位数） | action loss：第 0 步 → 4000 → 12000 → 20000 → 最新 | caption loss / 准确率（最新） | tanh(γ)：第 0 步 → 最新 |
| --- | --- | --- | --- | --- | --- | --- |
| cappro_l36 | r5hcz | 21,300 | 2.722 | 0.3536 → 0.0211 → 0.0179 → 0.0149 → 0.0147 | 0.0005 / 0.9999 | 0.09976 → 0.10164 |
| pi05lora_l36 | d9r42 | 27,750 | 1.188 | 0.0812 → 0.0201 → 0.0169 → 0.0137 → 0.0114 | — | — |
| cappro_l36_nocap | p5wsv | 12,000 | 2.736 | 0.3536 → 0.0206 → 0.0179 → — → 0.0175 | 7.915 / 0.131（权重 0，不训练） | 0.09976 → 0.09793 |

- cappro_l36 的 checkpoint 10000、20000 已存好。按 2.72 秒/步，29999 大约 18:15 存完。
- nocap 的门控在没有 caption 损失时往下走（0.0998 → 0.0979），cappro_l36 的往上走（→ 0.1016）。这只是过程记录，结论等 T2。

**离线 N̂ 代码的 CPU 冒烟测试**（不是结果，只验证流水线 `nhat_cappro` 阶段要跑的代码）
- 脚本 `.cache/tmp/nhat_smoke/smoke.py`，`JAX_PLATFORMS=cpu`，绑在 CPU 120–179 上，不占 GPU。用 cappro_l36 的 10000，取 necessity `queries.json` 留出部分的第 1 帧（S1，ep 1，第 5 帧）和第 1 组噪声。
- 三种视频（正确 `libero_spatial/task03/demo_00`、配对 `task08/demo_00`、屏蔽）都能算。我们的 32 维平均和公开的 `compute_loss_with_metrics` 的 action_loss 相对差 0、1.3e-7、2.3e-7，在 bf16 的舍入范围内。
- 7 维速度 MSE：正确 0.2716，配对 0.2945，屏蔽 0.3009。caption loss：正确 1.5e-5，配对 1.0e-5，屏蔽 0.128。S1 和 S2 的阶段描述相同，所以配对视频的 caption loss 也很低。
- 输入检查（同一次 CPU 运行）：留出部分 320 帧、40 组、8 组噪声（seed 20261203）；视频是 (8, 224, 224, 3) uint8，屏蔽时帧全黑、mask 全 False；基线 pi05lora_l36 没有视频字段。

**报告生成器**（`contextflow/cappro_report.py`，提交 431453a）
- 每个问题先给一句回答，再列配对检验和分任务的成功次数。回答只按检验结果分支：p < 0.05 才说"显著"，否则写"测不出"并给出 80% 检出能力下的最小可检出差。不一致配对太少、检出能力达不到时也照实写。
- 第 7 节"和论文比"分四档：成立；方向相同但不显著；持平或方向相反、不显著；相反且显著。
- 曲线图标题换成 ASCII（原来的中文括号在 DejaVu 字体里缺字）。
- 用 V-P s42 充当 CapPro、B0 重测充当 LoRA 基线，在 `.cache/tmp/report_dry/` 里试生成过一次，各个分支的文字都检查过。正式的 REPORT.md 会在结果齐了以后重新生成。
- V-P s42、s43 的 h1–h6 和 `$VID/outputs/eval/vid_b/<种子>/held_table.md` 逐格相同；V-R 的 h1、h2、h3 和 `$VID/outputs/report/REPORT.md` 的表相同；B1 117/200 和 `$CF/outputs/report/REPORT.md` 相同。
- CapPro 发布文件的 sha256 预检（`cappro_tree verify`，写到 `.cache/tmp/sha_precheck.json`）：40 个发布文件、23 份合并树拷贝和 M0 记录全部相同。M6 再正式核对一次。

## M4/M5：pi05lora_l36（d9r42 训练和评测，2026-12-03 12:26–13:10 在 r5hcz 核对）

- d9r42 在 12:25:59 存完 `checkpoints/pi05lora_l36/run/29999`（`_CHECKPOINT_METADATA`、`params`、`train_state`、`assets` 都在，9.0 GB）。保留了 10000、20000、29999。
- `metrics.jsonl` 600 条记录，第 0–29950 步，全部有限。action loss 第 0 步 0.0812，最后 20 次记录平均 0.0113。中位数 1.188 秒/步。
- 评测（d9r42 的 `offload/d9r42/eval_lora_t1.sh`，命令和本机流水线的 `eval_lora_t1` 相同）：12:26:41 开始，12:49:31 结束，0 个失败。
- d9r42 写的 `outputs/report/check_pi05lora_l36_29999_{held,train}.json`：各 4 个文件，0 个问题。
- 本机 13:08 用同样的参数重跑了一遍 `vid_eval check`，写到 `.cache/tmp/recheck_pi05lora_l36_29999_{held,train}.json`，也是 4 个文件、0 个问题。8 个结果 json 的 `demo` 都是 `mode none, video None, no_prompt False`，checkpoint 都是 `pi05lora_l36/run/29999`，评测主机都是 d9r42。

| pi05lora_l36 29999，p1 | S1 / TS1 | S2 / TS2 | O1 / TO1 | O2 / TO2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 留出任务 | 7 | 10 | 0 | 0 | 17/200 = 8.5% |
| 训练任务检查 | 50 | 47 | 50 | 49 | 196/200 = 98.0% |

- 作为对照，B0 用同一协议重测是留出 27/200、训练任务 193/200（M5 上面一节）。

## M4 完成：cappro_l36（2026-12-03 18:16，r5hcz）

- 18:15:14 存完 `checkpoints/cappro_l36/run/29999`（`_CHECKPOINT_METADATA`、`params`、`train_state`、`assets`，9.1 GB）；保留 10000、20000、29999。训练进程 18:16 退出，驱动程序记 `cappro_l36: trainer exited; finished = True`，接着开始 `eval_cappro_t1`。
- 训练从 12-02 19:31 到 12-03 18:15，共 22.7 小时。`metrics.jsonl` 600 条记录（第 0–29950 步），所有指标都有限，没有 NaN。中位数 2.718 秒/步，峰值显存 23.55 GB/卡。
- 最后 20 次记录的平均：action loss 0.01256（第 0 步 0.3536），caption loss 0.00054（第 0 步 6.986），caption token 准确率 0.9998，手（left/right）token 准确率 1.000。
- 门控 tanh(γ)：第 0 步 0.09976，最低 0.09877，最高 0.10204，最后 0.10203。
- 两个 T1 模型都已训完：cappro_l36（r5hcz）和 pi05lora_l36（d9r42，12:26 完成）。曲线由 `python -m contextflow.cappro_report` 画到 `outputs/report/train_curves.png`，四个面板是 action loss、caption loss、caption 准确率和门控值。

## M5：cappro_l36 29999 的 T1 评测（2026-12-03 18:16–19:21，r5hcz）

- 流水线阶段 `eval_cappro_t1`：留出任务 h1–h6 用 GPU 0–5，训练任务检查 h1 用 GPU 6–7，每卡 3 个进程，代码提交 da822e5 时的 `contextflow.vid_eval`/`cappro_policy`（评测相关文件从 `cappro_m3` 起没有改过）。
  - 协议和 video_icl 相同：每个（条件，任务）一个 `eicl.cf_colorspace_eval` 进程，颜色修正，50 次，初始状态 0–49，seed 7，每 5 步重规划。
  - 18:16:19 开始，19:21:39 全部结束，0 个失败。
- `vid_eval check`（流水线自动跑）：`outputs/report/check_cappro_l36_29999_held.json` 24 个文件、0 个问题；`check_cappro_l36_29999_train.json` 4 个文件、0 个问题。
  - 检查项包括：文件齐全、每个 50 次、初始状态 0–49、seed 7、每 5 步重规划、颜色修正、checkpoint 和 `--policy` 都对，每个条件用的视频都对。h1/h4 是本任务 demo_00，h3/h5 是配对任务 demo_00（S1↔S2，O1↔O2），h2/h6 是 `make_null_video_support`。
  - 每个结果 json 的 `demo` 里记了视频名、`frames.npy` 路径和 8 个进度值。
- 在 3 进程/卡的负载下，每次推理的中位数是 0.28–0.79 s；M1 单进程时是 0.275 s。

| cappro_l36 29999 | S1 / TS1 | S2 / TS2 | O1 / TO1 | O2 / TO2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 留出 h1（本任务视频 + 指令） | 0 | 26 | 0 | 0 | 26/200 |
| 留出 h2（屏蔽视频 + 指令） | 0 | 3 | 0 | 0 | 3/200 |
| 留出 h3（配对任务视频 + 指令） | 1 | 17 | 1 | 0 | 19/200 |
| 留出 h4（本任务视频，不给指令） | 1 | 1 | 0 | 0 | 2/200 |
| 留出 h5（配对任务视频，不给指令） | 1 | 4 | 3 | 0 | 8/200 |
| 留出 h6（屏蔽视频，不给指令） | 0 | 1 | 0 | 1 | 2/200 |
| 训练任务检查 h1 | 50 | 41 | 50 | 48 | 189/200 |

- 对照（同一协议）：pi05lora_l36 p1 留出 7/10/0/0 = 17/200，训练任务 196/200；B0 重测 p1 留出 9/14/0/4 = 27/200，训练任务 193/200。
- 主要的配对检验（报告第 5 节，双侧精确 McNemar，n = 200）：
  - h1 对 LoRA p1 是 26 对 17，p = 0.14；
  - h1 对 B0 重测是 26 对 27，p = 1；
  - h1 对 h3 是 26 对 19，p = 0.092；
  - h1 对 h2 是 26 对 3，p = 1.5e-6；
  - h4 对 h5 是 2 对 8，p = 0.031。
  - 按任务拆开：CapPro 只在 S2 上高于两个基线（26 对 10、26 对 14），S1 上是 0 对 7、0 对 9。
- **S1 的失败方式**：只看了保存下来的一段视频，即 trial 0（`outputs/eval/cappro_l36/29999/held/h1/libero_spatial/videos/task_03_trial_0_failure.mp4`），第 90、130、160、190、219 帧。
  - 机器人先去柜子顶上的那只碗，把它拿起来，放到盘子上。
  - 饼干盒上的碗（S1 的目标）一直没动，220 步用完，判失败。
  - 柜子顶上的碗正是训练任务 spatial 9（"on the wooden cabinet"）的目标。这一次试验里，CapPro 在 S1 的场景里做了一个训练任务的动作。只看了 1 次，不推广到 50 次。
- 报告：`python -m contextflow.cappro_report`（提交 14e8ada）重新生成了 REPORT.md，问题 1–5 都有了回答。T2 的格子还空着。

## 只读目录核对（2026-12-03 19:37–19:45，r5hcz）

用 M0 的办法 `find <目录> -newer $CP/env.sh` 又查了一遍（env.sh 的 mtime 是 12-02 17:35）。`video_icl`、`embodied_icl`、`icl`、`$SH/libero` 下没有更新的文件。其余结果如下：

- **`paper_icml2027/scripts/__pycache__/mcnemar_power.cpython-311.pyc`：本会话写的，已删掉。**
  - 13:08:59 我核对 McNemar 检出能力时，直接用 conda 的 python 以 `exec_module` 加载了 `mcnemar_power.py`，没有设 `PYTHONDONTWRITEBYTECODE=1`，Python 就在只读目录里写了字节码缓存。
  - 19:41 删除了这个 .pyc 和空的 `__pycache__` 目录。`scripts/` 下的 4 个 .py 文件没有变（mtime 还是 12-01），但 `scripts/` 目录本身的 mtime 变成了 19:41:21。
  - 报告生成器 `cappro_report` 也用同样的方式加载这个脚本，但它一直在 env.sh 下运行（`PYTHONDONTWRITEBYTECODE=1`），没有写过缓存。
  - 以后所有 python 调用都设 `PYTHONDONTWRITEBYTECODE=1`。
- **`cappro/code_official/.git` 目录的 mtime（11:41:40）：本会话造成的，没有文件被改。**
  - 原因是 11:41 我在 sha256 预检里跑了一次 `git -C code_official status`。git 会临时建再删 `index.lock`，目录的 mtime 就变了。`index` 文件本身没变（mtime 12-02 13:20）。
  - 19:36 的 `cappro_tree verify` 显示 40 个发布文件和 M0 逐个相同。
  - 以后在只读仓库里只用 `git --no-optional-locks`。
- **空 blob 对象 `e69de29…` 的 mtime（12-02 17:37:39）：M0 时留下的。**
  - 这个对象出现在 `contextflow_pi05/code/.git/objects/e6/`、`necessity/code_*/.git/objects/e6/` 下。它和 `cappro/code/.git` 里的是同一个 inode，`git clone` 本地克隆时用了硬链接，一共 12 个链接。
  - M0 在 `cappro/code` 提交时，git 发现这个对象已经存在，只更新了它的 mtime（freshen）。对象按内容寻址，内容没有变。
- **`contextflow_pi05/code/.git` 目录的 mtime（12-03 17:59:19）：不是本会话。**
  - 那段时间本会话只在跑 `sleep` 和 `tail`，所以是别的会话在那个仓库里跑了 git 命令。
- **`conda_envs/openpi/.../numpydantic/ndarray.pyi`（12-03 19:32:21）：没有找到是本会话的哪个进程。**
  - 这次是 612 字节，内容和以前相同。conda env 里比 env.sh 新的只有这一个文件。
  - 19:32 前后本机的 openpi 进程都带着 `cappro_site` 的防护：流水线、vid_eval 和它的 `cf_colorspace_eval` 子进程。`/proc/<pid>/environ` 里能看到 PYTHONPATH 包含 `cappro_site`。防护生效时，import 不改这个文件（M0 测过，19:38 又测了一次）。
  - 我在 19:31–19:33 用 conda python、不带 env.sh 跑过两次抽帧，只 import 了 av、numpy、PIL。测过，这三个包不会带出 numpydantic。
  - 共享存储上，别的机器、别的项目也用这个环境，它们每次 import numpydantic 都会改写这个文件（M0 记过）。

## M6 报告（第一版）和 T2 的本机部分（2026-12-03 19:36–21:10，r5hcz）

**M6 sha256 核对**：19:36:25 跑了 `python -m contextflow.cappro_tree verify --out outputs/report/cappro_release_sha256_m6.json`（日志 `logs/m6_sha256_verify.log`），退出码 0。40 个发布文件、23 份合并树拷贝都和 M0 记录（12-02 17:30:54）逐个相同，`identical: true`。

**T2：cappro_l36 的 h7 和中间 checkpoint**（流水线阶段 `eval_cappro_t2`，19:21:44–20:27:52）
- GPU 分配：29999 的 h7_d1、h7_d2 用 GPU 0–1；10000 的 h1、h3 用 GPU 2–4；20000 的 h1、h3 用 GPU 5–7。每卡 3 个进程，协议同上。
- 三个 `vid_eval check` 各 8 个文件、0 个问题：`outputs/report/check_cappro_l36_29999_held.json` 这次覆盖成 h7 的那一份，`check_cappro_l36_10000_held.json`，`check_cappro_l36_20000_held.json`。

| cappro_l36 | S1 | S2 | O1 | O2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 29999 h7_d1（demo_01，不给指令） | 1 | 2 | 0 | 0 | 3/200 |
| 29999 h7_d2（demo_02，不给指令） | 1 | 2 | 1 | 0 | 4/200 |
| 10000 h1 | 0 | 3 | 2 | 0 | 5/200 |
| 10000 h3 | 0 | 7 | 1 | 0 | 8/200 |
| 20000 h1 | 0 | 9 | 1 | 0 | 10/200 |
| 20000 h3 | 0 | 11 | 1 | 0 | 12/200 |

- **一处要注意的覆盖**：流水线的检查文件名只按（配置，步数，held/train）区分。`eval_cappro_t2` 的 h7 检查把 T1 的 `check_cappro_l36_29999_held.json`（h1–h6，24 个文件，0 个问题，19:21:42）覆盖成了 h7 的结果。
  - T1 那次检查的结论记在 `logs/pipeline.log` 的 19:21:42 那一行和本文件的 M5 一节。
  - 为了让 h1–h6 的核对仍有文件可查，我用同样的参数重跑了 h1–h6 的检查，写到新文件 `outputs/report/check_cappro_l36_29999_held_h1-h6.json`，见下面。

**T2：离线 N̂（cappro_l36）**（流水线阶段 `nhat_cappro`，20:27:52–20:59:35）
- 三个 checkpoint 各用一张卡，每个约 1,890 s，写出 `outputs/loss/cappro_l36_{10000,20000,29999}.npz`，所有值都有限。
- 20:59 以后 `nhat_nocap` 在等 p5wsv 的 nocap checkpoint（每 600 s 看一次）。
- 汇总：`python -m contextflow.cappro_nhat summary` 写 `outputs/report/nhat.json`，同时用同一段代码从 necessity 的 npz 重算了 V-R、V-P 的值。重算结果和 necessity 报告里的一致：V-P 留出 N̂_swap 是 −0.2、−0.0，V-P+DS 是 −7.1。
- 单位 1e-3，7 维速度 MSE，留出任务 320 帧，给指令，方括号是按帧 bootstrap 的 95% 区间：

| cappro_l36 | L(正确) | N̂_swap | N̂_none |
| --- | --- | --- | --- |
| 10000 | 0.1245 | +0.47 [+0.11, +0.82] | +3.83 [+2.02, +5.68] |
| 20000 | 0.1381 | +0.06 [−0.41, +0.52] | +4.15 [+1.28, +7.21] |
| 29999 | 0.1515 | −0.28 [−0.89, +0.30] | +6.97 [+3.44, +10.67] |

- 不给指令那一遍：29999 的 N̂_swap 是 +0.17 [−0.59, +0.92]，N̂_none 是 +6.30。
- caption loss（每帧本阶段描述的 NLL）在 29999 时：正确视频 0.516，配对 0.527，屏蔽 0.562。
- **开头的一致性记录**：npz 的 `meta.check_released_vs_ours` 里，vmap 算出的 32 维 loss 和公开的 `compute_loss_with_metrics` 相差 0.06%–1.6%（bf16）。我查了原因（`.cache/tmp/nhat_gpu_check/`，GPU 3，29999，同样 2 帧 × 3 种视频、同一个 key）：
  - 不用 vmap 时，`action_error` 的 32 维平均和公开函数逐位相同，6/6；
  - 用 vmap 对 8 个 key 批量算时，第 0 个 key 的值和单独算的差 0.06%–1.6%。
  - 所以差别来自 bf16 下 vmap 批量计算的舍入，不是计算错了。necessity 也是这样用 vmap 算的。
  - 这种舍入噪声每帧各不相同，已经包含在按帧 bootstrap 的区间里。
- 21:07:33 重跑的 h1–h6 检查（`vid_eval check --conds h1,h2,h3,h4,h5,h6 --tasks held`，checkpoint 29999）：24 个文件、0 个问题，写在 `outputs/report/check_cappro_l36_29999_held_h1-h6.json`。报告第 10 节把检查时间也列出来，并写明了这处覆盖。

**M6 回归检查**（2026-12-03 21:14–21:25）
- `JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_cappro.py`，代码提交 e6cde08：10 个全部通过，622.89 s，日志 `logs/m6/unit_tests_head.log`。
  - 这 10 个是 M3 的 9 个，加上 e1876d4 新增的 `test_nhat_action_error_matches_release`。
  - `cappro_m3` 以后，训练、数据、模型、策略、评测相关的文件都没有改过。
- M0 的分支设置复核：`cappro/code` 当前分支是 `cappro`，origin 是 `$CF/code`；`video_icl_m2`（05f398a）是 `cappro_m0`（078bddf）的父提交。
- render_check 复核：`outputs/report/render_check.json` 的 8 张卡，`top_sum`、`wrist_sum`、`top_std`、`wrist_std` 都和 `$VID/outputs/report/render_check.json` 相同。

## T2 完成：cappro_l36_nocap（p5wsv 训练和评测）和它的离线 N̂（r5hcz），2026-12-04 01:20–02:10

- **训练**（p5wsv）：01:20:16 存完 `checkpoints/cappro_l36_nocap/run/29999`（`_CHECKPOINT_METADATA`、`params`、`train_state`、`assets` 都在）；保留 10000、20000、29999。
  - `metrics.jsonl` 600 条记录（第 0–29950 步），全部有限。中位数 2.729 秒/步。
  - 最后 20 次记录的平均：action loss 0.01233。caption loss 8.245、准确率 0.112，这一项权重为 0，只记录不训练。
- **门控**：没有 caption 损失时，tanh(γ) 0.09976 → 最低 0.09721 → 最后 0.09847，第 10000 步 0.09805，第 20000 步 0.09856。cappro_l36 是往上走到 0.10203。
- **评测**（p5wsv，01:20:32–02:00:12）：留出任务 h1、h2、h3，训练任务检查 h1。
  - p5wsv 写的 `outputs/report/check_cappro_l36_nocap_29999_{held,train}.json`：12 个文件和 4 个文件，0 个问题。
  - 本机 02:09 用同样参数重查（`.cache/tmp/recheck_nocap_29999_{held,train}.json`），也是 12 个文件和 4 个文件，0 个问题。

| cappro_l36_nocap 29999 | S1 / TS1 | S2 / TS2 | O1 / TO1 | O2 / TO2 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 留出 h1 | 10 | 12 | 0 | 0 | 22/200 |
| 留出 h2 | 6 | 3 | 0 | 0 | 9/200 |
| 留出 h3 | 6 | 8 | 0 | 0 | 14/200 |
| 训练任务检查 h1 | 50 | 46 | 49 | 49 | 194/200 |

- **配对检验**：
  - CapPro h1 对 nocap h1：26 对 22，p = 0.57；
  - nocap h1 对 h3：22 对 14，p = 0.057；
  - nocap h1 对 h2：22 对 9，p = 0.0044；
  - 训练任务 CapPro 对 nocap：189 对 194，p = 0.27。
- **离线 N̂**：流水线阶段 `nhat_nocap`，r5hcz GPU 0–2，01:29:35–02:00:57，写出 `outputs/loss/cappro_l36_nocap_{10000,20000,29999}.npz`。02:00:57 流水线记 `pipeline finished`。
  - `cappro_nhat summary` 重写了 `outputs/report/nhat.json`。
  - 29999、给指令时：N̂_swap −2.65 [−3.85, −1.50]，即换成配对任务的视频后 loss 反而小了；N̂_none +2.83 [−0.33, +6.07]（1e-3）。
- 02:10:20 再跑一次 `cappro_tree verify`：40 个发布文件、23 份拷贝和 M0 记录全部相同。随后重新生成 REPORT.md（`cappro_report`，代码 e6cde08），问题 1–6 都有回答。
- **只读目录**：用 21:05 的文件做参照，`find -newer` 查了 contextflow_pi05、video_icl、embodied_icl、icl、code_official、necessity、paper_icml2027、`$SH/libero`，都没有新文件。
  - conda env 里只有 `numpydantic/ndarray.pyi` 在 12-04 01:50:17 又被改写了一次（612 字节）。
  - 那一刻本机没有新进程启动：本机最近的 openpi 进程是 01:29:35 起的 3 个 N̂ 进程，都带防护。所以这次也不是本会话。

## 验收清单（第 10 节 T1，2026-12-04 02:15，r5hcz）

| 里程碑 | 验收项 | 证据 |
| --- | --- | --- |
| M0 | hostname，8 卡空闲 | 本文件 M0：`t-20261202200040-r5hcz-worker-0`，17:17 每卡 3 MiB、没有计算进程 |
| M0 | 克隆，`cappro` 分支开在 `video_icl_m2` 上 | 分支 `cappro`，origin `$CF/code`，`cappro_m0` 的父提交是 05f398a |
| M0 | 合并树和发布文件的 sha256 | `outputs/report/merged_tree_manifest.json`（57 个文件，0 个问题），`cappro_release_sha256.json`（40 个） |
| M0 | env.sh 能 import | `outputs/report/m0_envcheck.json`：30 个模块，0 个失败，openpi 来自合并树 |
| M0 | render_check | `outputs/report/render_check.json`：8 卡都是 17989059 / 18617173，和 `$VID` 的相同 |
| M1 | 合并树一致性 | `outputs/m1/consistency.json`：float32 和 bf16 的相对差都是 0，换 rng 差 30.5% 和 30.0%，`pass: true` |
| M1 | 未训练的 CapPro 能算 loss、能采样 | `outputs/m1/untrained.json`：loss 1.1077，动作 (4, 50, 32) 全部有限 |
| M1 | h1/S1 跑通，测推理耗时 | `outputs/eval/cappro_l36_untrained/0/held/h1/libero_spatial/task_03.json`，0 个问题；中位数 0.275 s/次 |
| M2 | 支持视频库 | `outputs/report/support_bank_summary.json`：2,000 条，0 个问题；4 张缩略图 |
| M2 | 阶段描述 | `data/captions/` 36 个文件，最长 15 个 token（≤ 96） |
| M2 | 阶段边界和夹爪核对 | `data/phases/phases.json`，`outputs/report/phases_check.json`：缺标签 0%，夹爪核对的中位数和 p95 已报告，原因已查 |
| M3 | 单元测试 | `logs/m3/unit_tests.log` 9 个通过；HEAD 上 `logs/m6/unit_tests_head.log` 10 个通过 |
| M3 | 试跑 300 步和测速 | `outputs/report/m3_trial_check.json`，`pass: true`；测速表在本文件 M3 |
| M4 | 两个 T1 模型训完，曲线 | `checkpoints/{cappro_l36,pi05lora_l36}/run/29999`；`outputs/report/train_curves.png`；`outputs/report/train/<run>/metrics.jsonl` |
| M5 | T1 评测全部完成，核对通过 | `check_cappro_l36_29999_held_h1-h6.json`（24）、`check_cappro_l36_29999_train.json`（4）、`check_pi05lora_l36_29999_{held,train}.json`（4、4）、`check_b0_29999_{held,train}.json`（4、4），都是 0 个问题 |
| M6 | REPORT.md 和 sha256 | `outputs/report/REPORT.md` 逐条回答问题 1–6，第 8 节是差异表；`cappro_release_sha256_m6.json` 的 `identical: true` |
- 代码打了 tag `cappro_m6`（e6cde08），即生成最终 REPORT.md 的版本。
