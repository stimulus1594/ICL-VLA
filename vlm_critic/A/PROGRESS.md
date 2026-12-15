# vlm_critic A：执行记录（p5wsv）

任务书 `$VC/GOAL.md` 第 3、4 节（A）。时间都是 UTC，主机 `t-20261203020019-p5wsv-worker-0`（下称 p5wsv）。

路径记法和任务书相同：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$VC=$ZW/vlm_critic`，`$VA=$VC/A`，`$CR=$ZW/critic`，`$PC=$ZW/pi0_check`，`$PB=$PC/B`，`$CF=$ZW/contextflow_pi05`，`$RL=$ZW/relayout`，`$LT=$ZW/layout_test`。

## M0 环境检查（2026-12-07 10:57 – 11:03）

**机器**
- `hostname`：`t-20261203020019-p5wsv-worker-0`。8 张 NVIDIA H20（97,871 MiB），驱动 535.261.03（`nvidia-smi` 显示 CUDA 12.2）。CPU 180 核，内存 1.8 TB。
- GPU 空闲：10:57:30 和 11:01（`logs/m0/gpus.csv`）两次 `nvidia-smi`，每张卡 3 MiB、利用率 0%，`--query-compute-apps` 没有进程。容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 743，`--auto-pause --process-scope nvml`）在，不算占用（和 `$PB/PROGRESS.md` M0 相同）。
- 渲染自检（11:02，`logs/m0/render_check.log`，`outputs/m0/render_check.json`）：用克隆里的 `contextflow/render_check.py`（`$VA/clones/pb_code`，`python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7`），8 张卡都是 `top_sum` 17989059、`wrist_sum` 18617173（std 50.26 / 63.29，均值 119.51 / 123.68），`all_identical: true`，和 `$ZW/cappro/offload/p5wsv/logs/render_check.log` 的预期值逐项相同。
- 磁盘：`$VA` 所在的 vePFS（`/high_perf_store3/users`）9.7 PB，剩 2.3 PB（`df -h`，10:57）。根目录 overlay 剩 845 GB。
- 网络（10:58，`curl` 走 `HTTPS_PROXY`）：`hf-mirror.com/api/models/Qwen/Qwen3-VL-8B-Instruct` 200，`pypi.org/simple/vllm/` 200，`github.com` 200，`download.pytorch.org/whl/cu126/` 200；`huggingface.co` 不通（000）。GitHub API 被限流（共享出口 IP 的匿名额度用完），`git clone https://github.com/...` 可以用。

**克隆**（10:59，`logs/m0/clones.txt`）
```bash
export GIT_OPTIONAL_LOCKS=0
/usr/bin/git clone --no-hardlinks $PB/code $VA/clones/pb_code      && checkout --detach pc_b_m1
/usr/bin/git clone --no-hardlinks $LT      $VA/clones/layout_lib   && checkout --detach layout_m1
/usr/bin/git clone --no-hardlinks $CR      $VA/clones/critic       && checkout --detach 92526ba
# 三个克隆的 push 地址都改成 DISABLED_no_push
```
- `pb_code`：c000691d02ef（`pc_b_m1`），`layout_lib`：5d22a59d3693（`layout_m1`），`critic`：92526ba1bd72；三个工作区都干净。
- 克隆前后三个源仓库 `.git` 的 mtime 不变，`find .git -newer <克隆开始>` 都是 0 个。
- `eicl`：照 `$PB/env.sh` 把 `$ZW/embodied_icl` 放在 PYTHONPATH 上只读使用。`eicl/libero_subtasks.py` 的 sha256 是 `10941fcfd45b02f020aa0b3b885460cf878acf070c36e420ef4fef526a7531aa`（前 16 位 `10941fcfd45b02f0`，和任务书第 1.4 节相同）。
- `$PB/lib/pb_site/sitecustomize.py` 原样复制到 `$VA/code/va_site/sitecustomize.py`（`cmp` 相同），放在 PYTHONPATH 第二项。

**已有结果和检查点**（第 1.3 节）
- 48 个结果文件都在：`$PB/outputs/eval/{b32,b36}/{10000,20000,29999}/true/` 各 4 个（另有第 29999 步的 4 个训练门槛格子），`{b32,b36}/29999/{butter,empty}/` 各 2 个，`b0/{10000,20000}/true/` 各 4 个，`b0/29999/{butter,empty}/` 各 2 个，`$RL/outputs/eval/b0h/none/` 4 个；每个都有 `.layout.json`。
- 检查点都在：`$PB/outputs/checkpoints/pc_{b32,b36}/run/{10000,20000,29999}`，`$CF/outputs/checkpoints/b0/run/{10000,20000,29999}`。

**环境脚本 `$VA/env.sh`**（→ `code/env.sh`）：照 `$PB/env.sh` 抄，PYTHONPATH 换成 `$VA/clones/pb_code`、`$VC_CODE/va_site`、openpi、LIBERO、`$VA/clones/layout_lib/lib`、`$ZW/embodied_icl`、`$VC_CODE`（vc 包和录制模块）、`$VA/clones/critic/lib`；`ICL_ROOT`、`PB_ROOT` 指 `$VA`；`TMPDIR`、`XDG_CACHE_HOME`、`HF_HOME`、`HF_DATASETS_CACHE`、`JAX_COMPILATION_CACHE_DIR`（按主机分目录）、`MPLCONFIGDIR`、`CUDA_CACHE_PATH`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`PIP_CACHE_DIR`、`UV_CACHE_DIR` 都在 `$VA/.cache/` 下；`PYTHONDONTWRITEBYTECODE=1`。`CF_ROOT` 仍指 `$CF`（只读 B0 检查点和统计量）。策略环境 `$ZW/conda_envs/openpi`（Python 3.11.16，PIL 12.2.0，numpy 1.26.4，robosuite 1.4.1，torch 2.7.1+cu126），只用不改。

**M0 验收**：8 卡空闲；渲染和预期值相同；三个克隆在要求的版本；48 个结果文件和全部检查点都在；hf-mirror 和 PyPI 能访问；剩余空间 2.3 PB。没有第 9 节的情况。

## M1 录制模块、新回合、零样本环境、vc 包（2026-12-07 11:03 起）

### 录制模块（`code/vcrec/record_eval.py`）
- 照 `layout_eval` 的做法包一层：先原样执行 `layout_eval.main()` 做的事（`eicl.cf_colorspace_eval.patch_texture_colorspace()`，`layout_eval.install(--perturb none ...)`），再把 `libero_icl.common.make_env` 换一次：它调用 `layout_eval` 的 `make_env`，再替换返回的 env 的 `set_init_state`、`step`、`reset`、`close`（实例属性）。`run_task` 也包一层，结束后逐次核对。不改 `pb_code` 和 `layout_lib` 的任何文件。
- 每次试验一个文件 `data/rollouts/<模型>/<步>/<指令>/<suite>/task_XX/init_YY.npz`：
  - 俯视、腕部每帧画面：`obs[...][::-1, ::-1]`（256×256，已转正，`obs_to_images` 缩放之前），存 `vc.frames.unify_bytes(画面, "rollout")` 的 JPEG（质量 95，4:2:0，PIL 12.2.0）字节，一个相机一个缓冲区加偏移；
  - 第 0 帧是第 10 步空跑之后 `step` 返回的观测（策略看到的第一帧），第 i 帧是第 i 个策略动作之后的观测；
  - 7 维动作（帧 1..F−1 跟在动作 0..F−2 后面）、8 维状态（`common.obs_to_state`）、每帧 `sim.get_state().flatten()`、每次试验一份 `env.sim.model.get_xml()`（zlib 压缩）；
  - 每帧 `StepLabeler`（`eicl.libero_subtasks`，sha256 前 16 位 `10941fcfd45b02f0`）的目标谓词、抓取、隐含步骤，和画面同一个仿真状态；每次试验在第 0 帧新建 `StepLabeler` 并 `reset()`；
  - 元数据：成败、成功帧、模型、检查点、指令条件、发给策略的指令、任务指令、初始状态、`vc`/`pb_code`/`layout_eval` 版本、主机、GPU。
- 每格结束后写 `task_XX.rec.json`：逐次核对 `task_XX.json`（初始状态、成败；成功回合帧数 = `steps` + 2、成功帧 = `steps` + 1，失败回合帧数 = `steps` + 1；录下的谓词第一次全真就在成功帧、失败回合从不全真；env 只在成功帧报 `done`）。不通过就让这一格报错。
- 读的都是仿真器和返回值，不改仿真、策略和 numpy 的全局随机数。

**冒烟**（11:08，GPU 0、1，每格 2 次，写到 `data/rollouts_smoke/`，日志 `logs/smoke/`）：
- b32 第 29999 步 true，O2：2 次都成功，steps 171、181，和 `$PB` 的结果逐次相同；帧数 173、183（= steps + 2），成功帧 172、182（= steps + 1）。
- b36 第 29999 步 true，S2：2 次都失败，steps 220，和 `$PB` 相同；帧数 221（= steps + 1）。
- `rec.json` 核对全部通过；画面解码正常（`outputs/m1/smoke_frames.png`：俯视和腕部都已转正）。一次试验约 7.5 MB（每张 JPEG 约 21 KB）。

**运行用冻结的克隆**：录制代码打 tag `vc_rec_v1`（1c11c26），克隆到 `$VA/clones/vc_rec`，回合从克隆里的脚本跑（`VC_CODE` 指向克隆），之后在 `$VA/code` 里改代码不影响正在跑的回合，记下的代码版本都是 `vc_rec_v1`。

### 新回合（第 3.2 节）
- 11:10:59 启动（`logs/run_rollouts.log`）：`setsid nohup env CELLS="$(python3 clones/vc_rec/scripts/cells.py all)" bash clones/vc_rec/scripts/run_cells.sh`，336 格（测试 48 格、门槛 8 格、其余训练格按 LIBERO-10、Goal、Object、Spatial 的顺序），GPU 0–6 每卡 3 个进程（GPU 7 留给零样本环境），每格 50 次。参数照 `$PB/scripts/eval_cell.sh`：`--perturb none`、初始状态 0–49、seed 7、replan 5、`--exclude ""`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`、`MUJOCO_EGL_DEVICE_ID` = `CUDA_VISIBLE_DEVICES`，另加 `--video 0`。`code/scripts/eval_cell.sh`、`run_cells.sh` 是从 `$PB/scripts` 抄来改的（只 `cat` 读过，没有调用或 source），根目录和缓存都换成 `$VA` 下的。
- 第一格（b32 10000 true O2）的前 3 次（失败 280、成功 241、成功 211 步）和 `$PB` 逐次相同。
- 11:50 部分复现核对（`scripts/repro_check.py`，`outputs/m2/repro_check_partial.json`）：做完的 40 个测试格 2,000 次逐次相同，差 0 次。

### 零样本环境
- Python：用 `uv`（0.13.13，`pip install --target $VA/envs/tools/uv`）装 python-build-standalone 3.11.18 到 `$VA/envs/pythons`，建 venv `$VA/envs/vlm`。
  - `uv python install` 默认在 `~/.local/bin` 放了一个 `python3.11` 符号链接（11:14:19，指向 `$VA/envs/pythons`），这是 `$VA` 以外的写入；11:14:37 删掉了（只删这一个链接），之后 `env_vlm.sh` 设 `UV_PYTHON_INSTALL_BIN=0`。
- vLLM：PyPI 上 vllm 0.20 起依赖 torch 2.11+，而 torch 2.11 在 PyPI 上默认是 CUDA 13（依赖 `cuda-toolkit==13.0.2`），本机驱动 535 跑不了；vllm 0.19.1 依赖 torch 2.10.0，PyPI 的 torch 2.10.0 是 CUDA 12.8（`nvidia-cuda-runtime-cu12==12.8.90`）。所以用 vllm 0.19.1 + torch 2.10.0+cu128 + transformers 5.5.4（和 rewardgen 0.1.4.5 的钉版相同）。`torch.cuda` 在 8 张卡上可用，矩阵乘法正常。完整 `pip freeze` 见文末附录（`outputs/env/pip_freeze_vlm.txt`）。
- Robometer 另建环境 `$VA/envs/robometer`：它的 `pyproject.toml` 要求 Python 3.10、torch 2.8.0（cu128 索引）、unsloth、xformers 0.0.32.post2 等，和主环境冲突。装了 GitHub `robometer/robometer` 352d160（克隆到 `$VA/envs/src/robometer`）的 `[robometer]` 额外依赖：torch 2.8.0+cu128，transformers 5.17.0，unsloth 2026.12.3（`outputs/env/pip_freeze_robometer.txt`）。
- rewardgen（SOLE-R1 的推理接口）没有装：它的钉版（torch 2.10.0、transformers 5.5.4、vllm 0.19.1）和主环境相同，但还要 lerobot 0.6.1 等；SOLE-R1 只要它的提示词和组图方式，照 `Philip-MIT/rewardgen` 46179e8 的 `rewardgen/sole.py` 写进 `vc.prompts` 和 `scripts/run_vlm.py`，在主环境里用 vLLM 跑。

### 模型下载
- hf-mirror 的 `hf download` 只有约 4 MB/s（每个连接约 1 MB/s）；改用自写的分段并行下载 `code/scripts/dl_hf.py`（32 MB 一段，48 个线程，按镜像给的 `X-Linked-ETag` 核对 sha256），开始约 39 MB/s，几分钟后整体被限到 5–7 MB/s（再加 32 个连接只多 1 MB/s，是整体限速；B 也在同一出口下载）。
- 顺序：Qwen3-VL-8B-Instruct（0c351dd）、RoboReward-8B（3a185b4）、SOLE-R1-8B（4b322fb）、Robometer-4B（beef63b）、Qwen3-VL-4B-Instruct（Robometer 从它的 `base_model_id` 建底座再装检查点）、Qwen3.5-9B（c202236，最先砍）。每个文件的 sha256 写在 `models/<名字>.sha256`，下载记录 `models/<名字>.download.json`。不用、不写 token。

### vc 包（`code/vc/`，tag `vc_a_m1` = 4730ddd）
- `paths`、`tasks`（LIBERO 顺序从 `libero_suite_task_map.py` 读，不 import libero；任务指令取 HDF5 的 `problem_info.language_instruction`，40 个任务和 LIBERO 基准的 `task.language` 逐字相同）、`split`（第 3.1 节，hdf5/minhao/gxllll 的规则和 critic 的 `split_of`、`is_val` 相同，单元测试逐条对照 critic 特征库的划分）、`frames`、`sources`（四种来源的读取 + 帧缓存）、`labels`（子任务标签、文字、回合规则）、`episodes`（索引）、`queries`、`prompts`、`score`。B 的用法写在 `code/README.md`。
- **画面统一** `vc.frames.unify_bytes`：HDF5、Minhao 转 180°；gxllll、新回合不转；128 的用 PIL 双三次放大到 256；JPEG 质量 95、4:2:0（PIL 默认，显式写死）编码一次；读出时只解码。新回合存的就是这个函数的输出。
- **帧缓存** `data/frames/`：`scripts/cache_frames.py` 把第一阶段查询文件用到的全部帧（5,421 条回合、262,346 帧，4.1 GB，11:37，24 s）的统一 JPEG 存下来，`vc.sources.read_jpeg` 先读缓存。缓存用策略环境的 PIL 12.2.0 生成（和新回合相同），A、B 读到的字节完全相同。
- **索引** `data/episodes.jsonl`（第一阶段 16,700 行，sha256 `d5464eca…`）：hdf5 6,500（train 5,040、val 630、test_seen 630、test_unseen 200），gxllll 1,200（605、217、226、152），minhao 续写 9,000（5,760、720、720、1,800）。HDF5 帧号 = 标签步号 − 1（第 1.4 节）；27 条 `success` 为假（S2 的 demo 21、45 在内）。gxllll 按指令字符串对应任务（只在 LIBERO-40 里，LIBERO-90 有重复指令）。Minhao 续写 = `history_<t>` 的 t 帧 + 续写帧。
- **子任务文字**：106 个名字按固定规则生成（`vc.labels.subtask_text`：`grasp X` → "the robot has grasped the X"，`in/on X Y` → "the X is in/on …"，区域和固定件用对照表，`open/close/turnon/turnoff` → "… is open / closed / turned on / turned off"；同一任务里同类物体有多个时才加编号，如 "the black bowl 1 is on the black bowl 2"）。对照表进报告。示范之间子任务顺序不一致的任务正好 8 个（单元测试核对）。
- **查询**（第 3.4 节，`scripts/make_queries.py`，11:35）：

  | 文件 | 查询 | 回合 | 正例 |
  |---|---|---|---|
  | demo_gx_val_done | 14,006 | 397 | 575 |
  | demo_gx_val_sub | 45,397 | 630 | 15,102 |
  | demo_gx_test_seen_done | 14,351 | 402 | 565 |
  | demo_gx_test_seen_sub | 45,950 | 630 | 15,121 |
  | demo_gx_test_unseen_done | 9,370 | 350（198 + 152） | 620 |
  | demo_gx_test_unseen_sub | 10,734 | 200 | 3,434 |
  | demo_gx_test_unseen_gvl | 198 | 198 | — |
  | branch_val_done | 1,440 | 720 | 301 |
  | branch_test_seen_done | 1,440 | 720 | 297 |
  | branch_test_unseen_done | 3,600 | 1,800 | 812 |

  重新生成一次，10 个文件的 sha256 不变。
- **事先定下的规则**（`outputs/m1/decisions.json`，也写进了 `DONE_STAGE1.json`）：
  - `demo_gx` 的 `done` 在 val、test_seen 上只做有 gxllll 失败的 36 个任务的示范（AUC 只用这些，和 critic 相同），`sub` 做全部 126 个任务的示范（边界 F1 用全部示范）；
  - 读出时，回合最后一个时间点单独满足阈值也算（后面没有时间点了；新回合成功时最后一帧就是成功帧，不这样规定最后一个子任务永远检不出来）；
  - `rollout` 的 `sub` 时间点照示范，每 5 帧加最后一帧；
  - θ_done 用同一集合 val 的最后一帧分数按平衡准确率选；bootstrap 的层是任务，簇是（任务，初始状态）/ 回合 / 分叉点；
  - 奖励模型的输入：RoboReward 用 `done` 查询的俯视帧做 1 fps 视频（不用腕部，它是单视角视频模型），取 "ANSWER:" 之后 1–5 的期望；SOLE-R1 用 rewardgen 的系统提示和"第一帧 / 当前帧"的单视角模板，图是查询的第一帧和最后一帧俯视画面拼成的合成图，取 `<answer>` 的百分数；Robometer 用查询的俯视帧做轨迹，取最后一帧的成功概率，最后一帧的进度另算 ρ；
  - 缩小子集的规则 `vc.queries.subset`：估计超过 8 卡 2 小时的方法，val 和 test_seen 只做每个任务里按回合编号 sha256 排序的前 ⌈f·n⌉ 条，f 取 1、1/2、1/3、1/4 里能放下的最大值；test_unseen（`done` 和 `sub`）都不缩。每个方法的 f 用它在 val 上测的吞吐和最终查询数算，在它第一次跑测试之前写进 PROGRESS。
- **提示词**（`vc/prompts.py`，sha256 `1542ad41…`）：只在 val 上试过（下面的吞吐测试），没有改动。
- **单元测试**（`tests/`，策略环境，`python -m pytest -p no:cacheprovider tests/`）：32 项全部通过（`outputs/m1/pytest_vc_a_m1.log`）。包括：留出任务和 test 角色的回合不在 train 里（另逐条对照 critic 特征库的划分，16,700 条）；查询文件里只有自己角色的回合；子任务结束帧在回合以内；`done` 标签和成功帧一致；查询里的指令是任务自己的指令；帧和参照的取法；子集规则嵌套、不缩 unseen；`vc.score` 在合成数据上的 AUC、边界、F1、进度、θ_done 和手算相同；critic 的逐回合输出重算出 `metrics.json` 的数（下一条）。
- **critic 的逐回合输出**（`scripts/critic_demo_gx.py`）：从 `$CR/outputs/eval/curves/<方法>.json` 重算 critic 原来的测试集（200 条示范 + 152 条失败，它自己的标签），6 个方法的 unseen AUC（最终进度）和 F1@10 和 `metrics.json` 逐位相同：critic 0.7098 / 0.4123，critic_s2k 0.7595 / 0.5236，value_dgac 0.8784 / 0.4203，progress_reg 0.8580 / 0.5525，siglip_cos 0.7394 / 0.4275，t/T 0.5 / 0.9175；成功概率头 critic 0.99951、value_dgac 0.99490 也相同（`outputs/m1/critic_recompute_check.json`）。换成 198 + 152 条和我们的标签：critic AUC_end 0.711，F1@10 0.412。成功概率头在每个 `done` 时间点用 critic 的代码和特征库重算（`--head`，GPU 7），最后一帧和存下的值最多差 0.0025；unseen AUC_end 0.9995、AUC_first 0.579（critic 记的是 0.583，200 条示范）。

### 零样本冒烟和吞吐（val，GPU 7，12:30–12:50）
- Qwen3-VL-8B-Instruct 下载完（12:29，16 个文件，sha256 和镜像的 LFS etag 相同，`models/Qwen3-VL-8B-Instruct.sha256`）。vLLM 0.19.1 在驱动 535 上正常（torch.compile、CUDA graph 都能用），模型 16.97 GiB，KV 缓存 61 GiB。
- 只答模式：demo_gx_val_done 1,500 条 9.9 条/秒，demo_gx_val_sub 1,500 条 18.4 条/秒，branch_val_done 1,440 条 27.5 条/秒（单卡）；首个 token 是 No/Yes/no/yes，没有读不出的。
- 推理模式：demo_gx_val_done 600 条 5.4 条/秒，demo_gx_val_sub 600 条 7.4 条/秒（平均约 1,000 个字符）。格式出错：done 10/600（8 条没有 `<answer>`，2 条截断），sub 23/600（没有 `<answer>`，多是直接写 "No."）。
- GVL：8 条临时的 val 查询（`outputs/m1/gvl_val_smoke.jsonl`，不是正式查询文件）16 帧都能读出。
- 估计（8 卡）：只答模式跑完全部 val 和测试查询约 1 小时，不缩；推理模式约 2.2 小时，按规则要缩，f 在第二阶段用最终查询数算。

### 第一阶段交付（12:55）
- tag `vc_a_m1`（4730ddd），`$VA/DONE_STAGE1.json`：提交号、10 个查询文件和 sha256、`episodes.jsonl` 的 sha256（`d5464eca…`，16,700 行）、`vc/prompts.py` 的 sha256、回合数、帧缓存、事先定下的规则、吞吐、单元测试和 critic 重算的结果。
- 12:55 起 GPU 7 跑 `zs_qwen3vl8b` 的第一阶段 val 查询（`logs/m3/zs_qwen3vl8b_val_stage1.log`）。

## M3 基线和零样本（第一部分：和 M1、M2 同时，2026-12-07 12:55 – 15:19）

### critic 和基线在 `demo_gx` 上（13:05）
- `scripts/critic_demo_gx.py`：把 critic 存下的逐回合输出换成 vc 的预测格式（`predictions/<方法>/demo_gx_<角色>_done.jsonl`：第 t 帧的分数 = 它最终进度读出的 p[t]；`_episodes.jsonl`：它自己的边界和 sub 时间点上的进度）；成功概率头 `critic@head`、`value_dgac@head` 在每个 `done` 时间点重算。6 个方法：critic、critic_s2k、value_dgac、progress_reg、siglip_cos、t/T。读出参数是 critic 自己在示范 val（demo 40–44）上标定的，就是同一集合的 val（第 3.6 节）。
- `scripts/score_all.py`（`vc.score`）的 demo_gx 结果和 critic 的 `metrics.json` 对得上：critic test_seen AUC_end 0.968（176 条示范 + 226 条失败；critic 是 180 + 226）、F1@10 0.896（critic 0.906，差在真值换成了第 e−1 帧）；test_unseen AUC_end 0.711、F1@10 0.412。成功概率头 test_unseen AUC_end 0.9995、AUC_first 0.579（来源线索的那个数）。

### 零样本 val（第一阶段的查询，GPU 7，回合同时在 GPU 0–6 上跑）
- `zs_qwen3vl8b`（12:55–13:48，60,843 条，平均 19.2 条/秒）：demo_gx val AUC_end 0.708、AUC_first 0.517、F1@10 0.336（θ_sub 0.997）、ρ 0.696；branch val AUC_end 0.291（成功续写的分数反而更低；看过样例图，画面和标签都对，Minhao 的渲染器机械臂是绿色和蓝色）。这些是 val，只用来定阈值和选方法。
- RoboReward-8B 下载完（13:35，19 个文件，sha256 全部和 etag 相同；最后几段很慢，`dl_hf.py` 改成一段超过 900 s 就重下，镜像 API 返回 429 时等待重试）。冒烟：demo_gx val 400 条全部读出 "ANSWER: k"，11.5 条/秒。
- 13:50 起 GPU 7：`zs_roboreward` 的 demo_gx、branch val，然后 `zs_qwen3vl8b_cot` 的 val（按 f = 1/2 的子集；第二阶段用最终查询数核对 f）。
- 14:25 演练（不写正式文件）：用已经跑完的 214 格在 `.cache/tmp` 下另建一份索引和 `rollout` 查询，用带噪声的标签当假预测跑完整的 `vc.score`（θ 选择、bootstrap、每个留出任务、抓错物体、初始状态先验），流程通顺。留出任务 2,400 条回合、619 次成功（和第 1.3 节相同），1,781 次失败里 883 次结束时别的物体在目标区域（和第 1.3 节相同）。演练目录已删。

## M2 新回合和查询文件（2026-12-07 15:19 – 15:30）

- 336 格在 15:19:38 全部跑完（11:10:59 起，4 小时 9 分钟），每格 `rec.json` 的逐次核对都通过；`data/rollouts` 共 16,800 个试验文件。
- `scripts/stage2.sh`：
  - **复现核对**（`outputs/m2/repro_check.json`）：48 个留出格子 2,400 次逐次比成败和步数，不一致 0 次；成功 619 次，和第 1.3 节相同；8 个门槛格子 400 次也全部相同。结束时别的物体在目标区域的失败 883 次（1,781 次失败里），和第 1.3 节相同。b0 第 29999 步的 4 个格子原来在 xl5lq 上用 relayout 代码跑，这次和它们也逐次相同。
  - **回合的子任务标签**（`scripts/build_rollouts.py`，`vc.labels.rollout_subtasks`）：从录下的 `StepLabeler` 输出算，“抓 X”= 第一段抓取开始的那一帧，其余照 eicl，隐含步骤用任务 HDF5 标签的 `canonical_implicit`。
  - **抓取规则的核对**（`outputs/m2/grasp_rule_check.json`）：train 角色成功回合里只抓了一段的 8,105 个抓取子任务，和 eicl 原规则全部相差不超过 5 帧（100%，要求 ≥ 95%）；抓了不止一段的 623 个，差的中位数 0 帧、平均 26.0 帧、90% 分位 78.8 帧，431 个不超过 5 帧。
  - 改了一处：`.layout.json` 记的是套件固定的谓词（Object 场景“进篮子”，有盘子的场景里碗“在盘子上”），只在 LIBERO-Spatial、LIBERO-Object 上就是任务自己的目标区域。第一次跑单元测试时，libero_goal 的 3 个任务（目标不是盘子）的成功回合在这里对不上，所以“别的物体在目标区域”只给这两个套件，其余是空值（只在 `rollout` unseen 上用，留出任务都在这两个套件里）。
  - **索引**：`data/episodes.jsonl` 33,500 行，前 16,700 行和第一阶段逐字节相同（sha256 `d5464eca…`），后面追加 16,800 条新回合。

  | 角色 | 回合 | 成功 | 失败 | 别的物体在目标区域的失败 |
  |---|---|---|---|---|
  | train | 11,520 | 8,125 | 3,395 | 167 |
  | val | 1,440 | 1,003 | 437 | 18 |
  | test_seen | 1,440 | 1,002 | 438 | 17 |
  | test_unseen | 2,400 | 619 | 1,781 | 883 |

  train 角色的失败 3,395 次，多于第 9 节的 1,000 次。
  - **`rollout` 查询**：val done 33,415 条（1,440 回合，正例 1,003）、sub 44,706 条（360 回合）；test_seen done 33,391（1,440）、sub 44,853（360）；test_unseen done 58,010（2,400，正例 619）、sub 67,086（800 回合：S1 100 成功 + 100 失败，S2 53 + 147，O1 100 + 100，O2 100 + 100）、gvl 2,400。参照示范的帧加进了帧缓存（40 条，原来就在）。
  - 单元测试 37 项全部通过（`outputs/m2/pytest_stage2.log`），新加的 `tests/test_rollouts.py`：336 格都核对过、代码版本对；成功回合帧数 = steps + 2、成功帧 = steps + 1，Spatial/Object 成功回合的 `.layout.json` `first_step` + 1 = 成功帧（逐条），最后一个子任务的结束帧 = 成功帧；失败回合帧数 = steps + 1；角色和指令。
- **子集规则的 f**（`outputs/m3/estimate_*.json`，在任何方法跑测试之前）：`zs_qwen3vl8b` 全部跑完估计 1.15 小时，f = 1；`zs_qwen3vl8b_cot` 估计 2.39 小时，f = 1/2（1.65 小时）。其余方法测完 val 吞吐、跑测试之前再算。
- tag `vc_a_m2`（452d269），`$VA/DONE_DATA.json`：提交号、17 个查询文件和 sha256（第一阶段的 10 个不变）、`episodes.jsonl` 的 sha256、`vc/prompts.py` 的 sha256（和 `vc_a_m1` 相同）、复现核对、抓取规则核对、每个集合每个角色的回合数和成败数、事先定下的规则和 f。

## M3 基线和零样本（续，2026-12-07 15:26 – 21:27）

### critic 和基线在 `rollout` 上（15:30–16:35，`scripts/critic_rollout.py`）
- SigLIP 特征（15:26–16:06，8 卡 × 2 进程，`data/critic_feats/`，5,280 条 val/test 回合的每一帧，5.2 GB）：vc 画面（256、正向、JPEG q95）转回 180°、2×2 平均到 128，用 critic 的 `crit.siglip.SiglipEncoder`（pi05_base 的 SigLIP，参数从 `$CR/.cache/siglip_pi05_base.npz` 只读）。
- 特征校正：`$CR/outputs/models/translators/feat_align.npz` 只有 `gx_*`（gxllll 统一后 → 记录帧）和 `mh_*`（Minhao → 本机渲染）两组，没有本机渲染 → 记录帧的那组（`feat_align.json` 里只记了它的岭系数），按任务书不校正。
- 核对（`outputs/m3/critic_render_check.json`，20 个随机仿真状态，用录下的扁平状态和 XML 以 linear 纹理重渲染）：256 渲染 2×2 平均到 128 和直接渲染 128 的 SigLIP 余弦，俯视平均 0.990（最小 0.986），腕部 0.989（最小 0.963）；录下的 vc 画面（含 JPEG）转换后和直接渲染 128 比，俯视 0.989、腕部 0.988。重渲染的 256 画面和录下的画面平均像素差 1.2（0–255），说明录下的状态和 XML 能原样重渲染。作为参照，critic 记过本机 linear 渲染和 HDF5 记录帧同一状态的余弦是 0.996 / 0.997。
- 读出：每个方法从 `crit.evaluate` 的 `candidates` 里按 `rollout` val sub 子集（360 条）的合并 F1@10 选：critic handover（θ 0.952，门限 abs 23.0，val F1@10 0.648）、critic_s2k handover（0.026，abs 8.99）、value_dgac rel 0.85、progress_reg frac 0.95、siglip_cos abs 0.972、t/T 按参照示范的相对时间。`done` 分数取读出的 p[t]；critic、value_dgac 另有成功概率头 `@head`。
- `rollout` val 的 AUC_end：critic 最终进度 0.490、成功概率头 0.799，所以第 6 节用 **critic（成功概率头）**，最终进度那种也列出来。

### 零样本测试
- `zs_qwen3vl8b`：15:28 `rollout` val（8 卡，和 critic 特征同时跑）；val 正常（全部读出）以后 15:56–16:41 跑全部 10 个测试查询文件一次（288,785 条，2,694 s，worker 全部退出码 0，全部读出）。
- 16:41 起 `scripts/m3_chain.sh` 依次跑：RoboReward（`rollout` val → 测试）、Qwen3-VL-8B 推理模式（`rollout` val → 测试，f = 1/2）、SOLE-R1（val 2,000 条测吞吐 → 算 f → val → 测试）、Robometer（val → 算 f → 测试）、GVL（只有测试的 gvl 查询）、Qwen3.5-9B（测吞吐 → 算 f → val → 测试）。每个方法 val 里读不出的比例超过 30% 就不跑测试（当 bug 查）。
- Qwen3.5-9B 的对话模板默认在回答前开一个 `<think>` 块，只答模式要第一个 token 就是答案，所以给它的模板传 `enable_thinking=False`（模板自己的开关，生成 `<think>\n\n</think>\n\n`），提示词本身不变（`code/scripts/run_vlm.py` ec60bde，在它跑任何查询之前改的）。
- `zs_roboreward`：16:41 `rollout` val（读不出 0%），按 val 吞吐（16.3 条/秒/卡，`rate_from_logs`）估计全部 0.44 小时，f = 1（`outputs/m3/estimate_zs_roboreward.json` 16:47:31 写出，早于它的测试）；16:47–17:03 跑全部 6 个测试 `done` 文件一次。
- 17:03 起 `zs_qwen3vl8b_cot`：`rollout` val（f = 1/2）。
- Robometer 环境：17:10 前用 CPU 冒烟时发现 transformers 5.17.0 会 import torchao 0.18.0，而它要更新的 torch（`ScalingType`），import 失败；改钉 transformers 4.57.3、torchao 0.13.0（都在 unsloth 2026.12.3 的允许范围内），之后 CPU 上能装载 Robometer-4B（RBM，4.45B 参数，`use_unsloth` 关掉，底座从本地 `models/Qwen3-VL-4B-Instruct` 读）并给出逐帧进度和成功概率（val 两条：成功示范最后一帧成功概率 0.46、进度 0.80；gxllll 失败 0.06、0.39）。
- `zs_qwen3vl8b_cot`：17:03–17:16 `rollout` val（f = 1/2），读不出 3.6%；17:16 起跑全部 10 个测试文件一次（test_seen 按 f = 1/2）。
- `zs_qwen3vl8b_cot` 测试：17:16–18:19（3,790 s，退出码都是 0）。读不出（没有 `<answer>` 或截断，记 0.5）的比例：done 文件 0.4%–2.0%，sub 文件 3.6%–4.9%（每个文件的数在报告第 3 节）。
- 18:19 起 SOLE-R1：先在 2,000 条 demo_gx val 上测吞吐。
- `zs_sole`：吞吐 13.97 条/秒（8 卡，`logs/m3/zs_sole_speed.log`；单卡 9.75 条/秒，`rate_from_logs`），估计全部 0.69 小时，f = 1（`outputs/m3/estimate_zs_sole.json` 18:22:05，早于它的 val 和测试）。18:22–18:31 val（demo_gx、branch、rollout，48,861 条，全部读出），18:31–18:53 全部 6 个测试 `done` 文件一次（120,162 条，全部读出，退出码都是 0）。val 的 AUC_end：demo_gx 0.716，rollout 0.747，branch 0.655。19:19 打分（`outputs/metrics/zs_sole.json`）。
- **Robometer 第一次运行失败**（18:53–19:00，`logs/m3/chain.log`）：8 个 worker 都在第一批退出（`stack expects each tensor to be equal size, but got [2, 10] at entry 0 and [6, 10] at entry 1`）。RBM 把一个批次里每条轨迹的逐帧头输出 `torch.stack` 在一起（`robometer/models/rbm.py` 的 `_apply_heads_to_hidden_states`），`done` 查询的帧数从 2 到 8 不等，混在一批里就崩。val 和测试都是零条预测。`m3_chain.sh` 的门槛只看“读不出的比例”，零条预测算成 0%，所以没有拦住，按空吞吐算出的 f = 1 也没有依据。
- `zs_gvl`：19:00–19:04 跑测试的两个 gvl 文件一次（demo_gx 198 条、rollout 2,400 条，全部读出，`outputs/predictions/zs_gvl/run_20261207_190435.meta.json`），19:19 打分。按第 3.6 节没有 val。
- **Qwen3.5-9B 吞吐测试失败**（19:04–19:07）：vLLM 0.19.1 给它的 gated delta net 层运行时编译 FlashInfer 的 GDN prefill 核，用的是系统 nvcc 11.8（`/usr/local/cuda`），不认 `-std=c++20`，引擎退出（`EngineDeadError`）；`m3_chain.sh` 记成“跳过”。没有写出任何预测。
- 修法（19:24，d598770，两个方法都还没有任何分数）：
  - `run_robometer.py` 按轨迹帧数分批（同一批里帧数相同；单帧仍重复成两帧），单条轨迹的输入和读出不变；
  - `run_vlm.py` 给 Qwen3.5-9B 传 vLLM 自己的开关 `gdn_prefill_backend="triton"`（vLLM 自带的 Triton/FLA 实现，不用 JIT 编译），其余方法的设置不变；
  - 冒烟（19:19–19:23，GPU 0、1，`--limit 200`，写到 `predictions/_runs/*_smoke2/`）：Robometer demo_gx val 200 条 + rollout val 200 条全部有分数（单卡约 9 条/秒）；Qwen3.5-9B demo_gx val done 200 条 + sub 200 条全部读出（首个 token 是 no/yes）。
  - 失败运行的文件原样移到 `predictions/_runs/zs_robometer_failed_20261207_1853/`（含按空吞吐写的 `estimate_zs_robometer.json`）和 `_runs/zs_qwen35_9b_speed_failed_20261207_1904/`，留作记录。
- 19:25 起 `scripts/m3_chain2.sh`（`logs/m3/chain2.log`）：Robometer val → 按 val 吞吐算 f → 测试 → 打分；Qwen3.5-9B 吞吐 → 算 f → val → 测试 → 打分。门槛改严：最新一次运行的 worker 退出码全是 0、val 查询全部有分数、读不出不超过 30%，否则不跑测试。
- 19:34 停了一次 chain2：8 个 Robometer worker 同时跑时每卡只有约 2.5 条/秒（单卡冒烟时 9.8 条/秒），机器负载 300（180 核）。每个 worker 的 torch 默认每核一个线程，8 个进程互相抢 CPU（帧转换和处理器都在 CPU 上）。`run_robometer.py` 改成每个 worker 16 个线程（`torch.set_num_threads`、`OMP_NUM_THREADS`，3c5dbcb），输入和读出不变；重启后 val 从已写的分片续跑，每卡 11 条/秒，负载 15。
- `zs_robometer` val（19:34–19:46，`predictions/zs_robometer/run_20261207_194558.meta.json`）：demo_gx 14,006、branch 1,440、rollout 33,415 条全部有分数，worker 退出码都是 0，门槛通过。按 val 吞吐（单卡 10.97 条/秒）估计全部 0.62 小时，f = 1（`outputs/m3/estimate_zs_robometer.json` 19:45:58，早于它的测试）。19:46 起跑全部 6 个测试 `done` 文件一次。
- **奖励模型的训练数据里有没有 LIBERO**（19:50，`scripts/reward_model_data.py` → `outputs/m3/reward_model_data.json`，读 hf-mirror 的数据集 API、本地模型卡、Robometer 代码里的训练集列表、SOLE-R1 的两个代码仓库，不下载数据）：
  - RoboReward-8B：数据集 `teetone/RoboReward`（469b9af）54,140 个文件（54,135 个 mp4），文件名里没有 LIBERO；说明写的是 Open X-Embodiment 和 RoboArena 的真实机器人回合加造出来的负例。没有 LIBERO。
  - SOLE-R1-8B：模型卡列的是机器人进度样本加 SSR-CoT、SpatialVLM 等通用推理数据；`Philip-MIT/sole_training_data`（ca5c72f）2.16 TB、3,759 个 arrow 分片，文件名里没有 LIBERO；`sole-r1-model`（1c4f3f8）和 `rewardgen`（46179e8）里没有文件提到 LIBERO，示例视频都是 robosuite。分片内容没有逐条查，不能完全排除。
  - Robometer-4B：检查点 `config.yaml` 的训练集是 `rbm-1m-id`，robometer 352d160 的 `DATASET_MAP` 里它的 57 个来源有 7 个是 LIBERO（libero256 的 10 / object / spatial / goal 示范，LIBERO 10 / object / spatial 的失败回合）。有 LIBERO，没见过的任务上的数标“可能见过”。
- `zs_robometer` 测试（19:46–20:12，`predictions/zs_robometer/run_20261207_201200.meta.json`，1,559 s）：6 个 `done` 文件 120,162 条全部有分数（状态都是 ok，没有 NaN），worker 退出码都是 0。20:12 起后台打分（`logs/m3/score_zs_robometer.log`），同时 chain2 开始 Qwen3.5-9B 的吞吐测试。
- `zs_robometer` val 的 AUC_end（只看 val）：rollout 0.937，demo_gx 0.881，branch 0.801；进度头 ρ（成功回合）rollout 0.933、demo_gx 0.906（`outputs/metrics/zs_robometer.json`、`zs_robometer@progress.json`）。它的训练数据含 LIBERO，unseen 的数标“可能见过”；按第 6 节的规则（零样本方法里 `rollout` val 的 AUC_end 最高的那个）它也参加问题 1 的选择，报告里写明标记。
- `zs_qwen35_9b` 吞吐（20:12–20:14，8 卡，`--limit 1600`，`predictions/_runs/zs_qwen35_9b_speed/`）：demo_gx val done 1,600 条、sub 1,600 条全部读出；单卡 done 7.43 条/秒、sub 13.52 条/秒，估计全部 1.54 小时，f = 1（`outputs/m3/estimate_zs_qwen35_9b.json` 20:14:20，早于它的 val 和测试）。20:14 起跑 val（5 个文件）。
- `zs_qwen35_9b` val（20:14–20:38，`predictions/zs_qwen35_9b/run_20261207_203826.meta.json`）：5 个文件 138,964 条，读不出 1 条（rollout val done 的一条首个 token 不是 yes/no，按规则记 0.5），worker 退出码都是 0，门槛通过；20:38 起跑全部 10 个测试文件一次（f = 1）。
- `zs_qwen35_9b` 测试（20:38–21:26，`predictions/zs_qwen35_9b/run_20261207_212644.meta.json`，2,892 s）：10 个文件 288,785 条全部读出，worker 退出码都是 0；21:27 打分。chain2 21:27 结束（`logs/m3/chain2.log`）。

**M3 小结**：第 4.3 节的 6 个基线（critic 两种读法、critic_s2k、value_dgac 两种读法、progress_reg、siglip_cos、t/T）和第 4.4 节的 7 个零样本方法（`zs_qwen3vl8b`、`zs_qwen3vl8b_cot`、`zs_gvl`、`zs_roboreward`、`zs_sole`、`zs_robometer`（另有进度头 `zs_robometer@progress`）、`zs_qwen35_9b`）都先跑了 val、再把测试查询各跑一次（GVL 按第 3.6 节没有 val）；`outputs/metrics/` 有 16 个文件。每个零样本方法测试前写好的 f：`zs_qwen3vl8b_cot` 1/2，其余 1。

## M4 报告和 DONE_A（2026-12-07 21:27 – 21:45）

- **最终版本**：tag `vc_a_m4`（4b8475d），写在 `DONE_A.json` 里。`vc/` 和 `scripts/score_all.py` 和 `vc_a_m2` 逐字节相同（`git diff vc_a_m2 vc_a_m4 -- vc/ scripts/score_all.py` 为空），所以 B 在 `vc_a_m2` 上算的分数不会变；`vc_a_m4` 比 `vc_a_m2` 多的是 M3 的运行修正（Robometer、Qwen3.5-9B）、报告生成和 `DONE_A.json` 的写法。先打的 `vc_a_m3`（68a2ed2，21:30 跑过一遍 `m4_final.sh`）之后改了报告里两处措辞（子任务名字数写成不同名字的个数 106，表有 113 行；“前两条是崩溃”），所以 21:42 在 `vc_a_m4` 上整套重跑一遍，`vc_a_m3` 不再用。
- `scripts/m4_final.sh vc_a_m4`（21:42–21:44，`logs/m4_final.log`；先检查 HEAD 正好是这个 tag、工作区干净）：
  - 单元测试：`pytest tests/` 37 项全部通过（`outputs/m4/pytest_vc_a_m4.log`）；
  - 16 个方法的指标在 `vc_a_m4` 上从已存的预测重算（不重跑模型），`outputs/metrics/*.json` 的 `vc_version` 都是 `vc_a_m4`；和重算前的文件比（备份在 `.cache/tmp/metrics_pre_m4/`），除 `vc_version` 外 16 个文件逐项相同；
  - `scripts/make_report_a.py` → `outputs/report/REPORT_A.md`（67 KB）、`REPORT_A_inline.md`（两张图以 base64 内嵌）、`numbers_a.json`，图在 `outputs/report/figures/`（`sources.png`、`roc_rollout_unseen.png`）；
  - `scripts/write_done_a.py --tag vc_a_m4` → `$VA/DONE_A.json`（21:43:54）：16 个方法（8 个基线读法、8 个零样本，含 `zs_robometer@progress`）各自的 metrics 路径和 sha256、预测目录、子集比例 f，打分版本 `vc_a_m4`（提交 4b8475d，`vc_package_identical_to_vc_a_m2: true`），报告路径和生成报告的版本（`vc_a_m4`）。
- 报告内容（第 7 节 A）：新回合的格子表、复现核对、每个集合每个角色的成败数、抓错物体的数量、抓取规则的核对（第 1 节）；画面统一和不同来源的样例图、106 个子任务名字的对照表（113 行：同一名字在有同类物体的任务里文字带编号）、子任务顺序不一致的 8 个任务（第 2 节）；全部方法在三个集合 × val / test_seen / test_unseen 上的指标表和每个留出任务的表、GVL、推理模式等读不出的比例（第 3 节）；奖励模型的训练数据里有没有 LIBERO（第 4 节）；第 6 节里只用到 A 的方法的比较（第 5 节）；ROC（第 6 节）；局限（第 7 节）；运行中修过的问题（第 8 节）。
- 主要的数（`outputs/metrics/`，`rollout` test_unseen 的 AUC_end，[95% 区间]）：Robometer-4B 0.883 [0.869, 0.897]（训练数据含 LIBERO，标“可能见过”），Qwen3.5-9B 只答 0.808 [0.787, 0.829]，SigLIP 余弦 0.793 [0.778, 0.809]，SOLE-R1-8B 0.776 [0.755, 0.797]，Qwen3-VL-8B 只答 0.702 [0.678, 0.726]，推理 0.664 [0.641, 0.687]，RoboReward-8B 0.583 [0.554, 0.611]，critic 成功概率头 0.556 [0.533, 0.579]、最终进度 0.536 [0.512, 0.559]，DGAC 价值 0.549 / 0.543，critic_s2k 0.582，进度回归 0.357，t/T 0.500。
  - 第 6 节问题 1 的选法（报告第 5 节，`numbers_a.json` 的 `comparisons`）：critic 用成功概率头（`rollout` val 0.799 > 最终进度 0.490）；零样本里 `rollout` val AUC_end 最高的是 Robometer-4B（0.937），它比 critic 在 `rollout` unseen 上高 0.327 [0.298, 0.354]（高于），在 `demo_gx` unseen 上低 0.213 [0.168, 0.258]（低于）。补充一行（不属于第 6 节的规则）：去掉训练数据含 LIBERO 的方法后选出的是 Qwen3.5-9B（val 0.873），`rollout` unseen 高 0.252 [0.221, 0.281]，`demo_gx` unseen 低 0.235 [0.192, 0.283]。F1@10：有 `sub` 的零样本方法里 `demo_gx` val 最高的是 Qwen3-VL-8B 只答（0.336），比 critic 的边界读出在 `demo_gx` unseen 上低 0.166 [0.114, 0.216]，在 `rollout` unseen 上高 0.050 [0.018, 0.083]（差 0.05001，按规则是“高于”）。
  - 这些是 A 这边的比较；第 0 节 6 个问题的正式回答在 B 的合并报告里。
- 第 9 节：`$VC` 下 A 244 GB、B 122 GB（21:38 `du`），没有超过 1.5 TB；运行中没有往 `$VA` 以外写文件（19:10 以后 `~/.cache`、`~/.triton`、`~/.nv`、`~/.config`、`/tmp` 下没有新文件，`~/.local` 下只有 kiro-cli 自己的会话文件）。

## 验收（第 8 节 A）

| 里程碑 | 验收项 | 证据 |
|---|---|---|
| M0 | 主机名、8 卡空闲、渲染自检、三个克隆的版本、48 个结果文件和检查点、网络、剩余空间 | M0 一节；`logs/m0/`，`outputs/m0/render_check.json`（8 卡 `top_sum` 17989059、`wrist_sum` 18617173） |
| M1 | 录制模块和冒烟；全部格子在后台启动；零样本环境、Qwen3-VL-8B 下载、两种模式在 val 上测吞吐；`vc` 包；`demo_gx`、`branch` 查询文件；单元测试；tag `vc_a_m1`；`DONE_STAGE1.json` | M1 一节；`outputs/m1/pytest_vc_a_m1.log`（32 passed），`outputs/m1/critic_recompute_check.json`，`DONE_STAGE1.json` |
| M2 | 复现核对；回合的子任务标签；抓取规则核对 ≥ 95%；`rollout` 查询文件；tag `vc_a_m2`；`DONE_DATA.json` | M2 一节；`outputs/m2/repro_check.json`（2,400 次不一致 0 次），`outputs/m2/grasp_rule_check.json`（8,105 / 8,105），`outputs/m2/pytest_stage2.log`（37 passed），`DONE_DATA.json` |
| M3 | 第 4.3、4.4 节的方法先跑 val、再把测试查询各跑一次；`metrics/` 齐全 | M3 两节；`outputs/predictions/<方法>/run_*.meta.json`（每个零样本方法的 val 运行（有的分第一阶段的 `demo_gx`、`branch` 和第二阶段的 `rollout` 两次）都在它唯一一次测试运行之前，测试文件全部有分数；GVL 没有 val），`outputs/m3/estimate_*.json`（f 都在测试之前写出），`outputs/metrics/` 16 个文件 |
| M4 | `REPORT_A.md`、`REPORT_A_inline.md`、`DONE_A.json` | 本节；`outputs/report/`，`DONE_A.json` |

## 附录：零样本环境的 pip freeze

两份都在 2026-12-07 19:55 用 `uv pip freeze` 重新导出过，和 `outputs/env/` 下的文件逐行相同。

### `envs/vlm`（Python 3.11.18；vLLM 0.19.1、torch 2.10.0（PyPI 的 CUDA 12.8 版）、transformers 5.5.4；`outputs/env/pip_freeze_vlm.txt`）

```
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
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.1
lark==1.2.2
llguidance==1.3.0
llvmlite==0.44.0
lm-format-enforcer==0.11.3
loguru==0.8.0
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
tiktoken==0.14.0
tokenizers==0.22.2
torch==2.10.0
torch-c-dlpack-ext==0.1.5
torchaudio==2.10.0
torchvision==0.25.0
tqdm==4.70.1
transformers==5.5.4
triton==3.6.0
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
xgrammar==0.2.9
yarl==1.25.1
```

### `envs/robometer`（Python 3.10.22；torch 2.8.0+cu128、transformers 4.57.3、torchao 0.13.0、robometer 352d160；`outputs/env/pip_freeze_robometer.txt`）

```
absl-py==2.5.1
accelerate==1.15.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.6
annotated-types==0.8.0
antlr4-python3-runtime==4.9.3
anyio==4.16.0
array-record==0.8.1
asttokens==3.0.2
astunparse==1.6.3
async-timeout==5.0.1
attrs==26.1.0
av==17.1.0
bitsandbytes==0.50.2
bokeh==3.9.2
brotli==1.2.1
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
codetiming==1.4.0
contourpy==1.3.2
cryptography==51.0.1
cut-cross-entropy==25.1.1
cycler==0.12.1
datasets==4.1.1
decorator==5.3.2
decord==0.6.0
diffusers==0.41.0
dill==0.4.0
dm-tree==0.1.10
docopt==0.6.2
docstring-parser==0.18.0
einops==0.8.2
etils==1.13.0
evaluate==0.4.6
exceptiongroup==1.3.2
executing==2.3.0
farama-notifications==0.0.6
fastapi==0.162.5
ffmpeg==1.4
filelock==4.1.0
flatbuffers==25.12.19
fonttools==4.65.0
frozenlist==1.8.0
fsspec==2025.9.0
gast==0.7.0
gitdb==4.0.12
gitpython==3.2.1
glfw==2.11.0
google-ai-generativelanguage==0.6.15
google-api-core==2.29.0
google-api-python-client==2.203.0
google-auth==2.63.3
google-auth-httplib2==0.4.4
google-generativeai==0.8.6
google-pasta==0.2.0
googleapis-common-protos==1.73.0
gradio==6.33.0
gradio-client==2.7.2
groovy==0.1.2
grpcio==1.86.0
grpcio-status==1.48.2
gymnasium==1.4.0
h11==0.16.0
h5py==3.16.0
hf-gradio==0.4.1
hf-transfer==0.1.9
hf-xet==1.8.0
httpcore==1.0.9
httplib2==0.32.1
httpx==0.29.0
huggingface-hub==0.36.2
hydra-core==1.3.8
idna==3.21
imageio==2.38.0
imageio-ffmpeg==0.8.2
importlib-metadata==9.0.1
importlib-resources==7.1.0
ipdb==0.13.13
ipython==8.39.0
jedi==0.20.1
jinja2==3.1.6
joblib==1.6.0
json5==0.17.3
keras==3.12.4
kiwisolver==1.5.1
libclang==18.1.1
loguru==0.8.0
markdown==3.10.3
markdown-it-py==4.3.0
markupsafe==3.0.4
matplotlib==3.10.9
matplotlib-inline==0.2.2
mdurl==0.1.2
metaworld==3.1.1
ml-dtypes==0.7.0
moviepy==2.2.1
mpmath==1.3.0
msgspec==0.23.0
mujoco==3.3.0
multidict==7.1.0
multiprocess==0.70.16
mypy-extensions==1.2.0
namex==0.1.0
narwhals==2.30.0
nest-asyncio==1.6.0
networkx==3.4.2
num2words==0.5.14
numpy==2.1.3
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.3
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvtx-cu12==12.8.90
omegaconf==2.3.1
opencv-contrib-python-headless==5.1.0.95
opencv-python-headless==5.1.0.95
opentelemetry-api==1.46.1
opt-einsum==3.4.0
optree==0.20.0
orjson==3.13.0
packaging==26.4
pandas==2.3.3
parso==0.8.7
peft==0.21.3
pexpect==4.9.0
pillow==11.3.0
platformdirs==4.12.4
plotly==7.2.0
proglog==0.1.12
promise==2.3
prompt-toolkit==3.0.53
propcache==0.5.4
proto-plus==1.27.1
protobuf==3.20.3
psutil==7.2.2
ptyprocess==0.7.0
pure-eval==0.2.4
pyarrow==25.0.1
pyasn1==0.6.5
pyasn1-modules==0.4.2
pycparser==3.11
pydantic==2.14.4
pydantic-core==2.50.5
pydub==0.25.1
pygments==2.21.0
pyopengl==3.1.10
pyparsing==3.3.3
pyrallis==0.3.1
python-dateutil==3.0.0
python-dotenv==1.2.4
python-multipart==0.0.32
pytz==2026.6
pyyaml==6.0.4
qwen-vl-utils==0.0.14
rdkit==2026.9.2
regex==2026.9.29
requests==2.34.2
rich==15.0.0
-e file:///high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/envs/src/robometer
safehttpx==0.1.7
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
seaborn==0.13.2
semantic-version==2.10.0
sentence-transformers==6.3.0
sentencepiece==0.2.3
sentry-sdk==3.0.2
setuptools==84.2.1
shellingham==1.5.4
six==1.17.0
smmap==5.0.3
soundfile==0.14.0
stack-data==0.6.3
starlette==1.7.0
structlog==26.1.0
sympy==1.14.0
tensorboard==2.19.0
tensorboard-data-server==0.7.2
tensorflow==2.19.0
tensorflow-datasets==4.9.2
tensorflow-io-gcs-filesystem==0.37.1
tensorflow-metadata==1.16.1
termcolor==3.3.0
tf-keras==2.19.0
threadpoolctl==3.8.0
tokenizers==0.22.2
toml==0.10.2
tomli==2.5.0
tomlkit==0.14.0
torch==2.8.0+cu128
torchao==0.13.0
torchcodec==0.7.0
torchvision==0.23.0+cu128
tornado==6.5.10
tqdm==4.70.1
traitlets==5.16.1
transformers==4.57.3
triton==3.4.0
trl==0.20.0
typeguard==4.7.0
typer==0.28.0
typing-extensions==4.16.0
typing-inspect==0.9.0
typing-inspection==0.4.5
tyro==1.0.17
tzdata==2026.6
unsloth==2026.12.3
unsloth-zoo==2026.12.2
uritemplate==4.2.0
urllib3==2.8.0
uvicorn==0.54.0
wandb==0.25.0
wcwidth==0.9.6
werkzeug==3.1.9
wheel==0.48.0
wrapt==2.5.2
xformers==0.0.32.post2
xxhash==4.1.0
xyzservices==2026.9.1
yarl==1.25.1
zipp==4.1.2
```
