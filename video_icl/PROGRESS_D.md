# PROGRESS_D（机器 D，人手视频示范 + 独立的示范 SigLIP）

主机：t-20261129224425-xl5lq-worker-0。所有时间都是 UTC。任务书是 `GOAL_D.md`，没写到的地方照 `GOAL.md`。

## 2026-11-29 19:11 D-M0 环境（通过）

- `hostname`：t-20261129224425-xl5lq-worker-0，和任务书一致。
- GPU：8 张 H20 都空闲（nvidia-smi：每张 3 MiB，利用率 0%，没有进程）。
- 渲染自检：`source $VID/env.sh; cd $VID/code; python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $VID/outputs/report/render_check_D.json`，日志 `logs/D/m0_render_check.log`。
  - 8 张卡渲染出的图逐像素相同（`all_identical: true`）：俯视标准差 50.26，腕部 63.29，像素和 17989059 / 18617173。
  - 和 A 的 `outputs/report/render_check.json` 像素和完全相同，和 B、C 的 50.26 / 63.29 一致。8 张卡评测都能用。
- 开始时（19:10）`state/M2_DONE` 已经存在（A 19:09 写的，tag `video_icl_m2` = 05f398a），`state/M3_SETTINGS` 也在：默认设置，16 帧，示范这一路回传梯度，不用第 7 节的退路。所以不用等，直接做 D-M2。

## 2026-11-29 20:05 D-M2 代码（通过）

- **worktree**：`git -C $ZW/contextflow_pi05/code worktree add $VID/code_D -b video_icl_D video_icl_m2`。
  - 出过一个错，已经改正：第一次我用了相对路径 `video_icl/code_D`，git 按 `contextflow_pi05/code` 解析，把 worktree 建在了 `contextflow_pi05/code/video_icl/code_D`。19:14 发现后马上撤掉：`git worktree remove`，删掉空目录 `contextflow_pi05/code/video_icl`，`git branch -D video_icl_D`（它指向 05f398a，就是 tag `video_icl_m2`，没有丢任何提交）。然后用绝对路径重建。之后 `git -C contextflow_pi05/code status` 是干净的，原工作区仍在 `contextflow` 分支 ce84a63，没有别的改动。
- **移植 ce84a63**：`git -C $VID/code_D cherry-pick ce84a63`。`test_contextflow.py` 自动合并；`model.py` 有三处冲突（配置项、`__init__`、`embed_demo`），`config.py` 有一处（配置表）。合并规则：
  - `demo_siglip=True`：示范帧走 `demo_img`，不截断梯度，`demo_siglip_grad` 不起作用；
  - `demo_siglip=False`：和 A 的代码完全一样。`embed_demo` 里原来的 `PaliGemma.img` 加 `demo_siglip_grad` 那几行原样留在 else 分支里；`merge_pretrained` 只对 `demo_img/` 开头的键改了来源，A 的模型里没有这种键；冻结规则只在 `freeze_siglip=True` 时多冻 `demo_img`。
  - 我的决定：`demo_img` 在 `__init__` 的最后创建（ce84a63 也是这样）。这样同一个种子下，其他模块的随机初始化和 `vid_a`、`vid_b` 完全相同，测试里核对过。
- **配置**（`config.py` 末尾）：`vid_a_ds`、`vid_b_ds`、`debug_vid_ds` 由 `vid_a`、`vid_b`、`debug_vid` 用 `dataclasses.replace` 生成，只改 `name` 和 `model.demo_siglip=True`。所以其余字段（数据来源 human、指令 dropout 0.5、存档目录 `outputs/checkpoints/<模型>/<exp>`、锁目录 `state/locks`、训练配方）和对照逐字段相同，测试里用 dataclass 相等核对过。`cf_a2_demo_siglip` 随 cherry-pick 带进来了，D 不用它。
- **env_D.sh**：照 `env.sh` 抄，只把 PYTHONPATH 第一项换成 `$VID_ROOT/code_D`（`diff env.sh env_D.sh` 只有这一行和开头的注释）。
- **CPU 单元测试**：`source $VID/env_D.sh; cd $VID/code_D; JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests`，**26 passed，用时 1695.57 s**，日志 `logs/D/m2_unit_tests.log`。
  - `test_contextflow.py` 13 个：原来的 12 个，加 ce84a63 带来的 `test_demo_siglip_separate_pretrained_and_trained`。
  - `test_video.py` 7 个：A 在 M2 加的视频测试。
  - `test_video_ds.py` 6 个，是 D 新加的：
    1. `test_real_size_counts_ds`（真实尺寸，只算形状）：两个模型的 SigLIP 都是 414.8M + 示范 SigLIP 414.8M，各 23 个张量，都参与训练；示范 token 64 个；没有状态和动作压缩器。`vid_x_ds` 的参数正好是 `vid_x` 的参数加上 `demo_img`，其余参数形状相同，可训练集合只多了 `demo_img`。可训练参数：`vid_a` 1660.2M → `vid_a_ds` 2075.0M；`vid_b` 3019.1M → `vid_b_ds` 3433.9M。
    2. `test_demo_token_gradient_only_on_demo_img`：只对示范 token 求和再求梯度，`demo_img` 的 23 个张量都不为零（范数 1.045e5），`PaliGemma/img` 的 23 个张量严格为零。反过来，只对当前图像的 token 求梯度时，`demo_img` 严格为零。`demo_siglip=True` 时把 `demo_siglip_grad` 关掉，梯度逐位相同。训练 loss 对两个 SigLIP 都有梯度。同一种子下，加不加 `demo_siglip`，其他参数的初始值逐位相同。
    3. `test_merge_pretrained_demo_img_from_checkpoint_siglip`：读真实的 pi05_base 检查点，`merge_pretrained` 之后，`vid_a_ds` 和 `vid_b_ds` 的 `demo_img` 都和检查点的 `PaliGemma/img` 逐个张量相等（23 个，float32）。
    4. `test_masked_demo_content_irrelevant_ds`：示范被屏蔽时，换掉示范视频，动作和 loss 逐位相同；不屏蔽时会变；用 KV 缓存和不用结果一样。
    5. `test_debug_vid_ds_train_save_reload_and_policy`：`debug_vid_ds` 用真实数据训 3 步、保存、重新加载、采样都正常；`train_config.json` 里 `demo_siglip=true`。评测策略在 `--demo human`（S1 → task03/demo_00）、`human_mismatch`（→ task08/demo_00）、`none` 下，给指令和不给指令都输出有限的 (5, 7) 动作。
    6. `test_same_training_data_as_control`：走 `train.CFDataLoader` 的真实代码路径（只把 torch loader 换成记录参数的桩），种子 42。`vid_a_ds` 对 `vid_a`、`vid_b_ds` 对 `vid_b`：loader 参数相同，样本顺序相同；前 200 个训练样本的任务、episode、帧、LIBERO-Ego 视频、是否去掉指令全部相同，每个样本的全部数组逐位相同。这 200 个样本来自 36 个任务、188 条不同的视频，90 个去掉了指令。另外核对了这些抽取和 `__getitem__` 真正给出的 token、示范帧一致。
  - 第一次跑新测试时有一个是测试本身写错了（字典键少了前缀 `demo_img/`，KeyError），改了测试，模型代码没动；之后整套重跑，就是上面的 26 passed。
- **提交**：`video_icl_D` 分支 922336b，tag **`video_icl_D_m2`**。`code_D` 从现在起冻结。
- **`git diff --stat video_icl_m2 video_icl_D`**（只有 demo SigLIP 的改动、新配置和测试）：

```
 contextflow/config.py                 |  13 +-
 contextflow/model.py                  |  38 ++++-
 contextflow/tests/test_contextflow.py |  49 ++++++-
 contextflow/tests/test_video_ds.py    | 265 ++++++++++++++++++++++++++++++++++
 4 files changed, 354 insertions(+), 11 deletions(-)
```

  - `config.py`：cf_a2_demo_siglip（来自 ce84a63）和三个 `_ds` 配置，加一行文档。`model.py`：`demo_siglip` 配置项、`demo_img` 模块、`embed_demo` 的分支、`merge_pretrained` 和冻结规则（都来自 ce84a63），加文档。两个测试文件：ce84a63 的测试和 D 的新测试。
- D 自己的辅助脚本放在 `logs/D/scripts/`，不进 `code_D`：`demo_img_check.py`（`demo_img` 离 pi05_base 多远）、`launch_train.sh`（启动或续训）。

## 2026-11-29 20:07 D-M3 冒烟测试（通过）

- **时间安排**：冒烟训练 19:24 开始，和 D-M2 的 CPU 测试同时跑。用的是同一个工作区；模型、配置和训练代码从 19:24 到提交没有改过（中间只改了测试文件里的一个字典键），所以冒烟跑的就是 `video_icl_D_m2` 的代码。CPU 测试同时占着 CPU，每步时间可能略偏高。
- **命令**：`source env_D.sh; cd code_D; CUDA_VISIBLE_DEVICES=0,1,2,3（vid_b_ds 用 4,5,6,7） XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python -m contextflow.train --config vid_a_ds --exp_name smoke --seed 42 --fsdp_devices 4 --task_limit 2 --num_train_steps 300 --warmup_steps 30 --save_interval 300 --overwrite`（和 A 在 M2_DONE 里写的冒烟参数相同）。日志 `logs/D/smoke_vid_{a,b}_ds.log`，存档 `outputs/checkpoints/vid_{a,b}_ds/smoke/299`。2 个任务，74 个 episode，18,827 帧。
- **loss 明显下降**（第 0/50/100/150/200/250 步）：
  - vid_a_ds：0.611 / 0.273 / 0.173 / 0.158 / 0.139 / 0.133；
  - vid_b_ds：0.853 / 0.286 / 0.163 / 0.131 / 0.112 / 0.109。
- **每步时间和显存**（4 卡，全局 batch 32，16 帧示范）：
  - vid_a_ds：3.39–3.46 s/步（第 50–250 步）；JAX 的 `peak_mem_gb` 16.39 GB/卡；nvidia-smi 看到每卡占 35.3 GB（含分配器保留的部分）。
  - vid_b_ds：4.37–4.44 s/步；`peak_mem_gb` 24.23 GB/卡；nvidia-smi 每卡 68.1 GB。
  - 第 0 步含编译，约 176–183 s。
- **定下的设置**：照 `state/M3_SETTINGS`（A 19:09 写的默认设置），没有 `M3_SETTINGS_B`、`M3_SETTINGS_C`。16 帧，示范这一路回传梯度（D 的 `demo_img` 参与训练），每个模型 4 张卡，全局 batch 32，配方用配置默认值。97 GB 的卡显存够用，不需要第 6 节的 8 卡办法。
- **`demo_img` 离开了初始值**（`logs/D/scripts/demo_img_check.py`，和 pi05_base 的 `PaliGemma/img` 逐个张量比；结果 `outputs/report/demo_img_check_vid_{a,b}_ds_smoke_D.json`）：
  - vid_a_ds：`demo_img` 23/23 个张量都变了，相对 L2 变化最小 3.8e-5、中位数 4.3e-4、最大 6.1e-3，每个张量至少 86.9% 的元素变了。`PaliGemma/img` 也是 23/23，相对变化 6.4e-5 / 6.7e-4 / 1.1e-2。
  - vid_b_ds：`demo_img` 23/23，相对变化 3.4e-5 / 4.6e-4 / 5.6e-3；`PaliGemma/img` 23/23，6.1e-5 / 6.7e-4 / 9.4e-3。
  - 两套 SigLIP 也互不相同（23/23 个张量不同）。只训了 300 步、学习率峰值 2.5e-5，所以变化都小；ce84a63 在 cf_a2_demo_siglip 冒烟后报的是每个张量相对变化在 0.7% 以内，量级一致。
- **闭环 episode**：用冒烟 checkpoint，`python -m contextflow.vid_eval run --conds h1,h4 --tasks S1 --num_trials 1`（vid_a_ds 在 GPU 0，vid_b_ds 在 GPU 4），结果 `outputs/eval/vid_{a,b}_ds/smoke/{h1,h4}/libero_spatial/task_03.json`。4 个 episode 都完整跑完 220 步（44 次推理），都没成功，冒烟模型只训了 2 个任务 300 步，这在意料之中。示范都是 `libero_spatial/task03/demo_00`，h4 记录了 `no_prompt: true`，`argv[0]=cf_colorspace_eval`。`vid_eval check` 两个模型都是 0 个问题。

## 2026-11-29 20:07 D-M4 训练开始

- `bash logs/D/scripts/launch_train.sh vid_a_ds 0,1,2,3`（pid 370399）和 `bash logs/D/scripts/launch_train.sh vid_b_ds 4,5,6,7`（pid 370409），代码 922336b（tag `video_icl_D_m2`）。即 `python -m contextflow.train --config <模型> --exp_name s42 --seed 42 --fsdp_devices 4 --resume`，加 `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`，`setsid nohup` 启动。日志 `logs/D/train_vid_{a,b}_ds_s42.log`，存档 `outputs/checkpoints/vid_{a,b}_ds/s42`。
- 启动前查过：`M3_SETTINGS` 没变（19:09），没有 `M3_SETTINGS_B`、`M3_SETTINGS_C`；`state/locks` 里没有 `vid_a_ds_s42`、`vid_b_ds_s42` 的锁。B 的 `vid_b` s42、s43 和 C 的两个模型 20:03–20:05 已经开训。
- 按冒烟的速度估计：vid_a_ds 20k 步约 19 小时，vid_b_ds 约 24.5 小时。
- 训练到第 2000 步之前，每次轮询都查 `M3_SETTINGS*` 有没有改帧数。
- 20:15 起了几个后台任务（都用 `setsid nohup`，脚本在 `logs/D/scripts/`）：
  - `mid_check.sh vid_a_ds 2,3 2`、`mid_check.sh vid_b_ds 2,3 2`：等第 10000 步的 checkpoint，然后在 GPU 2、3 上各跑 2 个进程，做第 8.7 节的中途检查（TS1、TO1、S1、O1 上的 h4、h6，各 10 次），跑完就停。两个模型的中途检查都放在 vid_a_ds 的卡上：vid_a_ds 先训完，慢一点影响小；这几张卡训练时每张只占 35 GB，空间够。日志 `logs/D/mid_check_<模型>.log`。
  - `after_train.sh vid_a_ds 0,1,2,3`、`after_train.sh vid_b_ds auto`：等第 19999 步的 checkpoint 存好、训练进程退出，然后同时开跑训练任务门槛（TS1、TS2、TO1、TO2 上的 h1、h4、h6）、离线探针和留出任务的 h1–h7，各 50 次，最后跑 `vid_eval check` 和 `table`，再查最终 checkpoint 的 `demo_img`。vid_b_ds 用训完时空着的卡（`auto`）。日志 `logs/D/after_train_<模型>.log`。
  - `monitor.sh`：每 10 分钟往 `logs/D/monitor.log` 记一次每张卡的显存和利用率、两个训练的最新一步、锁的时间；`state/M3_SETTINGS*` 新出现或有改动时记一行 ALERT。
- 报告脚本：`logs/D/scripts/dstats.py`（按文件内容归类结果、Wilson 区间、双侧精确 McNemar、解析训练日志）和 `summary_D.py`（生成 `outputs/report/summary_D.md`、`summary_D.json`、`train_curves_D.png`）。
- 21:05 试跑：`contextflow.vid_probe` 在 vid_a_ds 的冒烟 checkpoint 上用 CPU 跑通（只用 S1、1 条示范、1 帧，输出写到 /tmp，不算结果，日志 `logs/D/probe_smoke_cpu_try.log`）。`report_D.py`（D-M7 的报告脚本）也写好了，用 `--dry` 只往 /tmp 写，A_DONE 和 B_DONE 出现之前不生成 REPORT_D.md。
- 22:45 两个训练都过了第 2000 步（vid_a_ds 约 21:57，vid_b_ds 约 22:35），`state/M3_SETTINGS` 一直没变，也没有出现 `M3_SETTINGS_B`、`M3_SETTINGS_C`（`logs/D/monitor.log` 里没有 ALERT）。从现在起，如果对照模型的帧数再变，按第 6 节停下来问。速度：vid_a_ds 3.29 s/步，vid_b_ds 4.34 s/步；JAX 峰值 16.4 / 24.2 GB/卡。
- 22:05 起 `logs/D/scripts/demo_img_traj.sh` 在每个存档（2000、4000、…、18000 步）出现时用 CPU 跑一次 `demo_img_check.py`，结果 `outputs/report/demo_img_check_<模型>_s42_<步>_D.json`，用来看训练中 `demo_img` 离 pi05_base 多远。vid_a_ds 第 2000 步：`demo_img` 23/23 个张量都变了，相对 L2 变化中位数 1.9e-3（最大 3.4e-2）；`PaliGemma/img` 中位数 2.0e-3。

## 2026-11-30 05:31 D-M4 中途检查：vid_a_ds 第 10000 步（不算正式结果）

- 第 10000 步 05:20 存好。`mid_check.sh` 05:23 在 GPU 2、3 上各起 2 个进程，05:31 跑完。`vid_eval check` 8 个文件 0 个问题。结果 `outputs/eval/vid_a_ds/s42/mid_10000/`，表 `mid_10000/table.md`：

| 条件 | TS1 | TO1 | S1 | O1 | 合计 |
| --- | --- | --- | --- | --- | --- |
| h4（本任务视频，不给指令） | 7/10 | 9/10 | 3/10 | 0/10 | 19/40 |
| h6（什么都不给） | 0/10 | 0/10 | 0/10 | 0/10 | 0/40 |

- 读法：训练任务上，不给指令时有视频 16/20、没有视频 0/20，视频已经在起作用；留出任务上 S1 3/10、O1 0/10。只是 10 次的快速检查，不据此改训练。
- 代价：中途检查那 8 分钟里，vid_a_ds 从 3.27 s/步降到 5.6–5.8 s/步（第 10050–10150 步的日志行），之后恢复 3.28 s/步，约损失 5 分钟。vid_b_ds 没受影响（4.34 s/步）。
- 训练中 `demo_img` 离 pi05_base 越来越远（相对 L2 变化中位数）：第 2000 步 1.9e-3，4000 步 2.9e-3，6000 步 3.5e-3，8000 步 3.9e-3，10000 步 4.1e-3；23 个张量每次都全变了。
- 另外：qkjhj 上的 `cf_a2_demo_siglip` 02:22 评测完了（`contextflow_pi05/PROGRESS.md` 末尾自动追加的一段，只读）：c1 145/200（S1 19、S2 41、O1 37、O2 48），c2 7/200，c3 0/200；示范图像换成别的任务时，动作变化 S1 0.0056、O1 0.0014、O2 0.0017（CF-A' 是 0.0003–0.0006）。D-M7 用。

## 2026-11-30 08:31 D-M4 中途检查：vid_b_ds 第 10000 步（不算正式结果）

- 第 10000 步 08:20 存好，`mid_check.sh` 08:23–08:31 在 GPU 2、3 上跑完，`vid_eval check` 8 个文件 0 个问题。结果 `outputs/eval/vid_b_ds/s42/mid_10000/`：

| 条件 | TS1 | TO1 | S1 | O1 | 合计 |
| --- | --- | --- | --- | --- | --- |
| h4（本任务视频，不给指令） | 9/10 | 8/10 | 5/10 | 0/10 | 22/40 |
| h6（什么都不给） | 1/10 | 6/10 | 0/10 | 0/10 | 7/40 |

- 读法：训练任务上视频在起作用（h4 17/20，h6 7/20）；TO1 什么都不给也有 6/10，vid_b 型的上下文专家用了 pi05_base 的权重，可能有一部分靠场景就能猜。留出任务 S1 5/10、O1 0/10。
- 代价：vid_a_ds 第 13300 步那一行 8.0 s/步，13350 行 5.0 s/步（推理进程在它的 GPU 2、3 上），之后恢复。vid_b_ds 第 10100、10150 行 4.83 s/步（正常 4.34）。
- `demo_img`（vid_b_ds 第 10000 步）：23/23 个张量变了，相对 L2 变化中位数 3.3e-3。

## 2026-11-30 08:50 发现：这台机器的 EGL 设备顺序和 CUDA 不同

- 两次中途检查时，推理进程在 GPU 2、3，可 GPU 4、5 的显存也多了约 540 MiB，vid_b_ds 也慢了 11%。查了一下：robosuite 按 `MUJOCO_EGL_DEVICE_ID` 去取 `eglQueryDevicesEXT()` 列表里的第几个设备，而这台机器上 EGL 列表的顺序和 CUDA（PCI 总线）顺序不一样。
- 实测（`logs/D/scripts/egl_map.sh`，日志 `logs/D/egl_map.log`；每次 `CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k` 渲染一帧，看哪张物理卡的显存涨了 96 MiB）：EGL 0→物理卡 6，1→7，2→4，3→5，4→2，5→3，6→0，7→1。
- 影响：
  - 结果不受影响。D-M0 的渲染自检对 8 个 EGL 设备都跑过（也就是 8 张物理卡），像素完全相同；推理在哪张卡上，用的都是同型号的 H20。
  - 只影响卡的共用：`vid_eval` 按任务书的要求设 `MUJOCO_EGL_DEVICE_ID` 等于 `CUDA_VISIBLE_DEVICES`，所以在物理卡 0–3 上推理的评测进程，渲染其实落在物理卡 6、7、4、5 上。
- 我的决定：
  - vid_a_ds 训完后照第 3 节，在它空出来的 0–3 号卡上马上评测（after_train.sh 已经这样设好）。推理不占 vid_b_ds 的卡，但渲染会落在 vid_b_ds 的 4–7 号卡上，vid_b_ds 会慢一些。中途检查时每张卡 2 个渲染进程，慢了 11%。估计整个评测期间会让 vid_b_ds 晚 20–40 分钟训完。
  - 不改 `MUJOCO_EGL_DEVICE_ID`：任务书要求它等于 `CUDA_VISIBLE_DEVICES` 里的卡号，robosuite 也检查这一点，改的话还得绕开 `vid_eval`。
  - 也不等 vid_b_ds 训完再一起评测：那样 vid_a_ds 的门槛结果要晚约 6 小时，总的完成时间差不多。早评测的话，门槛不过时我有时间排查。
  - vid_b_ds 实际慢了多少，会从它的训练日志算出来，写进 summary_D.md。

## 2026-11-30 15:29 vid_a_ds：训练完成，门槛、探针、留出任务评测完成

- **D-M4 训练**：20k 步 11-29 20:07 → 11-30 14:40（18.6 小时），第 19999 步 14:40:45 存好；保留了第 10000 和第 19999 步。loss 0.618（第 0 步）→ 0.144（1k）→ 0.099（5k）→ 0.084（10k）→ 0.063（第 19950 步）。3.29 s/步（中位数），JAX 峰值 16.4 GB/卡。没有中断过，没有重启。
- **评测**：`after_train.sh` 14:41 在 0–3 号卡上同时开跑门槛、探针和留出任务（每张卡 1 个门槛进程 + 3 个留出任务进程，探针在 0 号卡），15:28 全部跑完，0 个失败。用的是第 19999 步。
- **D-M5 训练任务门槛：通过**。`outputs/eval/vid_a_ds/s42/train/`，`vid_eval check` 12 个文件 0 个问题：
  - h1：TS1 49、TS2 45、TO1 49、TO2 48，合计 **191/200 = 95.5%**（Wilson 91.7–97.6%），不低于 70%。
  - h4（只给视频）：49、42、46、48 = 185/200 = 92.5%；h6（什么都不给）：6、0、0、0 = 6/200 = 3.0%。训练任务上，不给指令时完全靠视频认任务。
- **D-M5 离线探针：完成**（`outputs/eval/vid_a_ds/s42/probe.json`，14:46 跑完）。4 个任务平均，不给指令时：
  - 换成配对任务的视频：动作变化 0.0256，MAE 0.1165 → 0.1190（+0.0025）。分任务：S1 变化 0.0598、S2 0.0412、O1 0.0006、O2 0.0007。Spatial 任务读了视频，Object 任务几乎没读。
  - 屏蔽示范：变化 0.1477，MAE +0.0547。打乱帧序 0.0004，换同任务另一条视频 0.0016。
- **留出任务**（`outputs/eval/vid_a_ds/s42/held/`，`vid_eval check` 32 个文件 0 个问题；`summary_D.py` 自己的复核也是 0 个问题）：
  - h1 18/200（S1 15、S2 1、O1 0、O2 2），h2 8，h3 5，**h4 16/200（S1 14、S2 1、O1 0、O2 1）**，h5 5，h6 3，h7_d1 16，h7_d2 17。
  - 配对检验（双侧精确 McNemar，200 对）：h4 对 h5 14 比 3，p = 0.013；h4 对 h6 14 比 1，p = 0.00098；h1 对 h2 15 比 5，p = 0.041；h1 对 h3 16 比 3，p = 0.0044。差别几乎全在 S1 上。
- **最终 checkpoint 的 `demo_img`**：23/23 个张量都变了，相对 L2 变化最小 4.0e-4、中位数 4.4e-3、最大 7.4e-2；`PaliGemma/img` 中位数 4.3e-3。两套 SigLIP 互不相同（中位数 4.9e-3）。
- **对 vid_b_ds 的影响**（EGL 渲染落在 4–7 号卡上，见 08:50 那条）：第 15250–15700 步那几行 5.5–6.5 s/步，正常是 4.39，一共多花约 13 分钟。
- 协议复核：`summary_D.py` 不用 `vid_eval` 的代码，自己把每个结果文件再核一遍：50 次、初始状态 0–49、seed 7、replan 5、config、checkpoint 步数、渲染修正、示范参数，以及每个条件实际用的 LIBERO-Ego 视频。我故意改坏两个字段试过，它能查出来。

## 2026-11-30 21:34 vid_b_ds：训练完成，门槛、探针、留出任务评测完成；summary_D.md

- **D-M4 训练**：20k 步 11-29 20:07 → 11-30 20:42（24.6 小时），第 19999 步 20:42:18 存好，保留了第 10000 和第 19999 步。loss 1.039（第 0 步）→ 0.135（1k）→ 0.094（5k）→ 0.076（10k）→ 0.048（第 19950 步）。4.37 s/步（中位数），JAX 峰值 24.2 GB/卡。没有中断过。
- **评测**：`after_train.sh`（auto）20:43 在 8 张卡上开跑，21:26 全部跑完，0 个失败。
- **D-M5 训练任务门槛：通过**。h1：TS1 50、TS2 41、TO1 47、TO2 49，合计 **187/200 = 93.5%**（89.2–96.2%）。h4：191/200 = 95.5%；h6：25/200 = 12.5%（TS2 12、TO1 12）。`vid_eval check` 12 个文件 0 个问题。
- **D-M5 离线探针：完成**（`outputs/eval/vid_b_ds/s42/probe.json`）。不给指令时，换成配对任务的视频：动作变化 0.0241，MAE 0.1150 → 0.1144（−0.0006）。分任务：S1 0.0398、S2 0.0543、O1 0.0011、O2 0.0014。屏蔽示范 0.0969，打乱帧序 0.0007，换同任务另一条视频 0.0132。
- **留出任务**：h1 9/200（S1 6），h2 1，**h3 46/200（S1 44）**，h4 9/200（S1 7），**h5 36/200（S1 34）**，h6 0，h7_d1 36/200（S1 35），h7_d2 29/200（S1 27）。配对检验：h4 对 h5 3 比 30，p = 1.4e-6；h4 对 h6 9 比 0，p = 0.0039；h1 对 h2 8 比 0，p = 0.0078；h1 对 h3 3 比 40，p = 3.0e-9。
  - 读法：S1 上视频起作用，但起作用的方式和预想相反。给 S1 自己的 demo_00（h1、h4）只有 6–7/50；给 S2 的 demo_00（h3、h5）是 44/50、34/50；给 S1 的 demo_01、demo_02（h7）是 35/50、27/50。可见结果主要取决于给的是哪一条视频，"本任务的视频"并不比"配对任务的视频"好。我核对过每个结果文件实际用的视频（`vid_eval check` 和自己的复核都是 0 个问题），条件没有接错。
- **最终 checkpoint 的 `demo_img`**：23/23 个张量都变了，相对 L2 变化中位数 3.5e-3（最大 7.2e-2）；`PaliGemma/img` 中位数 3.5e-3。
- **D-M6 协议核对**：两个模型的 64 个留出任务文件、24 个门槛文件，`vid_eval check` 全部 0 个问题。`summary_D.py` 自己的复核也全部 0 个问题：每个文件 50 次，初始状态 0–49，seed 7，replan 5，渲染修正，config 和第 19999 步 checkpoint 对得上，示范和条件对应（每个条件实际用的 LIBERO-Ego 视频都核过）。
- **summary_D.md**：`outputs/report/summary_D.md`（数字在 `summary_D.json`，训练曲线 `train_curves_D.png`，手写要点 `summary_D_notes.md`，留出任务视频的帧 `held_videos_D.png`），由 `logs/D/scripts/summary_D.py` 从结果文件生成。
- 2026-11-30 21:34:18 写了 `state/D_DONE`（时间、主机名、代码、结果目录）。D-M7：每 30 分钟查一次 `state/A_DONE` 和 `state/B_DONE`。
- 2026-11-30 22:05:20 `state/B_DONE` 已出现（B 21:48 写的）：结果在 `outputs/eval/vid_b/s{42,43}`，summary 在 `outputs/report/summary_B.md`。`A_DONE` 还没有，A 的 vid_a 两个种子 21:20 开始评测。
- 2026-11-30 22:35:24 `state/A_DONE` 已出现（A 22:21 写的）：结果在 `outputs/eval/vid_a/s{42,43}`。开始 D-M7。

## 2026-11-30 22:45 D-M7 对比报告（完成）

- `A_DONE`（22:21）和 `B_DONE`（21:48）都出现后，用 `logs/D/scripts/report_D.py` 生成 **`outputs/report/REPORT_D.md`**（数字在 `REPORT_D.json`，训练曲线 `train_curves_REPORT_D.png`）。结论是手写的，放在 `outputs/report/REPORT_D_conclusions.md`，原样插在报告开头。A 的 REPORT.md 没有动。
- 数据来源，都是只读：
  - A：`outputs/eval/vid_a/s{42,43}`，训练日志 `logs/vid_a/s{42,43}/train.log`；
  - B：`outputs/eval/vid_b/s{42,43}`，训练日志 `logs/vid_b/train_s{42,43}.log`；
  - 机器人示范：`contextflow_pi05/outputs/eval/{cf_a2_19999,cf_a2_demo_siglip_19999}`、`contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt`、`CFA2.md`，以及 `contextflow_pi05/PROGRESS.md` 末尾自动追加的那一段。
  - 6 个模型的结果文件都按文件内容归类，0 个归类问题。
- 报告的内容：
  - 总表：6 行，h1–h7 和门槛，每个任务一列加合计，带 Wilson 区间；
  - D 对对照 s42、s43 的配对检验：h1、h4、h5、h6，以及门槛上的 h1、h4；
  - h4−h5、h4−h6 的差距，以及差距之差的配对 bootstrap；
  - 对照两个种子之间的波动；
  - 探针对比、训练对比、机器人示范的对照、各模型实际用的设置。
- 核对：写了一个脚本，从 `REPORT_D.json` 重新取出结论里引用的 46 个关键数字（成功次数、p 值、bootstrap 区间、探针变化和误差、每步时间、显存、loss、cf_a2_demo_siglip 的结果），逐个确认结论原文里写的就是这些数，全部一致。另外确认了 6 个模型的门槛 h1 都不低于 140/200，O1 在所有条件下都是 0/50，误差增加为正的只有 vid_a_ds 一个。
- **5 个问题的简要回答**（详见 REPORT_D.md 开头）：
  1. 不给指令时（h4），独立 SigLIP 没有带来可靠的提升，两种初始化的方向还相反。vid_a_ds 16/200，vid_a 是 2 和 5（p = 0.0013、0.019），但只多 11–14 次，在跑与跑的波动之内，而且全在 S1 上。vid_b_ds 9/200，低于 vid_b 的 22 和 42；它的 h5 反而是 36/200。
  2. vid_b 型明显更依赖视频：探针变化 0.024 对 0.001，没有视频时 h6 0/200（vid_b 是 34 和 51）。vid_a 型和对照差不多（0.026 对 0.018 和 0.029）。两种都没有在留出任务上读出"做哪个任务"，误差最多只增加 0.0025。
  3. 代价：门槛都过了（191、187/200）；每步时间相同（3.29 对 3.29、3.28 s；4.37 对 4.36、4.34 s）；显存多 1–2 GB/卡。vid_b 型给指令时（h1）从 26、42 降到 9/200。
  4. 两种初始化下结论不一致；共同点是都只对 Spatial 的视频有反应，成功与否主要看给的是哪一条视频。
  5. 和机器人示范方向一致：cf_a2_demo_siglip 换示范图像时，动作变化从 0.0003–0.0006 升到 0.0014–0.0056，但 c1 145 对 138/200，p = 0.49，没有可靠的提升。
- 收尾：D 的后台任务都已结束（`monitor.sh` 22:45 停掉）。8 张卡都空着。`code_D` 干净，在 922336b（tag `video_icl_D_m2`）。`video_icl/code` 和 `contextflow_pi05/code` 都没有改动（`git status` 干净，分别在 05f398a 和 ce84a63）。

## 第 9 节里 D 的里程碑验收

| 里程碑 | 验收项 | 结果和证据 |
| --- | --- | --- |
| D-M0 | hostname；8 张卡空闲；渲染自检 | 通过。t-20261129224425-xl5lq-worker-0；8 张卡各 3 MiB；`outputs/report/render_check_D.json` 8 张卡逐像素相同，俯视 50.26、腕部 63.29 |
| D-M2 | M2_DONE；第 5 节测试全过；tag | 通过。26 passed（`logs/D/m2_unit_tests.log`）；`git diff --stat` 见上；tag `video_icl_D_m2` = 922336b |
| D-M3 | loss 下降；每步时间、显存；`demo_img` 变化；闭环 h1、h4 | 通过。0.611→0.133、0.853→0.109；3.4、4.4 s/步，16.4、24.2 GB；23/23 个张量都变了；4 个 episode 都跑完 220 步，check 0 个问题 |
| D-M4 | 20k 步；第 10k 步中途检查 | 通过。两个都训完，保留第 10000 和第 19999 步；`mid_10000` 两个模型各 8 个文件，0 个问题 |
| D-M5 | 门槛；探针 | 通过。h1 191/200、187/200；`probe.json` 两个 |
| D-M6 | h1–h7；协议核对；summary_D.md；D_DONE | 通过。64 个留出任务文件、24 个门槛文件，`vid_eval check` 和自己的复核都是 0 个问题；`summary_D.md`；`state/D_DONE` 21:34 |
| D-M7 | A_DONE、B_DONE 之后写 REPORT_D.md | 通过。`outputs/report/REPORT_D.md`，逐条回答第 0 节的 5 个问题 |
