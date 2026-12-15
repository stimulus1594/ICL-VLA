# CapPro 对照模型 cappro_l36_nocap 的异地训练和评测：执行记录（角色 B，p5wsv）

任务书 `$CP/GOAL_offload.md`，角色 B：在 p5wsv 上训练和评测 `cappro_l36_nocap`，接手 r5hcz 流水线的 `train_nocap`、`eval_nocap_t2` 两个阶段。时间都是 UTC。

路径记法和任务书相同：`$CP=/high_perf_store3/users/fuhu/zero-wam/cappro`，`$OF=$CP/offload/p5wsv`。

## 1. 环境（2026-12-03 02:21–02:29，t-20261203020019-p5wsv-worker-0）

**机器**
- `hostname`：`t-20261203020019-p5wsv-worker-0`。
- 8 张 NVIDIA H20（97,871 MiB），驱动 535.261.03。02:21:35 的 `nvidia-smi`：每张卡 3 MiB、利用率 0%，没有计算进程。02:23:57–02:25:18 又采样了约 45 次，结果相同。
- **容器自带的保活进程**：容器入口启动了 `scripts/keep_gpu_alive_8gpu.py`（pid 743，目录 `/high_perf_store3/evad-autolabeling/fuhu/spatialforcing_openpi_sf_offline`，参数 `--util 50 --memory-gb 2.0 --auto-pause --process-scope nvml`）。
  - 它在没有别的 GPU 进程时起 8 个占卡进程，每卡 2 GB、50% 占空比；一旦 `nvidia-smi` 里出现别的计算进程就停掉占卡进程，别的进程消失 30 s 后才重启。
  - 训练前它一直在"起占卡进程、约 2 s 后又停掉"之间循环，所以平时看到的是 3 MiB、0%。
  - 训练开始后它没有再起占卡进程：02:38:55–02:39:35 每秒检查一次，pid 743 只有资源跟踪子进程 873，GPU 上只有训练进程。
  - 它的日志文件在共享存储上，别的机器上的同一个脚本也往里写，所以日志里的"restarting"不代表本机。
  - 结论：这不是"GPU 被别的任务占着"，照常进行。评测之间的空档它可能短暂起占卡进程，见到评测进程就会停。

**代码**
```bash
mkdir -p /high_perf_store3/users/fuhu/zero-wam/cappro/offload/p5wsv
/usr/bin/git clone /high_perf_store3/users/fuhu/zero-wam/cappro/code /high_perf_store3/users/fuhu/zero-wam/cappro/offload/p5wsv/code
/usr/bin/git -C /high_perf_store3/users/fuhu/zero-wam/cappro/offload/p5wsv/code checkout --detach cappro_m3
```
- `$OF/code` 的 HEAD 是 2b301a5（tag `cappro_m3`），工作区干净。
- git 树对照：
  - `third_party/openpi`（合并树）是 68d953b，和 `$CP/code` 的 `cappro_m3`、`$CP/code` 当前 HEAD 都相同；
  - `contextflow/` 是 ce979c5，和 `$CP/code` 的 `cappro_m3` 相同。
- `$CP/code` 的 HEAD 在本会话开始后从 e1876d4 变成了 9fba4fa。新加的两个提交是 r5hcz 写的：
  - cef6d95 改流水线：这四个阶段交给 d9r42、p5wsv，r5hcz 不再跑；
  - 9fba4fa 改报告。
  - 两个提交都不涉及训练和评测用的代码。本机按任务书用 `cappro_m3`。

**环境脚本** `$OF/env.sh`：照 `$CP/env.sh` 抄，改了任务书第 3 节的两处。
1. `ICL_CODE` 和 PYTHONPATH 里的 `$CP_ROOT/code` 都换成 `$OF/code`，包括 `cappro_site` 和 `third_party/openpi`。
2. `XDG_CACHE_HOME`、`TMPDIR`、`JAX_COMPILATION_CACHE_DIR`、`MPLCONFIGDIR`、`CUDA_CACHE_PATH` 换到 `$OF/.cache/` 下。
- `CP_ROOT` 没改。`OPENPI_DATA_HOME`、`HF_HOME` 仍指 `$CP/.cache`，只读。
- `mkdir -p` 那一行只建 `$OF/.cache` 下的目录。`$CP/.cache/openpi` 和 `huggingface` 已经存在，不再 mkdir。
- 新加了一个变量 `OF_ROOT=$CP_ROOT/offload/p5wsv`。

**核对**
- `JAX_PLATFORMS=cpu python -m contextflow.cappro_envcheck $OF/envcheck.json`（日志 `$OF/logs/envcheck.log`）：
  - 30 个模块全部导入成功，0 个失败；
  - `openpi.*` 来自 `$OF/code/third_party/openpi/src/openpi`，`contextflow.*`、`libero_icl` 来自 `$OF/code`。
  - 脚本最后打印 `merged tree: False`，退出码 1。原因是它拿 openpi 的路径和写死的 `$CP_ROOT/code/third_party/openpi/src/openpi` 比，而 `CP_ROOT` 按任务书不改。`$OF/code` 里的合并树和 r5hcz 用的是同一棵 git 树（68d953b），所以这一项不算问题。
- `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $OF/render_check.json`（日志 `$OF/logs/render_check.log`）：
  - 8 张卡都是俯视 17989059、腕部 18617173（std 50.26 / 63.29，均值 119.51 / 123.68），`all_identical: true`；
  - 和 r5hcz 的 `$CP/outputs/report/render_check.json` 逐项相同。

## 2. 认领（2026-12-03 02:29–02:30）

- **写之前**（02:28–02:29）：
  - `$CP/state` 里只有 d9r42 在 02:26:29 写的 `stage_train_lora.done`、`stage_eval_lora_t1.done`，本角色的两个标记不存在。
  - `$CP/logs/pipeline.log` 里没有 `stage train_nocap: start` 或 `stage eval_nocap_t2: start`（grep 计数 0）。日志里有四行：
    - 19:30:59 第一个驱动程序启动（pid 1008874），`stage train_cappro: start`；
    - 02:23:17 r5hcz 换了新驱动程序（pid 1428262，提交 cef6d95），`stage train_cappro: start`，`cappro_l36: trainer already running (pids [1008876]); waiting for it`。
- **写标记**：02:29:37，用 noclobber 写，已存在就不覆盖。两个文件内容相同：
  ```
  2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md)
  ```
  文件是 `$CP/state/stage_train_nocap.done` 和 `$CP/state/stage_eval_nocap_t2.done`。
- **写之后**（02:30:03）：`pipeline.log` 没有新行，没有这两个阶段的 start；`$CP/state` 里是四个标记（d9r42 两个，本机两个）。
- r5hcz 的新驱动程序（cef6d95）把这四个阶段列为 OFFLOADED，不管标记在不在都不跑。它还加了 `nhat_nocap` 阶段，等本机的 10000、20000、29999 三个 checkpoint 都存在以后，在 r5hcz 上算离线 N̂。
- **r5hcz 到了这两个阶段时**（12-03 20:27:52，eval_cappro_t2 做完之后），`pipeline.log` 记的是：
  ```
  stage train_nocap: offloaded to p5wsv, not run on this host (marker: 2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md))
  stage eval_nocap_t2: offloaded to p5wsv, not run on this host (marker: 2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md))
  ```
  之后它开始 `nhat_cappro`。r5hcz 没有跑这两个阶段，`pipeline.log` 里也没有 `stage train_nocap: start` 或 `stage eval_nocap_t2: start`。

## 3. 训练

**命令**：和流水线 `train()` 相同，从 `$OF/code` 运行，日志 `$OF/logs/train_cappro_l36_nocap.log`。
```bash
source $OF/env.sh; cd $OF/code
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 setsid nohup \
  /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python -m contextflow.cappro_train \
  --config cappro_l36_nocap --exp_name run --fsdp_devices 1 --overwrite \
  >> $OF/logs/train_cappro_l36_nocap.log 2>&1 < /dev/null &
```
- 开始前 `$CP/checkpoints/cappro_l36_nocap` 不存在。
- 02:30:15 启动，pid 576551。日志：8 devices；dataset 1516 episodes、251068 frames、36 tasks、video True、captions True、seed 42，和 r5hcz 的 cappro_l36 日志相同。
- `train_config.json` 和 `cappro_l36/run/train_config.json` 逐项比了 67 项，只有四项不同：`name`、`model.caption_loss_weight`（0.1 → 0.0）、`host`、`time_utc`。`env` 里的 `CUDA_VISIBLE_DEVICES`、`XLA_PYTHON_CLIENT_MEM_FRACTION` 也相同。
- `param_report.json` 和 cappro_l36 的逐字节相同：从 pi05_base 加载 51 个张量，新建 33 个。
- 环境里除了 `$OF/env.sh`，还有本机登录 shell 导出的 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`（训练进程的 `/proc/576551/environ` 里也是这两个值）。r5hcz 的 `train_config.json` 也记了 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，没有记 XLA_FLAGS。两边 `env` 字段逐项相同。下面第 0 步的值逐位相同，说明数值上没有差别。评测进程继承同一套环境。

**第 0 步一致性检查**（通过）

| 量 | cappro_l36_nocap（p5wsv） | cappro_l36（r5hcz，参照） | 相对差 |
| --- | --- | --- | --- |
| action_loss | 0.3535814881324768 | 0.3535814881324768 | 0（逐位相同） |
| caption_loss | 6.986016273498535 | 6.986016273498535 | 0；任务书要求 6.986016 |
| caption_token_accuracy | 0.2108108103275299 | 0.2108108103275299 | 0 |
| caption_action_gate（tanh γ） | 0.09976466745138168 | 0.09976466745138168 | 0 |
| caption_weighted_loss | 0.0 | 0.6986016631126404 | 权重 0 对 0.1，符合预期 |
| loss | 0.3535814881324768 | 1.0521831512451172 | nocap 的 loss 就等于 action_loss |
| grad_norm | 899.83 | 890.48 | 少了 caption 损失的梯度，符合预期 |

参照值来自 `$CP/checkpoints/cappro_l36/run/metrics.jsonl` 第 0 步。第 0 步的 step_time 是 75.6 s，r5hcz 是 20.7 s，差别在编译：`$OF/.cache/jax` 是新的空缓存。

**测速**（前 200 步，每 50 步一条记录的平均秒/步）

| 步 | p5wsv nocap | r5hcz cappro_l36 |
| --- | --- | --- |
| 1–50 | 2.751 | 2.784 |
| 51–100 | 2.749 | 2.767 |
| 101–150 | 2.741 | 2.764 |
| 151–200 | 2.742 | 2.768 |

- 平均 2.746 秒/步，r5hcz 的参照是 2.75，没有变慢。峰值显存 23.55 GB/卡，和 r5hcz 相同。
- 30k 步约 22.9 h，预计 2026-12-04 01:30 左右训完。

**过程中**（每 2,000 步用 `bash $OF/monitor.sh` 看一次，只读）
- 脚本读 `metrics.jsonl`，检查每条记录的所有数值是否有限，并列出每 2,000 步的 action loss、tanh(γ)、caption loss、caption 准确率，旁边是 r5hcz 的 cappro_l36 同一步的值。下表每行是那一步的记录，也就是前 50 步的均值。
- 训练程序自己也会在 loss 不是有限数时打印 `non-finite loss` 并以退出码 3 停下。

| 步 | 时间 | nocap action_loss | nocap tanh(γ) | nocap caption_loss | nocap caption 准确率 | cappro_l36 action_loss | cappro_l36 tanh(γ) | cappro_l36 caption 准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 12-03 02:33 | 0.35358 | 0.099765 | 6.9860 | 0.2108 | 0.35358 | 0.099765 | 0.2108 |
| 2000 | 04:04 | 0.02363 | 0.099627 | 7.0691 | 0.1918 | 0.02451 | 0.098865 | 0.9965 |
| 4000 | 05:36 | 0.02061 | 0.099447 | 7.2641 | 0.1975 | 0.02112 | 0.099236 | 0.9978 |
| 6000 | 07:07 | 0.02048 | 0.098025 | 7.2301 | 0.1746 | 0.02084 | 0.099628 | 0.9986 |
| 8000 | 08:38 | 0.01809 | 0.097749 | 7.1498 | 0.1755 | 0.01859 | 0.099431 | 0.9989 |
| 10000 | 10:09 | 0.01809 | 0.098050 | 7.5404 | 0.1485 | 0.01865 | 0.099437 | 0.9988 |
| 12000 | 11:40 | 0.01748 | 0.097926 | 7.9149 | 0.1309 | 0.01789 | 0.100273 | 0.9992 |
| 14000 | 13:12 | 0.01666 | 0.097604 | 8.0879 | 0.1113 | 0.01704 | 0.100622 | 0.9986 |
| 16000 | 14:43 | 0.01531 | 0.098115 | 8.0521 | 0.1218 | 0.01577 | 0.101057 | 0.9993 |
| 18000 | 16:14 | 0.01498 | 0.098774 | 8.0240 | 0.1254 | 0.01547 | 0.101219 | 0.9992 |
| 20000 | 17:45 | 0.01461 | 0.098557 | 8.1962 | 0.1255 | 0.01494 | 0.101490 | 0.9994 |
| 22000 | 19:16 | 0.01390 | 0.098594 | 8.2504 | 0.1102 | 0.01404 | 0.101636 | 0.9995 |
| 24000 | 20:47 | 0.01310 | 0.098782 | 8.3662 | 0.1129 | 0.01328 | 0.101775 | 0.9997 |
| 26000 | 22:18 | 0.01266 | 0.098658 | 8.4188 | 0.1065 | 0.01293 | 0.101872 | 0.9998 |
| 28000 | 23:49 | 0.01206 | 0.098510 | 8.2392 | 0.1116 | 0.01232 | 0.101949 | 0.9996 |
| 29950（最后一条记录） | 12-04 01:17 | 0.01225 | 0.098472 | 8.2929 | 0.1119 | 0.01254 | 0.102033 | 0.9998 |

- 每次看都是所有记录有限，训练日志里没有 `Traceback`、`non-finite` 或 `ERROR`。
- nocap 的 caption loss 从 6.99 慢慢升到 8.3，准确率从 0.21 降到 0.11：caption 分支不受监督，它读的共享参数在变。

**训练结束**（2026-12-04 01:20:16）
- 训练日志最后是 `Waiting for checkpoint manager to finish`、`Deleted step 28000`、step 29999 的 `Save Finalize is done`，然后进程退出。整个过程只有一次 `Running on`，中间没有中断，也没有 resume。
- 墙钟时间 02:30:15 → 01:20:16，共 22 h 50 min。
- `metrics.jsonl` 有 600 条记录（第 0–29950 步，每 50 步一条，没有重复），每条的每个数值都是有限数。
- checkpoint：`$CP/checkpoints/cappro_l36_nocap/run/` 下是 `10000`（12-03 10:09）、`20000`（17:45）、`29999`（12-04 01:20）。三个都有 `_CHECKPOINT_METADATA`、`params`、`train_state`、`assets`，各 9.1 GB。中间每 2,000 步的存档都被 checkpoint manager 按 `keep_period=10000` 删掉了，和 r5hcz 的 cappro_l36 一样。
- 全程速度：第 1–29950 步每步均值 2.7333 s，中位数 2.7291 s。r5hcz 的 cappro_l36 均值 2.7241 s、中位数 2.7181 s，本机慢 0.3%。峰值显存 23.55 GB/卡，两边相同。
- 最后 1,000 步（20 条记录）的均值：

  | | action_loss | caption_loss | caption 准确率 |
  | --- | --- | --- | --- |
  | cappro_l36_nocap | 0.01233 | 8.2449 | 0.1117 |
  | cappro_l36（r5hcz） | 0.01256 | 0.0005 | 0.9998 |

**门控 tanh(γ) 的变化**
- 两个模型的初值相同：tanh(γ) = 0.099765。γ 的初值 0.1 存成 bf16 是 0.100098。
- **cappro_l36_nocap**（没有 caption 损失）：
  - 前 2,000 步在 0.0992–0.1000 之间，最大 0.100023（第 1850 步）；
  - 之后往下走，第 7700 步到最低 0.097212；
  - 第 7,700–14,000 步在 0.0972–0.0983 之间（第 13,500 步又到 0.097281）；
  - 第 14,000–18,000 步回升到 0.0988，之后一直在 0.098369–0.098870 之间；
  - 最后一条记录（29950）是 0.098472，比初值低 0.001293（−1.30%），对应 γ = 0.098792。
- **cappro_l36**（caption 权重 0.1）：第 2450 步最低 0.098766，之后有起伏地上升（第 8,000–10,000 步回落到 0.0994 左右），最后 0.102033（+2.27%，γ = 0.102389）。
- 两边的变化都不大（|Δ| ≤ 0.0023），门控始终离初值 0.1 很近。方向相反：有 caption 损失时门控变大，没有时略微变小。

**loss 曲线**（用仓库里的 `python -m contextflow.cappro_trial plot`，r5hcz M3 画试跑曲线也是用它，只读运行，图写到 `$OF/figures/`）
```bash
source $OF/env.sh; cd $OF/code
python -m contextflow.cappro_trial plot --runs $CP_ROOT/checkpoints/cappro_l36_nocap/run,$CP_ROOT/checkpoints/cappro_l36/run \
  --smooth 20 --out $OF/figures/cappro_l36_nocap_curves.png      # 1,000 步滑动平均
python -m contextflow.cappro_trial plot --runs ...（同上） --smooth 1 --out $OF/figures/cappro_l36_nocap_curves_raw.png   # 每条记录
```
- 每张图四个子图：action loss（对数坐标）、caption loss、caption token 准确率、tanh(γ)。蓝线是 nocap，橙线是 r5hcz 的 cappro_l36。
- 从图上看：两条 action loss 曲线几乎重合，nocap 略低一点。1,000 步滑动平均在所有 581 个点上都是 nocap 更低；按每条记录比，600 条里 592 条 nocap 更低，只有第 400–700 步的 7 条更高（第 29950 步 0.01225 对 0.01254）。nocap 的 caption loss 从 7 升到 8.3，cappro_l36 在 2,000 步内降到接近 0。门控的走势就是上面说的。

**评测等待脚本** `$OF/eval_nocap_t2.sh`（11:03:37 用 `setsid nohup bash $OF/eval_nocap_t2.sh >> $OF/logs/eval_nocap_t2.log 2>&1 < /dev/null &` 启动，pid 903215）
- 先等 nocap 训练进程退出。如果 `run/29999` 的 `_CHECKPOINT_METADATA` 和 `params` 都在，就照流水线 `eval_stage` 的 eval_nocap_t2 两组任务开评测（第 4 节），再跑两个 `vid_eval check`。
- 如果训练在 29999 之前停了，照流水线 `train()` 的做法用同一条命令加 `--resume` 接着训，连第一次一共最多 3 次。日志里有 `non-finite loss` 或者退出码是 3 时不重试、不评测，脚本退出，由我来问。
- 和流水线的差别：训练进程是我手动起的，脚本只等它；check 的日志写到 `$OF/logs/check_*`，因为流水线写的 `$CP/logs/m5/check_*` 不在任务书第 2 节允许的范围里；脚本不写阶段标记，认领标记已经在了。
- 脚本把自己的 pid 写进 `$OF/logs/eval_nocap_t2.pid`，第二个实例看到第一个还活着就退出（11:03:35 试过，退出码 1）。11:02:59 先起的一个实例（pid 902791）因为日志里会混进 `/proc` 扫描的报错，我改了重定向的顺序后把它停掉重起，那时它还在等训练，什么都没做。
- 训练没有中断过，所以脚本没有 resume 过。

## 4. 评测（2026-12-04 01:20–02:00）

**命令**：等待脚本在 01:20:32 看到训练进程退出、`run/29999` 完整，就照流水线 `eval_stage` 的 eval_nocap_t2（`cappro_m3` 第 83–117、132–134 行）同时起两组，从 `$OF/code` 运行。起之前 8 张卡都是 3 MiB、0%。
```bash
python -m contextflow.vid_eval run --policy cappro --config cappro_l36_nocap \
  --checkpoint $CP/checkpoints/cappro_l36_nocap/run/29999 \
  --out_root $CP/outputs/eval/cappro_l36_nocap/29999/held --log_dir $CP/logs/m5/cappro_l36_nocap_29999_held \
  --conds h1,h2,h3 --tasks held --gpus 0,1,2,3,4,5 --per_gpu 3 >> $CP/logs/m5/cappro_l36_nocap_29999_held.log
python -m contextflow.vid_eval run --policy cappro --config cappro_l36_nocap \
  --checkpoint $CP/checkpoints/cappro_l36_nocap/run/29999 \
  --out_root $CP/outputs/eval/cappro_l36_nocap/29999/train --log_dir $CP/logs/m5/cappro_l36_nocap_29999_train \
  --conds h1 --tasks train --gpus 6,7 --per_gpu 3 >> $CP/logs/m5/cappro_l36_nocap_29999_train.log
# 两组都结束后，各跑一次 check（参数照流水线 eval_stage）：
python -m contextflow.vid_eval check --policy cappro --config cappro_l36_nocap \
  --checkpoint $CP/checkpoints/cappro_l36_nocap/run/29999 --out_root $CP/outputs/eval/cappro_l36_nocap/29999/<held|train> \
  --conds <h1,h2,h3|h1> --tasks <held|train> --out $CP/outputs/report/check_cappro_l36_nocap_29999_<held|train>.json \
  >> $OF/logs/check_cappro_l36_nocap_29999_<held|train>.log
```
- 协议由 `vid_eval` 决定：颜色修正（`cf_colorspace_eval`），每个任务 50 次，初始状态 0–49，seed 7，每 5 步重规划。
- `vid_eval` 按顺序填槽，所以留出任务的 12 个进程落在 GPU 0–3（每卡 3 个），GPU 4、5 空着；训练任务的 4 个进程是 GPU 6 三个、GPU 7 一个。r5hcz 的流水线用同样的参数也是这样分。
- 用时：训练任务 01:20:32–01:42:32，每个任务 747–1,291 s；留出任务 01:20:32–02:00:12，每个任务 1,918–2,346 s。16 个进程都正常结束（`all done; 0 failed`），16 个日志里没有 `Traceback`。
- 结果 json 里的 `args` 和 r5hcz 的 cappro_l36 同一任务的结果（`held/h1/libero_spatial/task_03.json`）比，只有 `config`、`checkpoint`、`out_dir` 不同。视频：h1 用本任务的 `demo_00`；h3 用配对任务的 `demo_00`（S1↔S2、O1↔O2，例如 S1 用 `libero_spatial/task08/demo_00`）；h2 是屏蔽视频，`mode none`。

**核对**（0 个问题）
- 留出任务：`$CP/outputs/report/check_cappro_l36_nocap_29999_held.json`，12 个文件，`problems: []`（02:00:14）。
- 训练任务：`$CP/outputs/report/check_cappro_l36_nocap_29999_train.json`，4 个文件，`problems: []`（02:00:16）。

**结果**（`python $OF/eval_table.py` 从结果文件数出来，输出存在 `$OF/logs/eval_table.txt`；区间是 `vid_eval` 用的 Wilson 95% 区间）

留出任务（S1 = libero_spatial 3，S2 = libero_spatial 8，O1 = libero_object 7，O2 = libero_object 5）：

| 模型 | 条件 | S1 | S2 | O1 | O2 | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| B0（颜色修正重测） | p1 | 9/50 | 14/50 | 0/50 | 4/50 | 27/200 = 13.5% [9.4–18.9%] |
| pi05lora_l36（d9r42） | p1 | 7/50 | 10/50 | 0/50 | 0/50 | 17/200 = 8.5% [5.4–13.2%] |
| cappro_l36 | h1 | 0/50 | 26/50 | 0/50 | 0/50 | 26/200 = 13.0% [9.0–18.4%] |
| cappro_l36 | h2 | 0/50 | 3/50 | 0/50 | 0/50 | 3/200 = 1.5% [0.5–4.3%] |
| cappro_l36 | h3 | 1/50 | 17/50 | 1/50 | 0/50 | 19/200 = 9.5% [6.2–14.4%] |
| cappro_l36 | h4 | 1/50 | 1/50 | 0/50 | 0/50 | 2/200 = 1.0% [0.3–3.6%] |
| cappro_l36 | h5 | 1/50 | 4/50 | 3/50 | 0/50 | 8/200 = 4.0% [2.0–7.7%] |
| cappro_l36 | h6 | 0/50 | 1/50 | 0/50 | 1/50 | 2/200 = 1.0% [0.3–3.6%] |
| **cappro_l36_nocap** | **h1** | 10/50 | 12/50 | 0/50 | 0/50 | **22/200 = 11.0% [7.4–16.1%]** |
| **cappro_l36_nocap** | **h2** | 6/50 | 3/50 | 0/50 | 0/50 | **9/200 = 4.5% [2.4–8.3%]** |
| **cappro_l36_nocap** | **h3** | 6/50 | 8/50 | 0/50 | 0/50 | **14/200 = 7.0% [4.2–11.4%]** |

训练任务检查（TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4）：

| 模型 | 条件 | TS1 | TS2 | TO1 | TO2 | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| B0（颜色修正重测） | p1 | 50/50 | 48/50 | 48/50 | 47/50 | 193/200 = 96.5% [93.0–98.3%] |
| pi05lora_l36（d9r42） | p1 | 50/50 | 47/50 | 50/50 | 49/50 | 196/200 = 98.0% [95.0–99.2%] |
| cappro_l36 | h1 | 50/50 | 41/50 | 50/50 | 48/50 | 189/200 = 94.5% [90.4–96.9%] |
| **cappro_l36_nocap** | **h1** | 50/50 | 46/50 | 49/50 | 49/50 | **194/200 = 97.0% [93.6–98.6%]** |

- 别的模型的来源和核对：B0 是 `$CP/outputs/eval/b0/29999/`（`check_b0_29999_{held,train}.json` 0 个问题）；pi05lora_l36 是 d9r42 写的 `$CP/outputs/eval/pi05lora_l36/29999/`（`check_pi05lora_l36_29999_{held,train}.json` 0 个问题）；cappro_l36 是 r5hcz 的 `$CP/outputs/eval/cappro_l36/29999/`。cappro_l36 h1–h6 的核对在 `check_cappro_l36_29999_held_h1-h6.json`（24 个文件，0 个问题），因为 r5hcz 后来跑 T2 的 h7 时 `check_cappro_l36_29999_held.json` 被改写成了 h7 的 8 个文件。训练任务 `check_cappro_l36_29999_train.json` 是 4 个文件，0 个问题。
- 数字本身：nocap 的 h1 合计 22/200，cappro_l36 是 26/200，但分布不同（S1 10 对 0，S2 12 对 26）。nocap 的 h3 是 14/200，h2 是 9/200。nocap 在两个 Object 留出任务上三个条件都是 0/50。训练任务 194/200。报告和统计检验由 r5hcz 的会话做，这里不写 REPORT.md。

## 5. 验收（任务书第 7 节）

| 项 | 结果 | 依据 |
| --- | --- | --- |
| 认领标记已写好，r5hcz 没有重复跑这两个阶段 | 通过 | `$CP/state/stage_train_nocap.done`、`stage_eval_nocap_t2.done` 各一行 `2026-12-03 02:29:37 claimed by t-20261203020019-p5wsv-worker-0 (offload, see PROGRESS_offload_p5wsv.md)`，mtime 02:29:37，之后没变。`pipeline.log` 里 `stage train_nocap: start`、`stage eval_nocap_t2: start` 计数 0；12-03 20:27:52 两个阶段都记为 `offloaded to p5wsv, not run on this host`。r5hcz 的流水线在 12-04 02:00:57 `pipeline finished`。 |
| 第 0 步一致性检查通过 | 通过 | action_loss 0.3535814881324768，和 cappro_l36 的第 0 步逐位相同，和任务书的 0.35358149 相对差 5.3e-9（任务书的值是四舍五入的）。caption_loss 6.986016273498535。 |
| 训到 29999，checkpoint 完整 | 通过 | `run/29999` 有 `_CHECKPOINT_METADATA`、`params`、`train_state`、`assets`（9.1 GB），训练日志 step 29999 `Save Finalize is done`；`10000`、`20000` 也完整，r5hcz 的 `nhat_nocap` 在 01:29:35 用这三个 checkpoint 开始、02:00:57 做完。600 条记录全部有限。 |
| 评测文件齐全，`vid_eval check` 0 个问题 | 通过 | 16 个结果文件（留出 3 条件 × 4 任务，训练 1 × 4），两个 check json 都是 `problems: []`。 |
| 执行记录写完 | 通过 | 主机名、代码版本（第 1 节），命令（第 3、4 节），速度、第 0 步对照、门控变化、loss 曲线（第 3 节），评测表（第 4 节）。 |

## 6. 写过的位置和其他决定

**写过的位置**（都在任务书第 2 节允许的范围内）
- `$CP/checkpoints/cappro_l36_nocap/run/`；`$CP/outputs/eval/cappro_l36_nocap/29999/`（结果 json、`.claim`、每个任务第 0 次试验的视频）；`$CP/logs/m5/cappro_l36_nocap_29999_{held,train}{,.log}`；`$CP/outputs/report/check_cappro_l36_nocap_29999_{held,train}.json`；两个认领标记；`$OF/`；本文件。
- 没有改 `$CP/code` 和任何代码，没有写 REPORT.md、PROGRESS.md、别的标记和别的模型的结果。`$CP/.cache/openpi`、`$CP/.cache/huggingface` 下没有 12-03 02:20 以后改过的文件。
- conda env：`find conda_envs/openpi -newermt "2026-12-03 02:20"` 只找到 `numpydantic/ndarray.pyi` 一个文件，没有装包。它的 mtime 现在是 12-04 01:50:17，我判断不是本机写的：
  - 本机所有进程都带 `$OF/code/cappro_site` 的保护：在 `$OF/env.sh` 下起 Python，`sitecustomize` 来自 `$OF/code/cappro_site`，`numpydantic.meta` 的替身已经注册；
  - 01:50:17 前后本机没有新进程启动，评测进程都是 01:20:32 起的，`$CP` 下 01:49:50–01:50:40 也没有任何文件被写；
  - 这个文件在共享的 conda env 里，PROGRESS.md 记过 B0、video_icl 这类没有保护的进程每次 import 都会重写它（内容是同一段 612 字节的类型存根）。

**其他决定**
- check 的日志写到 `$OF/logs/`，没写流水线用的 `$CP/logs/m5/check_*`，因为后者不在第 2 节允许的范围里（d9r42 也是这样做的）。check 的 json 照写在 `$CP/outputs/report/`。
- 训练结束到评测由 `$OF/eval_nocap_t2.sh` 自动接上（第 3 节），这样会话断开也不耽误评测。
- 画图用仓库里现成的 `contextflow.cappro_trial plot`，没有另写画图代码。
- 评测表里多放了 d9r42 的 pi05lora_l36 p1，因为它也已经出来了，是同一组任务上不看视频的 LoRA 基线。
- `$OF` 下的辅助文件：`monitor.sh`（训练状态，只读）、`eval_nocap_t2.sh`（等待和评测）、`eval_table.py`（结果表，只读）、`figures/`、`logs/`。
