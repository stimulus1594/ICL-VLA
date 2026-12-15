# 任务书：把 CapPro 的两个对照模型挪到别的机器上训练和评测（d9r42：pi05lora_l36；p5wsv：cappro_l36_nocap）

给 t-20261129233922-d9r42 和 t-20261203020019-p5wsv 上的 goal 会话使用，写于 2026-12-03。两台机器各开一个会话，各做一个模型，互不依赖。

路径记法：
- `$ZW=/high_perf_store3/users/fuhu/zero-wam`
- `$CP=$ZW/cappro`（CapPro 项目目录）
- `$OF=$CP/offload/<机器>`，`<机器>` 是 `d9r42` 或 `p5wsv`（本会话自己的目录）

## 0. 目标

CapPro 复现的项目任务书是 `$CP/GOAL.md`。r5hcz 上有一条流水线 `contextflow/cappro_pipeline.py`，要依次训练和评测三个模型，每个都用 8 张卡：
- `cappro_l36`：正在训练，预计 12-03 18:10 左右训完；
- `pi05lora_l36`：不看视频的 LoRA 基线，约 10 小时；
- `cappro_l36_nocap`：去掉 caption 损失，约 23 小时。

本任务把后两个分别放到 d9r42 和 p5wsv 上同时训练和评测。这样两个 T1 模型全部训完、评测完的时间提前约 10 小时，T2 提前约 1 天。

| 角色 | 机器 | 模型 | 接手的流水线阶段 | 评测条件 |
|---|---|---|---|---|
| A | d9r42 | `pi05lora_l36` | `train_lora`、`eval_lora_t1` | 留出任务和训练任务检查都跑 p1 |
| B | p5wsv | `cappro_l36_nocap` | `train_nocap`、`eval_nocap_t2` | 留出任务跑 h1、h2、h3，训练任务检查跑 h1 |

要求：代码、配置、数据、配方、评测协议都和 r5hcz 完全相同，结果写到 r5hcz 流水线本来要写的位置。r5hcz 的会话写 REPORT.md 时会直接读这些结果。

**完成标准**：
- 第 7 节的验收全部通过。
- checkpoint 29999 和评测结果齐全，核对 0 个问题。
- 本机的执行记录写完：角色 A 写 `$CP/PROGRESS_offload_d9r42.md`，角色 B 写 `$CP/PROGRESS_offload_p5wsv.md`。

## 1. 背景

- 两个模型的定义在 `$CP/GOAL.md` 第 6 节，评测条件在第 7 节。配置、测速和单元测试的结果在 `$CP/PROGRESS.md` 的 M3。
- **配置**：在 `contextflow/cappro_config.py` 里。
  - `pi05lora_l36` 和 CapPro 用同一个模型类、同样的 LoRA，只是 `use_support_context=False`、`use_caption_supervision=False`。
  - `cappro_l36_nocap` 只把 `caption_loss_weight` 设成 0。
  - 配方都和 B0 相同：batch 32，30k 步，cosine 学习率，不用 EMA，seed 42。
- **r5hcz 的流水线**：
  - 阶段依次是 `train_cappro` → `eval_cappro_t1` → `train_lora` → `eval_lora_t1` → `eval_cappro_t2` → `train_nocap` → `eval_nocap_t2`。
  - 每个阶段开始前看一下 `$CP/state/stage_<阶段>.done`，存在就跳过。本任务就是靠这个标记接手（第 4 节）。
- **r5hcz 实测的速度**（8 卡数据并行，batch 32）：`pi05lora_l36` 每步 1.20 秒，30k 步约 10.0 小时；`cappro_l36` 每步 2.75 秒，nocap 应该差不多，约 23 小时。

## 2. 规则

- **只写这些地方**：
  - 本角色模型的 checkpoint 目录 `$CP/checkpoints/<配置>/run/`；
  - 本角色模型的评测结果和核对：`$CP/outputs/eval/<配置>/29999/`、`$CP/logs/m5/<配置>_29999_*`、`$CP/outputs/report/check_<配置>_29999_{held,train}.json`；
  - 第 4 节的两个认领标记；
  - 本会话的目录 `$OF/` 和本机的执行记录 `$CP/PROGRESS_offload_<机器>.md`。
- **不写**：
  - `$CP/code`，这是 r5hcz 正在用的仓库；
  - `$CP/PROGRESS.md`、`$CP/GOAL*.md`、`$CP/data`、`$CP/state` 里别的标记，以及别的模型的 checkpoint 和结果；
  - `$CP/GOAL.md` 第 2 节列出的只读目录。
- **不改代码。** 把 `$CP/code` 的 tag `cappro_m3` 克隆一份到 `$OF/code`，只读使用。r5hcz 正在训练的就是这个版本。
  - 我核对过：HEAD（e1876d4）和 `cappro_m3` 在训练、数据、配置、模型、策略和评测相关的文件上没有差别，e1876d4 只加了报告和离线 N̂ 的代码。
  - 训练读的 `$CP/data/captions` 和 `$CP/data/phases/phases.json` 在 r5hcz 开始训练之前就写好了，之后没有改过。
- **工程约定**：
  - 不往 `$ZW/conda_envs` 里装包。
  - 后台任务一律用 `setsid nohup <命令> >> <日志> 2>&1 < /dev/null &` 启动。
  - 运行时设 `PYTHONDONTWRITEBYTECODE=1`。git 命令用绝对路径。
- 不编数字。

## 3. 环境

- **机器**：记下 `hostname`，确认 8 张卡空闲：每张显存占用低于 4 GB，没有别的计算进程。
- **代码**：
  ```bash
  mkdir -p /high_perf_store3/users/fuhu/zero-wam/cappro/offload/<机器>
  git clone /high_perf_store3/users/fuhu/zero-wam/cappro/code /high_perf_store3/users/fuhu/zero-wam/cappro/offload/<机器>/code
  git -C /high_perf_store3/users/fuhu/zero-wam/cappro/offload/<机器>/code checkout --detach cappro_m3
  ```
  openpi 合并树 `third_party/openpi` 在仓库里，会一起克隆下来。
- **环境脚本** `$OF/env.sh`：照 `$CP/env.sh` 抄，改两处。
  1. PYTHONPATH 和 `ICL_CODE` 里所有的 `$CP_ROOT/code` 换成 `$OF/code`，包括 `cappro_site` 和 `third_party/openpi`。
  2. `JAX_COMPILATION_CACHE_DIR`、`TMPDIR`、`XDG_CACHE_HOME`、`CUDA_CACHE_PATH`、`MPLCONFIGDIR` 换到 `$OF/.cache/` 下，不和别的机器共用。

  `CP_ROOT` 不改，这样数据、checkpoint 和结果都还在 `$CP` 下。`OPENPI_DATA_HOME`、`HF_HOME` 可以照旧指 `$CP/.cache`，只读。
- **核对**：
  - `JAX_PLATFORMS=cpu python -m contextflow.cappro_envcheck`：模块都能导入，`contextflow` 和 `openpi` 都来自 `$OF/code`。
  - `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7`：8 张卡的像素和都要和 r5hcz 的 `$CP/outputs/report/render_check.json` 相同，俯视 17989059，腕部 18617173。p5wsv 是新机器，这一项尤其要做。

## 4. 认领（第一步，在训练之前做）

1. 检查本角色的两个标记还不存在。再看 r5hcz 的 `$CP/logs/pipeline.log`，确认里面还没有这两个阶段的 `stage <阶段>: start`。如果已经开始了，停下来问我。
2. 写标记。每个文件一行：`<UTC 时间> claimed by <hostname> (offload, see PROGRESS_offload_<机器>.md)`。
   - 角色 A：`$CP/state/stage_train_lora.done`、`$CP/state/stage_eval_lora_t1.done`。
   - 角色 B：`$CP/state/stage_train_nocap.done`、`$CP/state/stage_eval_nocap_t2.done`。
3. 写完再看一遍 `pipeline.log` 和 `$CP/state`，确认 r5hcz 没有同时开始这两个阶段。

r5hcz 的流水线到这两个阶段时会因为标记存在而跳过。我会另外通知 r5hcz 的会话。

## 5. 训练

- **命令**：和 r5hcz 流水线的 `train()` 完全相同（`$OF/code/contextflow/cappro_pipeline.py` 第 63–80 行），只是从 `$OF/code` 运行：
  ```bash
  source $OF/env.sh; cd $OF/code
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    python -m contextflow.cappro_train --config <配置> --exp_name run --fsdp_devices 1 --overwrite
  ```
  日志写 `$OF/logs/train_<配置>.log`。中断以后把 `--overwrite` 换成 `--resume` 接着训。
- **开始前**：确认 `$CP/checkpoints/<配置>/run` 不存在。`pi05lora_l36` 下面现在只有测速用的 `speed_4gpu_fsdp4` 和 `speed_8gpu_dp` 两个目录，不要动。
- **第 0 步一致性检查**（必须做）：第 0 步的 `action_loss` 要和参照值相同，相对差小于 1e-3，写出实际值。第 0 步还没有任何参数更新，所以只要配置、种子、batch 和数据相同，值就应该一样。
  - `pi05lora_l36`：参照是 r5hcz 测速时的第 0 步 0.08124876，在 `$CP/checkpoints/pi05lora_l36/speed_8gpu_dp/metrics.jsonl`。同一个配置、同一个种子、同样的 batch。
  - `cappro_l36_nocap`：参照是 `cappro_l36` 正式训练的第 0 步 0.35358149，在 `$CP/checkpoints/cappro_l36/run/metrics.jsonl`。两者只差 caption 损失的权重，初始化和数据顺序相同。caption_loss 照样会记下来（权重为 0），第 0 步应该等于 6.986016。
- **测速**：记下前 200 步每步的秒数，和 r5hcz 的 1.20 秒、2.75 秒比。慢 20% 以上要查原因，比如有没有别的进程。
- **过程中**：每 2,000 步看一次 loss 是否有限。`cappro_l36_nocap` 的门控 tanh(γ) 要记下来：没有 caption 损失时门控怎么变，本身也是结果。
- 训完画 loss 曲线，存到 `$OF/figures/`：action loss，caption loss 和准确率（只有 nocap 有），门控值（只有 nocap 有）。

## 6. 评测

照 r5hcz 流水线的 `eval_lora_t1`、`eval_nocap_t2`（同一个文件第 118–135 行），从 `$OF/code` 运行。协议都由 `vid_eval` 决定：颜色修正，每个任务 50 次，初始状态 0–49，seed 7，每 5 步重规划。

- **角色 A**：
  ```bash
  python -m contextflow.vid_eval run --policy cappro --config pi05lora_l36 \
    --checkpoint $CP/checkpoints/pi05lora_l36/run/29999 \
    --out_root $CP/outputs/eval/pi05lora_l36/29999/held --log_dir $CP/logs/m5/pi05lora_l36_29999_held \
    --conds p1 --tasks held --gpus 0,1,2,3 --per_gpu 3
  ```
  训练任务检查也一样跑一遍：`--tasks train`，`--gpus 4,5,6,7`，目录名里的 `held` 换成 `train`。
- **角色 B**：`--config cappro_l36_nocap`，留出任务用 `--conds h1,h2,h3 --tasks held --gpus 0,1,2,3,4,5`，训练任务检查用 `--conds h1 --tasks train --gpus 6,7`。
- **核对**：再跑 `python -m contextflow.vid_eval check`，写 `$CP/outputs/report/check_<配置>_29999_<held|train>.json`，要求 0 个问题。参数照流水线的 `eval_stage`。
- **记录**：每个任务的成功次数和合计写进本机的执行记录，并和已有结果并排：
  - B0 用颜色修正重测的 p1：留出任务 27/200，训练任务 193/200；
  - `cappro_l36` 的结果出来以后也放进去。
- 不写 REPORT.md，那是 r5hcz 会话的事。

## 7. 验收

- 认领标记已写好，r5hcz 没有重复跑这两个阶段。
- 第 0 步一致性检查通过。
- 训到 29999，checkpoint 完整。
- 评测文件齐全，`vid_eval check` 0 个问题。
- 本机的执行记录写完：主机名、代码版本、命令、速度、第 0 步对照、loss 曲线、评测表。

## 8. 什么时候停下来问我

- GPU 被别的任务占着。
- 认领时发现标记已经存在，或者 r5hcz 已经开始了这个阶段。
- 第 0 步一致性检查对不上，而且查不出原因。
- 渲染自检和 r5hcz 不同。
- loss 出现 NaN。
- 要完成任务就必须改代码，或者往只读的地方写文件。

其他决定自己做，写进本机的执行记录。

## 附：goal 文本

**d9r42**（角色 A）：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cappro/GOAL_offload.md 做角色 A（本机 d9r42，模型 pi05lora_l36）：检查 8 卡空闲和渲染自检；把 cappro/code 的 tag cappro_m3 克隆到 cappro/offload/d9r42/code，照第 3 节写 env.sh；先按第 4 节写认领标记 stage_train_lora.done 和 stage_eval_lora_t1.done（写之前确认 r5hcz 的流水线还没开始这两个阶段）；按第 5 节用和 r5hcz 完全相同的命令训练 pi05lora_l36 到 29999，第 0 步 action_loss 要和参照值 0.08124876 一致；按第 6 节评测 p1（留出任务和训练任务检查）并跑 vid_eval check。完成标准：第 7 节的验收全部通过。执行记录只写 cappro/PROGRESS_offload_d9r42.md。只写第 2 节允许的位置，不改 cappro/code 和任何代码，不写 REPORT.md，不往 conda_envs 装包。遇到第 8 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```

**p5wsv**（角色 B）：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/cappro/GOAL_offload.md 做角色 B（本机 p5wsv，模型 cappro_l36_nocap）：检查 8 卡空闲和渲染自检（新机器，像素和必须和 r5hcz 相同）；把 cappro/code 的 tag cappro_m3 克隆到 cappro/offload/p5wsv/code，照第 3 节写 env.sh；先按第 4 节写认领标记 stage_train_nocap.done 和 stage_eval_nocap_t2.done（写之前确认 r5hcz 的流水线还没开始这两个阶段）；按第 5 节用和 r5hcz 完全相同的命令训练 cappro_l36_nocap 到 29999，第 0 步 action_loss 要和 cappro_l36 的 0.35358149 一致，并记下门控值的变化；按第 6 节评测留出任务的 h1、h2、h3 和训练任务的 h1，并跑 vid_eval check。完成标准：第 7 节的验收全部通过。执行记录只写 cappro/PROGRESS_offload_p5wsv.md。只写第 2 节允许的位置，不改 cappro/code 和任何代码，不写 REPORT.md，不往 conda_envs 装包。遇到第 8 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
