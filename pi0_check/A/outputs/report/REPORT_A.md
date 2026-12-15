# pi0_check A：官方代码训的两个只给指令的 π0（A32、A40）

生成：2026-12-06 06:36:54 UTC，t-20261202200040-r5hcz-worker-0，`python -m pc_report report`（`$PA` 版本 `pc_a_m1-5-g149cd9c`）。所有数字都由 `lib/pc_numbers.py` 从 `outputs/` 下的结果文件算出，汇总在 `outputs/report/numbers.json`（每格附结果文件路径），核对在 `outputs/report/checks.json`。执行记录见 `PROGRESS.md`。

## 要点

- **A32**（32 个训练任务，论文 S1.2 的配方）第 29999 步 Object 38/100（Wilson 95% [29, 48]），论文 63/100：低于论文。逐个任务：S1 31/50 对 26（和论文一致），S2 6/50 对 0（高于论文），O1 7/50 对 23（低于论文），O2 31/50 对 40（低于论文）。
- **A40**（全部 40 个任务，训练里见过留出任务）Object 99/100（[95, 100]），论文 63/100：高于论文；对 A32 差 +61，不一致的对 61 / 0，p = 8.7e-19，判定 **高于**。
- 训练门槛（TS1 + TS2 + TO1 + TO2 ≥ 140/200）：A32 192/200（通过），A40 192/200（通过）。
- 中间检查点（只作补充）：A32 的 Object 随训练下降，10000 步 71、20000 步 48、29999 步 38（/100）；A40 10000 步 96、20000 步 97、29999 步 99。
- 去向（第一次合夹爪时离谁最近，最常见的一类，/50）：A32 O1：true 奶油奶酪 39，butter 牛奶 46，empty 奶油奶酪 45（butter 时离黄油最近 0/50）；A32 O2：true 番茄酱罐 47，butter 牛奶 50，empty 番茄酱罐 40（butter 时离黄油最近 0/50）；A40 O1：true 牛奶 50，butter 牛奶 50，empty 牛奶 32（butter 时离黄油最近 0/50）；A40 O2：true 番茄酱罐 50，butter 牛奶 48，empty 番茄酱罐 35（butter 时离黄油最近 0/50）。第 6 节两条规则（按物体名找目标、不看物体名）在这四格都不成立，照实写在第 5 节。
- 官方客户端对我们的客户端（A32）：Object 34 对 38/100（p = 0.57，没有明显差别），4 个留出任务 69 对 75/200（p = 0.49，没有明显差别；按第 6 节的阈值读）。

## 0. 设置

- 官方代码：`$CO/code_official` 提交 `c6dee891f0afd520aec5a8869891e9b06b99f856`，只读，没有改动；外挂模块在 `$PA/lib`。训练环境 `$CO/tools/fallback_env`（`/high_perf_store3/users/fuhu/zero-wam/cf_official/tools/fallback_env/bin/python`），`env_train.sh`。
- 训练开始时 `$PA` 的版本：pc_a32 `pc_a_m1`、pc_a40 `pc_a_m1`。
- 两个配置都从官方 `pi0_libero_without_delta` 用 `dataclasses.replace` 派生（`lib/pc_configs.py`），和它相比只改了下面这些字段（`outputs/report/config_diff.json`）：

**pc_a40 对 pi0_libero_without_delta**

| 字段 | 前者 | 后者 |
|---|---|---|
| `name` | `'pi0_libero_without_delta'` | `'pc_a40'` |
| `exp_name` | `tyro.MISSING` | `'run'` |
| `weight_loader.params_path` | `'s3://openpi-assets/checkpoints/pi0_base/params'` | `'/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params'` |
| `ema_decay` | `0.99` | `None` |
| `data.base_config.local_files_only` | `False` | `True` |
| `assets_base_dir` | `'./assets'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/assets'` |
| `checkpoint_base_dir` | `'./checkpoints'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/checkpoints'` |
| `num_workers` | `2` | `16` |
| `keep_period` | `5000` | `10000` |
| `wandb_enabled` | `True` | `False` |

**pc_a32 对 pi0_libero_without_delta**

| 字段 | 前者 | 后者 |
|---|---|---|
| `name` | `'pi0_libero_without_delta'` | `'pc_a32'` |
| `exp_name` | `tyro.MISSING` | `'run'` |
| `weight_loader.params_path` | `'s3://openpi-assets/checkpoints/pi0_base/params'` | `'/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params'` |
| `ema_decay` | `0.99` | `None` |
| `data.base_config.local_files_only` | `False` | `True` |
| `data.remove_task_list` | `None` | `['put the white mug on the plate and put the chocolate pudding to the right of the plate',…` |
| `data.episode_json_path` | `None` | `'/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero/meta…` |
| `assets_base_dir` | `'./assets'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/assets'` |
| `checkpoint_base_dir` | `'./checkpoints'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/checkpoints'` |
| `num_workers` | `2` | `16` |
| `keep_period` | `5000` | `10000` |
| `wandb_enabled` | `True` | `False` |

**pc_a32 对官方 pi0_libero_heldout**

| 字段 | 前者 | 后者 |
|---|---|---|
| `name` | `'pi0_libero_heldout'` | `'pc_a32'` |
| `exp_name` | `tyro.MISSING` | `'run'` |
| `weight_loader.params_path` | `'s3://openpi-assets/checkpoints/pi0_base/params'` | `'/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params'` |
| `ema_decay` | `0.99` | `None` |
| `assets_base_dir` | `'./assets'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/assets'` |
| `checkpoint_base_dir` | `'./checkpoints'` | `'/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/checkpoints'` |
| `num_train_steps` | `20000` | `30000` |
| `keep_period` | `5000` | `10000` |
| `wandb_enabled` | `True` | `False` |

**pc_a40 对 pc_a32（a = pc_a40，b = pc_a32）**

| 字段 | 前者 | 后者 |
|---|---|---|
| `name` | `'pc_a40'` | `'pc_a32'` |
| `data.remove_task_list` | `None` | `['put the white mug on the plate and put the chocolate pudding to the right of the plate',…` |
| `data.episode_json_path` | `None` | `'/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero/meta…` |

`pi0_libero_heldout` 和 pc_a32 的数据配置完全相同（同样去掉 8 个任务、`local_files_only=True`），差别只在 20k 步和 EMA 0.99（本任务按论文 S1.2 用 30k 步、不用 EMA）。

**归一化统计量**

- 训练用的统计量是官方 `scripts/compute_norm_stats.py` 的 `main(config_name)` 在默认参数（`use_delta_joint_actions=True`）下的输出：派生配置在进程里注册后直接调用它（老路径，逐帧解码图像），写到 `$PA/assets/<配置>/physical-intelligence/libero/norm_stats.json`（训练时读这里，并存进每个检查点的 `assets/`）。
- 快速路径 `openpi.training.libero_norm_stats` 和老路径在一个 8 条示范（1467 帧）的子集上不是逐位相同（`outputs/norm_stats/subset_check.json`）：不同的只有 state.q99（最大差 0.0005）。两条路径取到的样本逐位相同，差别在累加器：`SparseRunningStats` 把 float32 的值和 float64 标量 `edges[-1]` 比较，NumPy 1.26 按 float32 比较，于是每一维第一个值被放进最后一个直方图格（`RunningStats` 的 `np.histogram` 放在中间格），之后最小值变小时这个计数被丢掉。所以按第 3.4 节没有用快速路径。
- pc_a32：老路径 59 分钟；快速路径 108 秒；全量数据上两者逐位相同（`outputs/norm_stats/full_check_pc_a32.json`）。
- pc_a40：老路径 79 分钟；快速路径 135 秒；全量数据上两者逐位相同（`outputs/norm_stats/full_check_pc_a40.json`）。
- A32 的统计量和 ContextFlow_run1（`19999/assets/physical-intelligence/libero/norm_stats.json`，训练任务相同）逐项比：最大差 0.0846（`outputs/report/norm_stats_compare.json`）。各数组的最大差：state.mean 0.0239，state.std 0.076，state.q01 0.0337，state.q99 0.0835，actions.mean 0.0286，actions.std 0.0755，actions.q01 0.0846，actions.q99 0.0427。
- 第 4 维（下标 3）均值：A32 state 2.9484、actions -2.9470；run1 state 2.9723、actions -2.9716（动作统计量按 delta 算，训练却用绝对动作，和论文作者的流程相同）。
- A40（全部 40 个任务）对 run1：state.mean, state.std, actions.mean, actions.std 逐位相同；state.q01 最大差 8.3e-08，state.q99 最大差 6.4e-07，actions.q01 最大差 1.2e-07，actions.q99 最大差 2.1e-07。run1 的统计量和 A40 的几乎一样、和 A32 的不一样，说明官方 run1 的统计量是用包括 8 个留出任务在内的全部 1693 条示范算的（第 7 节）。

**训练**

| 模型 | 开始（UTC） | 第 0 步 loss | 最后记录的步 | 第 0 步到最后记录的时长 | s/步（1000 步以后） | 每卡显存峰值 | 保存的检查点 |
|---|---|---|---|---|---|---|---|
| pc_a32 | 2026-12-05 07:51:49 | 1.9658 | 29900 | 21.4 h | 2.573 | 51.6 GiB | 10000, 20000, 29999 |
| pc_a40 | 2026-12-05 07:51:49 | 2.5659 | 29900 | 21.4 h | 2.572 | 51.6 GiB | 10000, 20000, 29999 |

每 1000 步的 loss（官方日志在该步打印的值 = 最近 100 步的平均；`outputs/train/<配置>/run/metrics.jsonl`）：

| 步 | pc_a32 | pc_a40 |
|---|---|---|
| 1000 | 0.0380 | 0.0392 |
| 2000 | 0.0323 | 0.0335 |
| 3000 | 0.0309 | 0.0318 |
| 4000 | 0.0296 | 0.0301 |
| 5000 | 0.0286 | 0.0289 |
| 6000 | 0.0270 | 0.0276 |
| 7000 | 0.0271 | 0.0281 |
| 8000 | 0.0251 | 0.0262 |
| 9000 | 0.0252 | 0.0261 |
| 10000 | 0.0248 | 0.0251 |
| 11000 | 0.0225 | 0.0241 |
| 12000 | 0.0225 | 0.0239 |
| 13000 | 0.0212 | 0.0232 |
| 14000 | 0.0197 | 0.0217 |
| 15000 | 0.0192 | 0.0218 |
| 16000 | 0.0180 | 0.0201 |
| 17000 | 0.0170 | 0.0194 |
| 18000 | 0.0166 | 0.0180 |
| 19000 | 0.0158 | 0.0172 |
| 20000 | 0.0149 | 0.0163 |
| 21000 | 0.0130 | 0.0153 |
| 22000 | 0.0123 | 0.0149 |
| 23000 | 0.0120 | 0.0143 |
| 24000 | 0.0111 | 0.0132 |
| 25000 | 0.0107 | 0.0123 |
| 26000 | 0.0102 | 0.0119 |
| 27000 | 0.0098 | 0.0113 |
| 28000 | 0.0091 | 0.0111 |
| 29000 | 0.0085 | 0.0105 |
| 29900 | 0.0083 | 0.0102 |

测速（两个训练同时跑，各 200 步，`outputs/train/speed_speed.json`）：pc_a32 2.574 s/步（第 20–190 步），显存峰值 51.6 GiB；pc_a40 2.576 s/步（第 20–190 步），显存峰值 51.6 GiB。

**环境核对**

- 渲染自检（`outputs/report/render_check.json`）：8 张卡的像素和都是 17989059 / 18617173，`all_identical` = True。
- LeRobot 数据集只读（`outputs/report/lerobot_check_m1_end.json`，2026-12-05 08:00:21）：`meta/`、`data/` 下比 2026-12-04 16:00:00 UTC 新的文件 0 个；1703 个条目的列表（大小、修改时间）和第一次读数据之前的列表相同。
- LeRobot 数据集只读（`outputs/report/lerobot_check_m2_end.json`，2026-12-06 05:27:32）：`meta/`、`data/` 下比 2026-12-04 16:00:00 UTC 新的文件 0 个；1703 个条目的列表（大小、修改时间）和第一次读数据之前的列表相同。
- LeRobot 数据集只读（`outputs/report/lerobot_check_m3_end.json`，2026-12-06 06:35:14）：`meta/`、`data/` 下比 2026-12-04 16:00:00 UTC 新的文件 0 个；1703 个条目的列表（大小、修改时间）和第一次读数据之前的列表相同。

## 1. 成功率（每格 50 次，括号里是 Wilson 95% 区间）

| 模型 | 检查点 | S1 | S2 | O1 | O2 | Spatial | Object | 4 个留出任务 |
|---|---|---|---|---|---|---|---|---|
| A32 | 10000 | 35/50 (70%, [56, 81]) | 8/50 (16%, [8, 29]) | 33/50 (66%, [52, 78]) | 38/50 (76%, [63, 86]) | 43/100 (43%, [34, 53]) | 71/100 (71%, [61, 79]) | 114/200 (57%, [50, 64]) |
| A32 | 20000 | 31/50 (62%, [48, 74]) | 0/50 (0%, [0, 7]) | 9/50 (18%, [10, 31]) | 39/50 (78%, [65, 87]) | 31/100 (31%, [23, 41]) | 48/100 (48%, [38, 58]) | 79/200 (40%, [33, 46]) |
| A32 | 29999 | 31/50 (62%, [48, 74]) | 6/50 (12%, [6, 24]) | 7/50 (14%, [7, 26]) | 31/50 (62%, [48, 74]) | 37/100 (37%, [28, 47]) | 38/100 (38%, [29, 48]) | 75/200 (38%, [31, 44]) |
| A40 | 10000 | 49/50 (98%, [90, 100]) | 43/50 (86%, [74, 93]) | 49/50 (98%, [90, 100]) | 47/50 (94%, [84, 98]) | 92/100 (92%, [85, 96]) | 96/100 (96%, [90, 98]) | 188/200 (94%, [90, 97]) |
| A40 | 20000 | 49/50 (98%, [90, 100]) | 46/50 (92%, [81, 97]) | 49/50 (98%, [90, 100]) | 48/50 (96%, [87, 99]) | 95/100 (95%, [89, 98]) | 97/100 (97%, [92, 99]) | 192/200 (96%, [92, 98]) |
| A40 | 29999 | 47/50 (94%, [84, 98]) | 47/50 (94%, [84, 98]) | 50/50 (100%, [93, 100]) | 49/50 (98%, [90, 100]) | 94/100 (94%, [88, 97]) | 99/100 (99%, [95, 100]) | 193/200 (96%, [93, 98]) |
| 论文 π0 | 30k | 26/50 | 0/50 | 23/50 | 40/50 | 26/100 | 63/100 | 89/200 |

论文的数来自 `/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/GOAL.md` 第 49 行（百分比乘 50，副本 `outputs/report/paper_values.json`）。

**训练任务（第 29999 步，门槛 TS1 + TS2 + TO1 + TO2 ≥ 140/200）**

| 模型 | TS1 | TS2 | TO1 | TO2 | 合计 | 门槛 |
|---|---|---|---|---|---|---|
| A32 | 50/50 (100%, [93, 100]) | 42/50 (84%, [71, 92]) | 50/50 (100%, [93, 100]) | 50/50 (100%, [93, 100]) | 192/200 | 通过 |
| A40 | 50/50 (100%, [93, 100]) | 48/50 (96%, [87, 99]) | 46/50 (92%, [81, 97]) | 48/50 (96%, [87, 99]) | 192/200 | 通过 |

## 2. 和论文比（第 29999 步；论文值落在 Wilson 95% 区间里算一致）

| 模型 | S1 | S2 | O1 | O2 | Spatial | Object |
|---|---|---|---|---|---|---|
| A32 | 31/50 对 26：和论文一致 | 6/50 对 0：高于论文 | 7/50 对 23：低于论文 | 31/50 对 40：低于论文 | 37/100 对 26：高于论文 | 38/100 对 63：低于论文 |
| A40 | 47/50 对 26：高于论文 | 47/50 对 0：高于论文 | 50/50 对 23：高于论文 | 49/50 对 40：高于论文 | 94/100 对 26：高于论文 | 99/100 对 63：高于论文 |

## 3. A40 对 A32（按（任务，初始状态）配对，双侧精确 McNemar；判定规则见任务书第 6 节）

| 检查点 | 范围 | A40 | A32 | 差 | A40 成 A32 败 | A32 成 A40 败 | p | 判定 |
|---|---|---|---|---|---|---|---|---|
| 10000 | Object | 96/100 | 71/100 | +25 | 27 | 2 | 1.6e-06 | 高于 |
| 10000 | Spatial | 92/100 | 43/100 | +49 | 50 | 1 | 4.6e-14 | 高于 |
| 10000 | held4 | 188/200 | 114/200 | +74 | 77 | 3 | 1.4e-19 | 高于 |
| 20000 | Object | 97/100 | 48/100 | +49 | 50 | 1 | 4.6e-14 | 高于 |
| 20000 | Spatial | 95/100 | 31/100 | +64 | 64 | 0 | 1.1e-19 | 高于 |
| 20000 | held4 | 192/200 | 79/200 | +113 | 114 | 1 | 5.6e-33 | 高于 |
| 29999 | Object | 99/100 | 38/100 | +61 | 61 | 0 | 8.7e-19 | 高于 |
| 29999 | Spatial | 94/100 | 37/100 | +57 | 58 | 1 | 2.1e-16 | 高于 |
| 29999 | held4 | 193/200 | 75/200 | +118 | 119 | 1 | 1.8e-34 | 高于 |

主指标是第 29999 步 Object（O1 + O2，100 对）；Spatial、4 个任务合计和中间检查点只作补充。

## 4. 官方客户端对我们的客户端（A32，第 29999 步，都开颜色修正）

官方客户端：`code_official/examples/libero/main.py` 不改，在我们的环境里用 runpy 运行（`lib/pc_official_client.py`），每个套件一个服务端进程跑完 10 个任务 × 50 次；我们的客户端：每格一个新服务端，`libero_icl.eval_libero.run_task` 加 `layout_eval --perturb none`。两边的请求对同一观测逐位相同（`tests/test_client.py`），差别在一个进程里连续测多个任务时随机数序列接着往下走。

| 任务 | 官方客户端 | 我们的客户端 | 官方成我们败 | 我们成官方败 | p |
|---|---|---|---|---|---|
| S1（libero_spatial 3） | 32/50 | 31/50 | 9 | 8 | 1 |
| S2（libero_spatial 8） | 3/50 | 6/50 | 2 | 5 | 0.45 |
| O1（libero_object 7，牛奶） | 4/50 | 7/50 | 3 | 6 | 0.51 |
| O2（libero_object 5，番茄酱罐） | 30/50 | 31/50 | 9 | 10 | 1 |
| TS1（libero_spatial 6） | 49/50 | 50/50 | 0 | 1 | 1 |
| TS2（libero_spatial 4） | 44/50 | 42/50 | 6 | 4 | 0.75 |
| TO1（libero_object 9，橙汁） | 49/50 | 50/50 | 0 | 1 | 1 |
| TO2（libero_object 4，番茄酱瓶） | 50/50 | 50/50 | 0 | 0 | 1 |
| held4 | 69/200 | 75/200 | 23 | 29 | 0.49 |
| train4 | 192/200 | 192/200 | 6 | 6 | 1 |
| Object | 34/100 | 38/100 | 12 | 16 | 0.57 |
| Spatial | 35/100 | 37/100 | 11 | 13 | 0.84 |

按第 6 节两个模型比较的阈值读（这里是同一个模型的两种客户端；差 = 官方减我们）：held4 没有明显差别（差 -6），train4 没有明显差别（差 +0），Object 没有明显差别（差 -4），Spatial 没有明显差别（差 -2）。

| 套件 | 全部 10 个任务 | 8 个训练任务 | 2 个留出任务 | 文件 |
|---|---|---|---|---|
| libero_spatial | 408/500 | 373/400 | 35/100 | `outputs/eval/official_client/a32/libero_spatial.json` |
| libero_object | 424/500 | 390/400 | 34/100 | `outputs/eval/official_client/a32/libero_object.json` |

官方客户端每个任务的成功次数：

| 套件 | task_id | 任务 | 成功 |
|---|---|---|---|
| libero_spatial | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 50/50 |
| libero_spatial | 1 | pick up the black bowl next to the ramekin and place it on the plate | 50/50 |
| libero_spatial | 2 | pick up the black bowl from table center and place it on the plate | 50/50 |
| libero_spatial | 3 | pick up the black bowl on the cookie box and place it on the plate | 32/50 |
| libero_spatial | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 44/50 |
| libero_spatial | 5 | pick up the black bowl on the ramekin and place it on the plate | 32/50 |
| libero_spatial | 6 | pick up the black bowl next to the cookie box and place it on the plate | 49/50 |
| libero_spatial | 7 | pick up the black bowl on the stove and place it on the plate | 49/50 |
| libero_spatial | 8 | pick up the black bowl next to the plate and place it on the plate | 3/50 |
| libero_spatial | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 49/50 |
| libero_object | 0 | pick up the alphabet soup and place it in the basket | 47/50 |
| libero_object | 1 | pick up the cream cheese and place it in the basket | 49/50 |
| libero_object | 2 | pick up the salad dressing and place it in the basket | 50/50 |
| libero_object | 3 | pick up the bbq sauce and place it in the basket | 47/50 |
| libero_object | 4 | pick up the ketchup and place it in the basket | 50/50 |
| libero_object | 5 | pick up the tomato sauce and place it in the basket | 30/50 |
| libero_object | 6 | pick up the butter and place it in the basket | 50/50 |
| libero_object | 7 | pick up the milk and place it in the basket | 4/50 |
| libero_object | 8 | pick up the chocolate pudding and place it in the basket | 48/50 |
| libero_object | 9 | pick up the orange juice and place it in the basket | 49/50 |

## 5. 去向（第 29999 步，O1、O2，三种指令）

第一次合夹爪时离夹爪最近的物体（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独一类）、抓起过的物体（`lifted`）、最后在篮子里的物体（`goal_predicates.at_end`），每格 50 次。

**A32，O1（libero_object 7，牛奶）**（目标 牛奶（`milk_1`））

| 指令 | 第一次合夹爪时最近 | 抓起过 | 进了篮子 |
|---|---|---|---|
| true | 奶油奶酪 39，牛奶 11 | 奶油奶酪 33，牛奶 8 | 奶油奶酪 22，牛奶 7 |
| butter | 牛奶 46，奶油奶酪 4 | 牛奶 27 | 牛奶 14 |
| empty | 奶油奶酪 45，牛奶 2，番茄酱罐 1，没合上 1，巧克力布丁 1 | 奶油奶酪 20，番茄酱罐 1，巧克力布丁 1 | 奶油奶酪 13，番茄酱罐 1 |

判定：**其他（照实写）**（true 时离目标最近 11/50，butter 时离黄油最近 0/50；三种指令下最常去的：true 奶油奶酪 39，butter 牛奶 46，empty 奶油奶酪 45，奶油奶酪 的比例两两最大相差 82.0 个百分点）。

**A32，O2（libero_object 5，番茄酱罐）**（目标 番茄酱罐（`tomato_sauce_1`））

| 指令 | 第一次合夹爪时最近 | 抓起过 | 进了篮子 |
|---|---|---|---|
| true | 番茄酱罐 47，没合上 2，橙汁 1 | 番茄酱罐 38 | 番茄酱罐 31 |
| butter | 牛奶 50 | 牛奶 39 | 牛奶 32 |
| empty | 番茄酱罐 40，牛奶 6，橙汁 3，没合上 1 | 番茄酱罐 5，牛奶 5 | 番茄酱罐 5，牛奶 3 |

判定：**其他（照实写）**（true 时离目标最近 47/50，butter 时离黄油最近 0/50；三种指令下最常去的：true 番茄酱罐 47，butter 牛奶 50，empty 番茄酱罐 40，番茄酱罐 的比例两两最大相差 94.0 个百分点）。

**A40，O1（libero_object 7，牛奶）**（目标 牛奶（`milk_1`））

| 指令 | 第一次合夹爪时最近 | 抓起过 | 进了篮子 |
|---|---|---|---|
| true | 牛奶 50 | 牛奶 50 | 牛奶 50 |
| butter | 牛奶 50 | 牛奶 43 | 牛奶 39 |
| empty | 牛奶 32，奶油奶酪 13，没合上 5 | 牛奶 31，奶油奶酪 10 | 牛奶 28，奶油奶酪 3 |

判定：**其他（照实写）**（true 时离目标最近 50/50，butter 时离黄油最近 0/50；三种指令下最常去的：true 牛奶 50，butter 牛奶 50，empty 牛奶 32，牛奶 的比例两两最大相差 36.0 个百分点）。

**A40，O2（libero_object 5，番茄酱罐）**（目标 番茄酱罐（`tomato_sauce_1`））

| 指令 | 第一次合夹爪时最近 | 抓起过 | 进了篮子 |
|---|---|---|---|
| true | 番茄酱罐 50 | 番茄酱罐 49 | 番茄酱罐 49 |
| butter | 牛奶 48，橙汁 1，番茄酱罐 1 | 牛奶 36 | 牛奶 30 |
| empty | 番茄酱罐 35，牛奶 14，烧烤酱 1 | 番茄酱罐 23，牛奶 12 | 番茄酱罐 15，牛奶 9 |

判定：**其他（照实写）**（true 时离目标最近 50/50，butter 时离黄油最近 0/50；三种指令下最常去的：true 番茄酱罐 50，butter 牛奶 48，empty 番茄酱罐 35，番茄酱罐 的比例两两最大相差 98.0 个百分点）。

## 6. 核对

- 第 5 节 A 的 40 个格子：40 个通过（每格 50 次、初始状态 0–49、seed 7、replan 5、扰动 none、layout_m1、颜色修正（结果文件和 layout.json 的纹理颜色空间）、模型、配置、步数、检查点路径、官方提交号、`$PA`、layout_lib、code_cf 的版本；`butter`、`empty` 和 `true` 时客户端发出的指令、服务端每次推理收到的指令和检查点步数都和设定相同；layout.json 和 task_XX.json 逐次对应）（`outputs/report/checks.json`）。
- 官方客户端两个套件：libero_spatial 通过，libero_object 通过（每个套件 10 个任务 × 50 次，seed 7；逐次记录的成功数和官方结果文件相同；服务端是 A32 第 29999 步；每次请求只有 4 个字段）。
- 评测代码的版本：`pc_a_m1-3-g12614b0`（和 tag pc_a_m1 的评测代码相同）。

## 7. 决定、修过的问题和局限

以下改动都在 M1（训练和评测之前）做完，没有按评测结果调过任何东西。官方代码一个文件没改，改动都是 `$PA/lib` 里的外挂。

- **统计量用老路径**：快速路径在子集上和老路径不逐位相同（第 0 节），所以训练用的统计量是官方 `main()` 的老路径算的。全量数据上两条路径的结果逐位相同（`outputs/norm_stats/full_check_*.json`）。
- **检查点目录的竞争**：这个环境的 orbax-checkpoint 0.11.13 默认在后台线程里建临时目录，而 openpi 的 assets 回调会立刻写 `norm_stats.json`。M1 的试跑里 pc_a40 的检查点因此没有 `assets/norm_stats.json`（orbax 把已存在的临时目录删了），pc_a32 报 `FileExistsError` 后卡住。训练入口 `lib/pc_train.py` 在进程里把 `ocp.AsyncOptions` 的默认值改成`create_directories_asynchronously=False`（先建目录再写），存下的内容和官方相同。之后的试跑、测速和正式训练的每个检查点都带 `assets/physical-intelligence/libero/norm_stats.json`。
- **编译缓存**：官方 `scripts/train.py` 把 JAX 编译缓存设到 `~/.cache/jax`（本任务只读），训练入口把这一次调用改到 `$PA/.cache/jax/<主机名>`。
- **conda 环境只读**：`openpi.shared.normalize` 导入 numpydantic 时会改写 conda 环境里的 `numpydantic/ndarray.pyi`；`$PA/lib/sitecustomize.py`（照 cappro 的做法）挡掉这次改写。
- **服务端**：`lib/pc_serve.py` 用官方 `create_trained_policy`（参数按 bf16 加载）和官方 `WebsocketPolicyServer`，只绑 127.0.0.1，并在返回里多写 `server_prompt`、`server_step` 两个字段（官方客户端不读）。环境照 `$CO/env_server.sh`，保留 `JAX_DEFAULT_MATMUL_PRECISION=float32`。
- **官方客户端的录像**：`main.py` 的录像文件名没有试验编号，同一任务后面的试验会覆盖前面的；外挂只保留每个任务前 5 次，文件名加上 `_epNNN`。逐次成败从录像文件名记下（`<suite>.episodes.json`）。
- **统计量的来源**：ContextFlow_run1 带的统计量和 A40（全部 40 个任务）的 mean、std 逐位相同，和 A32（32 个训练任务）最大差 0.0846；也就是说官方 run1 的统计量是用包括留出任务在内的全部 1693 条示范算的。A32 照官方默认流程只用自己的 32 个任务。
- **局限**：每个模型只训了一次；评测用 MuJoCo 3.8.1 加颜色修正，不是官方客户端要求的 Python 3.8 / MuJoCo 3.2.3 环境；论文没有逐次结果，和论文只能按区间比。
- 两个训练同时跑（各 4 卡），测速 pc_a32 2.574 s/步、pc_a40 2.576 s/步，预计各 21.5 小时，低于 30 小时，所以没有改成先后各用 8 卡。

