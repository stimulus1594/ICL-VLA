# latent_e51 执行记录（E5.1 训练和评测）

任务书：`GOAL_train.md`。路径记法 `$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LL=$ZW/libero_latent`（只读，含 `$LL/code_cf`），`$CF=$ZW/contextflow_pi05`（只读），`$E51=$ZW/latent_e51`，`$R=$E51/ll`。时间都是 UTC，主机是 t-20261129233922-d9r42-worker-0（下面简称 d9r42）。

## M0 环境（2026-12-04 16:28–16:31，d9r42）

- `hostname`：t-20261129233922-d9r42-worker-0（`$R/logs/train/m0/hostname.txt`），和任务书第 3 节一致。
- GPU（16:29，`logs/train/m0/gpu_query.csv`、`compute_apps.csv`、`nvidia_smi_before.txt`）：8 张 H20，每张显存 3 MiB、利用率 0%，`--query-compute-apps` 为空。进程表（`/proc` 列出，`logs/train/m0/proc_list_before.txt`）里和 GPU 有关的只有平台的 `keep_gpu_alive_8gpu.py --auto-pause`（pid 743），另有 `codex-proxy.py`，按第 3 节不用管。
- `$R/logs/driver.lock` 不存在，没有驱动进程。
- 渲染自检（`$R/scripts/m0_egl.sh`，16:29:30–16:29:42，`logs/train/m0/m0_egl.log`）：
  - 先把数据准备时的 32 个 `logs/m0/egl_multi_*.txt`、`egl_good_gpus.txt`、`m0_egl.log` 和 `outputs/report/render_check_m0.json` 备份到 `logs/train/m0/orig_backup/`。
  - 每卡同时 4 个进程，32 帧全部是俯视标准差 50.26、腕部 63.29，像素和 17989059 / 18617173。8 张卡都通过，`logs/m0/egl_good_gpus.txt` 是 `0 1 2 3 4 5 6 7`。32 个 `egl_multi_*.txt` 和 12-03 的逐字节相同。
  - 这次的结果另存 `outputs/report/render_check_train_m0.json`（16:29:42）；`outputs/report/render_check_m0.json` 换回 12-03 17:55:34 那份（`REPORT_E51_DATA.md` 引用它），两份的 `gpus` 相同。本次的 32 个文本另抄一份在 `logs/train/m0/`。
- 版本：
  - `$R` 在 `e51` 分支，HEAD 1c4479d（`e51_m1-2-g1c4479d`），工作区干净；`$R/code_cf` 在 `demo_swap_m1`（808064f，detached），工作区干净。
  - 只读地记下（`git --no-optional-locks`）：`$LL` 在 `master`，HEAD fc67abc（`e71_m1-9-gfc67abc`），工作区干净，没有比 fc67abc 新的提交；`$LL/code_cf` 在 `e71`，HEAD a05e24a（`e71_m1-1-ga05e24a`），工作区干净。
- `XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`（平台给的环境变量，`$R/env.sh` 不改它；和 E7.1 在 psnzm 上的相同），另有 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
- 磁盘：`$E51` 所在的共享盘剩余 2.6 PB；`$E51` 现在 555 MB。
- 结论：通过。

## M1 代码（2026-12-05 05:50 起，d9r42）

- 时钟：M0 的记录是 12-04 16:29–16:31；本会话下一条命令时 `date -u` 已是 12-05 05:50（中间这段时间会话没有在执行，GPU 一直空闲，没有别的进程用过本目录），之后的时间都按 12-05 记。

### 合并和两个分支（05:50–05:51）

- `git -C $R checkout -b e51_train e51`；`git -C $R fetch origin`（`e65aac9..fc67abc master -> origin/master`）；`git -C $R merge --no-ff fc67abc`：git 自动合并了 `lib/e71_data.py` 和 `scripts/e71_train.sh`，没有冲突，合并提交 7c77641（`e51_m1-12-g7c77641`）。`$LL` 没有比 fc67abc 新的提交。
- 合并后检查：`lib/e71_data.py` 的 `LL` 默认值仍是仓库目录（e51 的改动），`write_attempt`、`replay_task`、`check`、`main` 是 E7.1 的新版本；`scripts/e71_train.sh` 第一行仍 source 自己仓库的 `env.sh`，E7.1 加的写版本的几行在。
- `grep`（`logs/train/m1/grep_paths_after_merge.txt`）：`lib`、`scripts`、`tests`、`env.sh` 里没有 `zero-wam/libero_latent` 字样；按路径用的 `libero_latent` 只剩 `cells.LL_SRC`（`ZW / "libero_latent"`）和 `env.sh` 里 `LL_SRC` 的定义，其余是文档字符串、结果字段名（`libero_latent_version`）和 E7.1 报告的文字。
- `$R/code_cf`：`git remote add e71src $LL/code_cf`，push 地址设成 `DISABLED_no_push`，`git fetch --tags e71src`（新 tag `e71_m1`、分支 `e71src/e71`），`git checkout -b e51_train a05e24a`（`e71_m1-1-ga05e24a`），工作区干净。
- 合并后、写新代码之前的原有测试：
  - `scripts/unit_tests.sh`：53 个通过，209 s（`logs/train/m1/unit_tests_merge.log`），和预计的 53 个相同。
  - `scripts/e71_cf_tests.sh`（`logs/train/m1/cf_tests_merge.log`）：48 个通过、1 个失败，1031 s。失败的是 `test_e71.py::test_e71_configs_differ_only_in_history` 的一行 `assert h.checkpoint_base_dir.endswith("libero_latent/outputs/checkpoints")`：本仓库的 `env.sh` 把 `LL_ROOT` 设成 `$R`，`e71_config` 的检查点目录就在 `$R` 下面（这正是搬家的目的），不再以 `libero_latent/...` 结尾。改成和 `e71_config.LL_ROOT` 比（只改测试里的路径，code_cf 提交 ee5242d，`e71_m1-2-gee5242d`），重跑 49 个全部通过，1040 s（`logs/train/m1/cf_tests_merge_fix.log`）。

### 新代码（05:53–06:52）

libero_latent 一侧（`$R/lib`、`$R/tests`，提交 490a57e、95e5796）：
- `multi_attempt.py`：
  - 交给 `set_history_arrays` 的动作改成交给 `env.step` 的指令 `a_env`（原来是 `T.l2.last_executed`，旋转以后的）。没有 θ 时两者相同。
  - `--save_context 1`（要求 `--save_states 1`）：第 1 次尝试结束时把 `a1_context_top` / `_wrist`（`uniform_indices(T, 8)` 的 8 帧）、`_frame_index`、`_state`（整条）、`_actions`（整条指令，float64）写进 npz。任何策略都行；没有 `set_history_arrays` 的策略只在第 1 次收集数组，不调用它。
  - `--context_bank FILE`：第 k ≥ 2 次之前调用 `set_context_arrays(库里的那次尝试)`（不看成败；条目的 `npz` 为 None 时给 None，即空上下文），记录里写 `context_bank`（条目本身）；结果头记库文件的 sha1；库里没有的初始状态报错；不能和 `--branches` 一起用。
  - 不带新选项时，结果头的 `multi_attempt` 字段和以前完全一样（新选项只在给了的时候写进去）。
- `e51_data.py`：41 个格子的重放（`run` 每格一个进程，按 `egl_good_gpus.txt` 每卡最多 3 个）、写数据、`index`、`check`、`policycheck`、`thumbs`。调用 `e71_data` 的 `np_state`、`make_env`、`_save_dir`、`du`；`replay_attempt` 照 `e71_data.replay_attempt` 写了一份，改了三处：L1 用 `latent.goal_holds` 在每个 `env.step` 之后按候选顺序判每个候选的 goal（和运行器的 `L1Judge` 一样），核对 `goal_first_step`、`goal_at_start`、`satisfied_at_end`、`env_done_first_step`，不看 `done`；状态要求逐位相同（最大差 0，E7.1 的 1e-8 只作参考）；不再要求动作是 float32（补偿后的指令不是）。指令：L1 和不补偿的 B0 是 `aK_actions_policy`，补偿专家是逐步 `latent.rotate_translation(·, −θ)`；核对 L1 指令等于执行动作，L2 转回 θ 后和执行动作的最大差 < 1e-12；按 float32 存，记下舍入误差。写什么由 `e51_index.json` 里的角色定（不重新判）。
- `cells.py`：`e51t_h`、`e51t_nh`、`e51t_b0`、`e51t_or`、`e51t_ca`、`e51t_cb`（场景条件 `l1h_<组>_<隐藏目标>`、`l2_t<θ>`）、`e51t_repro`（E5.0 的参数，5 个初始状态）、`e51t_main`（H、Oracle 的 L1、其余 Oracle、NH、B0，每个条件里 wine 在前）、`e51t`（192 个测试格子）。角度只从 `e51_theta.json` 读（训练和测试角度都检查），对照格子没有库文件就报错。
- `e51_bank.py`、`e51t_checks.py`、`e51_bayes.py`、`e51_goals.py`、`e51_analysis.py`、`e51t_report.py`（规则写在各模块的说明里）。决定：
  - 库 (a) 的"组号"取 `latent.GROUPS` 里的位置（bowl 0、switch 1、wine 2）；L1 的来源固定用该组第一个候选的 H 格子（各隐藏目标的 H 第 1 次相同，由 `e51t_checks` 核对）；L2 的候选按（角度，初始状态）排序后均匀抽。
  - 探针 L2 的 (b) 取验证划分（30–34）里同一任务、别的初始状态、任意训练角度的 B0 失败（和 L1 的 (b)、E7.1 的探针一样只用验证场景）。
  - L1 离线标签照 `e71_analysis` 用 `model_xml` 重置、逐步设回状态；在 `e51_l1` 的 2 个格子各 3 个初始状态上试过，本组候选的 goal 步和运行时记录 12/12 相同。
  - G2：`|H − 后验采样| ≤ 10` 算"差距在 10 个点以内"；两个对照都要满足 p ≥ 0.05 和"不高于 R"；7.7 和第 10 节两条读法都满足才算达到（K = 4），K = 2 另外报告。
- `tests/test_e51_train.py` 14 个：L2 θ = 25° 下交给策略的动作等于 `aK_actions_policy`、不等于执行动作，`e51_data.commands` 从 npz 做出的上下文和运行器内存里的逐位相同；补偿指令和转回去的误差；不带新选项时三种情况（无数组接口、有数组接口无 θ、无数组接口有 θ）结果和 npz 与 fc67abc 的运行器逐位相同；`--save_context` 存的数组给出相同的上下文（B0 也能存）；对照运行第 1 次空上下文、第 2 次是库里那条、空条目给 None、第 1 次和 H 的第 1 次相同、缺初始状态报错；格子参数（192 + 7 个，次数 H/R 4375、NH 2500、R0 2500、Oracle 625）；没有角度文件、没有库文件报错；库的规则（从不选本初始状态，L1 各隐藏目标同一条，L2 5 个角度同一条，生成两次相同，Oracle 没成功给空条目）；贝叶斯参考的数（计划第 5.4 节的表和任务书给的"只排除最近一次"的数）；核对在假运行上通过，改坏场景、种子、上下文记录、分支、θ、库条目、第 1 次尝试各一处都能查出来；L1 选择和重选、对照的统计；G2 的判定。
- `ruff check` 新文件和改过的文件没有问题（`train.py`、`e71_step0.py` 原来就有的 4 条没动）。

模型代码一侧（`$R/code_cf` 分支 `e51_train`，提交 880ddac）：
- `contextflow/e51_config.py`：`E51TrainConfig`（`e51_dir`、`e51_history`），`e51_h`、`e51_nh` 是 E7.1 的配方（`E71_MODEL`、B0 第 29999 步、batch 32、10k 步、cosine 500 / 2.5e-5 → 2.5e-6、seed 42、只存 5000 和 9999），检查点 `$LL_ROOT/outputs/checkpoints`，数据 `$LL_ROOT/data/e51`。`LL_ROOT` 没有默认值：没设或不在 `latent_e51` 下面时这两个配置不注册，`require()`（`train.py`、`e71_step0`、`e51_probe` 都先调）给出原因。另有 CPU 用的 `debug_e51`、`debug_e51_b0`（E7.1 的 debug 模型）。
- `contextflow/e51_data.py`：`E51Dataset`（第 1.3 节的 5 类，抽样照 `E71Dataset`，L1 指令为空串，L2 用任务原文；只读训练划分，训练划分里出现初始状态 ≥ 30 就报错；上下文用 `e71_data.load_attempt` + `attempt_context`）。
- `contextflow/train.py`：配置有 `e51_dir` 时用 `E51Dataset`，日志记 5 类的计数和目标帧摘要（`e51 batch ...`），E5.1 配置也写参数报告；E7.1 和别的配置的行为、日志格式不变。
- `contextflow/history.py`：`HistoryPolicy.set_context_arrays`。`contextflow/e71_step0.py`：`--data e51`（用 `e51_nh` 的配置，记 `XLA_FLAGS`）。`contextflow/e51_probe.py`：第 1.5 节的探针。
- `contextflow/tests/test_e51.py` 8 个：`E51Dataset` 的上下文来源（L1 同场景同隐藏目标的失败，L2 同场景 B0 的失败，每一条都抽得到）、空指令、目标动作就是存的指令、只用训练划分、比例和 H/NH 同目标（2 万个样本）、配置（E7.1 的配方，只差数据；子进程里 `LL_ROOT` 没设、在 `libero_latent`、在 `$R` 三种情况）、debug 结构空上下文对 B0（fp32：损失 4.77e-07 / 1.43e-06，动作 4.77e-07）、`set_context_arrays`（成功的尝试能进上下文；之后设空历史缓存逐位回到空上下文；8 帧和整条给出相同缓存）、探针的帧和上下文、`train.py` 在小 E5.1 目录上的端到端训练。342 s 全部通过（`logs/train/m1/cf_tests_e51_dev1.log`）。

试跑（不进 `data/e51`）：
- CPU 重放（不渲染、不写，`logs/train/m1/replay_cpu/`）：`l1_bowl_cabinet`、`l2_t25` TS2（带开关类初始条件，`per_reset` 1）、`l2_t31c` TO2 各 3 个初始状态，21 次尝试的状态最大差都是 0.0，场景哈希、末端轨迹、goal 步 / done、指令核对都通过；转回 θ 的差 0.0，补偿指令的 float32 舍入约 3e-8。
- GPU 渲染重放（GPU 0–2，`logs/train/m1/data_smoke/`）：`l1_switch_stove`、`l2_t28c` bowl-plate、`l2_t28` TS2 各 2 个初始状态，14 次尝试全部通过，写出的目标和上下文目录格式对（L1 指令为空串，补偿指令的舍入 2.9e-8），画面标准差 50–53。
- 分析和报告的干跑：`$E51/scratch/fake_train.py` 在 `$E51/scratch/ll_fake_train` 造了 192 个假结果，`e51_bank`、`e51_analysis`、`e51t_report numbers / md` 都跑通（只在 scratch 里，`LL_ROOT` 指向它）。

### 测试和 tag（06:42–07:35）

- 提交后的全量测试：
  - `scripts/unit_tests.sh`：490a57e 上 67 个通过（原有 53 + 新 14，`logs/train/m1/unit_tests_490a57e.log`）；报告代码改了一处（G2 读法原文照抄，95e5796）后又跑一遍，67 个通过，289 s（`logs/train/m1/unit_tests_final.log`）。
  - `scripts/e71_cf_tests.sh`：880ddac 上第一次跑到 `test_e71.py::test_train_debug_e71` 时段错误退出（exit 139，`logs/train/m1/cf_tests_880ddac.log`），这次 E7.1 的 debug B0 第 0–2 步损失是 2.2026、2.2142、2.4525（正确值 1.9553、2.1521、2.4118）。原因就是 E7.1 M1 记过的 JAX 持久编译缓存问题：新测试 `test_train_debug_e51` 训练的 debug B0 和 `test_e71` 的是同一个计算，前者把 CPU 可执行文件写进了这次测试的 `~/.cache/jax`，后者读回来就算错。修法（ab6003a，只改测试）：`test_train_debug_e51` 运行时把 `jax_persistent_cache_min_compile_time_secs` 设成 1e9（不写缓存条目），并断言缓存目录没有变。重跑 57 个全部通过（原有 49 + 新 8），1462 s，E7.1 的 debug B0 损失回到 1.9553、2.1521、2.4118（`logs/train/m1/cf_tests_final.log`）。
- tag（附注）：`$R` 的 `e51_train_m1` 在 95e5796，`$R/code_cf` 的 `e51_train_m1` 在 ab6003a；两个仓库工作区干净，`git describe` 都是 `e51_train_m1`。
- 结论：M1 通过（合并提交 7c77641；合并后原有测试 53 + 49 通过（后者改了一行测试里的路径）；第 4 节的代码和测试 67 + 57 通过；`grep` 路径通过；两个 tag）。

## M2 数据（2026-12-05 07:34 起，d9r42）

- 07:34:55 起 `setsid nohup bash $R/logs/train/m2/run_m2.sh >> $R/logs/train/m2/run.log`（`python -m e51_data run`）：41 个格子各一个进程，GPU 0–7（`logs/m0/egl_good_gpus.txt`）每卡 3 个，先起 24 个，每格的日志 `logs/train/m2/data/<格子>.log`。启动前 8 张卡 3 MiB、0%，没有计算进程；版本 libero_latent `e51_train_m1`、code_cf `e51_train_m1`。
- 按 `e51_index.json` 重算的帧数和任务书第 1.3 节一致：L1 训练目标 27,426 帧；L2 训练场景 540 个，有失败的 440 个，其目标帧 99,195，全部 116,439；L2 验证有失败的 76 个场景、17,323 帧。
- 07:49:02 41 个格子全部 exit 0（`logs/train/m2/run.log`），用时 14 分钟（07:34:57–07:49:02）；单格 L1 约 3–4 分钟，L2 B0 最长约 13 分钟。
- `python -m e51_data index`（700 个场景，`data/e51/index.json`）、`python -m e51_data check`（`outputs/report/e51_data_check.json`，`ok: true`）：
  - 重放 3500/3500 次尝试全部通过（预期 3500），策略步 577,753（预期 577,753）：场景哈希、reset 前 numpy 哈希、步数各 3500；每个策略步之前和最后的状态逐位相同 3500/3500（最大差 0.0）；末端轨迹 3500；L2 的 `done` 只在成功的最后一步 3150/3150；L1 的 goal 步（加上 `goal_at_start`、`satisfied_at_end`、`env_done_first_step`）350/350。
  - 指令：L1 和执行动作逐位相同 350/350；L2 转回 θ 后和执行动作的最大差 0.0（3150/3150 < 1e-12）；存 float32 的最大舍入误差：补偿指令 5.84e-08，其余 0。
  - 个数和 `e51_counts.json` 一致（全部 true）：训练 L1 目标 298 次 27,426 帧，L2 目标 1,060 次 116,439 帧，L2 B0 失败 1,004 次，L1 什么都没完成的 2 次，L2 有失败的场景 440 个（目标帧 99,195）；验证 L1 50 次 4,603 帧，L2 177 次 19,570 帧，B0 失败 172 次，有失败的场景 76 个（17,323 帧）。
  - 初始状态最大 34（训练 0–29、验证 30–34），没有测试场景。占用 53.46 GB（目标 50.60 GB，上下文 2.86 GB），≤ 70 GB；和任务书估计的约 54 GB 一致。
  - 渲染用 GPU 0–7（`CUDA_VISIBLE_DEVICES` = `MUJOCO_EGL_DEVICE_ID`，都是自检通过的卡），颜色修正和结果文件头相同（`colorspace_linear`），版本只有 `e51_train_m1` / `e51_train_m1`。
- policycheck（`scripts/e71_gpu_job.sh`，GPU 0–3 同时，07:51–07:52，`outputs/report/e51_policy_check_*.json`，日志 `logs/train/m2/policycheck_*.log`）：B0 在重放出的画面和状态上、用那次尝试的种子给出的动作和 `aK_actions_policy` 逐位相同：
  - L1 专家 `l1_bowl_cabinet` 初始状态 0 第 2 次（成功 78 步）：16/16 次查询，最大差 0.0；
  - L2 不补偿 B0 `l2_t25` TO2 初始状态 0 第 3 次（失败 280 步）：56/56；
  - L2 不补偿 B0 `l2_t28` TS2（带开关类初始条件）初始状态 0 第 2 次（失败 220 步）：44/44；
  - 补偿专家 `l2_t31c` TS1 初始状态 0 第 2 次（成功 102 步）：21/21。
- 缩略图（`python -m e51_data thumbs`，`outputs/report/e51_thumbs/`，4 张：L1 bowl/stove、switch/drawer，L2 TS1 25°、TO2 31° 的补偿专家，各取第 0、1/4、1/2、3/4 和最后一帧）：看过，画面正常，方向和评测时一样（机器人在上方）；碗放到炉子上、中间抽屉拉开、碗放到盘子上、番茄酱放进篮子。
- 结论：M2 通过。

## M3 训练（2026-12-05 07:53 起，d9r42）

- **第 0 步核对**（07:53–07:55，GPU 0，`scripts/e71_gpu_job.sh 0 python -m contextflow.e71_step0 --data e51`，`outputs/report/e51_step0.json`，`ok: true`，code_cf `e51_train_m1`）：
  - 一批 32 个样本取自 E5.1 训练数据的第 0–31 号（`E51Dataset(history=False)`，NH 的空上下文；H 的目标帧相同），类型 0–4 都有；配置 `e51_nh`（结构和初始化与 `e71_nh` 相同）；固定噪声和时间，不做图像增强。
  - 误差基准 B0 batch 16 对 32：损失和动作最大差都是 0.0。本机 `XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`（平台的环境变量，和 E7.1 在 psnzm 上一样），算子选择固定。
  - 新结构（B0 权重 + 随机初始化的三个压缩器）空上下文对 B0：32 个样本的损失和动作最大差都是 0.0，平均损失都是 0.268723。不超过基准的 10 倍（0 ≤ 10 × 0），通过。
  - 对照：同一批样本给一个真实上下文（libero4 task_100 ep_00），损失最大差 7.81、动作最大差 1.83，比的确实是两个不同的计算。
- 07:56:15 两个模型同时启动（`--fsdp_devices 4`，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`）：
  - `setsid nohup bash $R/scripts/e71_train.sh e51_h 0,1,2,3 >> $R/logs/train/m3/train_e51_h.log 2>&1 < /dev/null &`
  - `setsid nohup bash $R/scripts/e71_train.sh e51_nh 4,5,6,7 >> $R/logs/train/m3/train_e51_nh.log 2>&1 < /dev/null &`
  - 版本 code_cf `e51_train_m1`（分支 `e51_train`）、libero_latent `e51_train_m1`，不带 dirty（`outputs/checkpoints/e51_{h,nh}/run_versions.txt`）。JAX 编译缓存各用新建的空 HOME（`$R/.cache/home_e51_h`、`home_e51_nh`，启动前不存在）。
- 启动后的记录（两个日志相同的地方）：
  - 数据集：训练划分 L1 60 个场景、L2 540 个；L1 目标 298 次、L2 目标 1,060 次；各类型的帧数 L1 历史 27,426、L2 历史 99,195、L1 无历史 27,426、L2 无历史 116,439、libero4 251,068（36 个任务 1,516 条，同 E7.1）；L2 有失败的场景 440 个；可当上下文的失败 L1 300 次（每种隐藏目标下的失败合起来的不同尝试）、L2 1,004 次。
  - 320,000 个样本序号里五类各 79,917 / 80,029 / 31,950 / 31,748 / 96,356 = 0.2497 / 0.2501 / 0.0998 / 0.0992 / 0.3011，和第 1.3 节的 0.25 / 0.25 / 0.10 / 0.10 / 0.30 最大差 0.0011（< 0.01）。
  - 第 1 批：3 / 10 / 2 / 5 / 12 个样本，目标帧摘要 H 和 NH 都是 `657f599286836e65`；第 51 批都是 `545c18252a5d511a`。
  - 参数报告（`outputs/checkpoints/e51_{h,nh}/run/param_report.json`）：从 B0 载入 51 个张量（3,353,433,872 个值），B0 检查点里没有没用上的张量，没有形状不符；新建 251 个（143,181,824 个值），全在三个压缩器里（`demo_image_comp` 121、`demo_state_comp` 65、`demo_action_comp` 65），和 E7.1 相同。
  - 第 0 步：H 损失 0.6414（梯度范数 38.5），NH 0.1285（0.77）；第 50 步 H 0.4322、NH 0.1808。H 的历史样本带随机初始化压缩器给出的上下文 token，开始时损失高（E7.1 是 0.6656 / 0.0875）。
  - 速度：第 89 步 tqdm 3.0 s/步（E7.1 的中位数 3.03），预计约 8.3 小时。每卡 35 GB、利用率 100%。
- 08:16 第 300 步约 2.9–3.0 s/步，没有 NaN；第 300 步损失 H 0.0692、NH 0.0697（H 开头的高损失已经降下来）。

### 训练期间的旁路工作（08:00 起）

- 只需要 B0 的测试格子先在 GPU 7 上冒烟（不是结果：参数同 `python -m cells args`，只把次数改成 2、输出到 `outputs/smoke_e51t/`，`logs/train/smoke/`，显存比例 0.18，和训练同卡）：`e51t_b0/l1h_bowl_plate`（K = 4，初始状态 35、36 都是 SSSS：B0 空指令在 bowl 场景总是放盘子，和 E5.0 的 46/50 一致）、`e51t_or/l1h_bowl_plate`（带 `--save_context 1`，npz 里有 `a1_context_*`：8 帧、下标、整条状态和指令）、`e51t_or/l2_t45` TS2（补偿）、`e51t_b0/l2_t25` TS2。用 `e51t_checks` 的 `header_problems` 和 `trial_problems`（初始状态换成 35、36）核对：除了"记录的命令行不是格子的参数"（次数、输出目录改过）没有别的问题。版本 `e51_train_m1`。
- 报告和核对代码在训练期间的改动（只动 `lib/e51t_report.py`、`lib/e51t_checks.py` 和测试，运行器和数据代码没动）：
  - 90cec0e：报告第 0 节每个区块先给一句按配对检验的结论，对照对 H、对 R 分别写，L1 对照 a 按上下文完成的候选分开；加图（每个区块的累计曲线和贝叶斯参考、训练损失）和曲线 CSV；"实施中的决定和偏离""局限"两节写成具体条目。
  - 6da214d：`l1_same`（不同隐藏目标的格子里同一次尝试的比较）不比 `ended_by`：同一条轨迹在隐藏目标格子里是 success，在别的格子里是 wrong_goal。加了测试，`tests/test_e51_train.py` 14 个通过。
- 12:10 前后两个模型都存了第 5000 步（`outputs/checkpoints/e51_{h,nh}/run/5000`，32 GB / 31 GB）。第 5000 步损失 H 0.0443、NH 0.0423 附近，没有 NaN，3.0 s/步。
- 用第 5000 步的 H 做 GPU 冒烟（GPU 7，0.18，2 个初始状态，`logs/train/smoke/`，结果在 `outputs/smoke_e51t/`，不是评测结果，不用于任何结论）：
  - `e51t_h/l1h_bowl_stove`、`e51t_h/l2_t25` TS1（`--branches 1 --save_context 1`）：`header_problems` 除命令行外没有问题，`trial_problems` 没有问题；L2 里 H 空上下文的 3 次和 R 逐位相同。
  - 用这次 H 结果做了一个小库（初始状态 35 ↔ 36 互取第 1 次，`e51_bank.source_entry`），跑 `e51t_ca/l1h_bowl_stove`（`--context_bank`）：第 1 次和 H 格子的第 1 次逐位相同（2/2），第 2 次的上下文记录是 `context_source: bank`、步数 84 / 79（就是库里那两次的策略步数），`context_bank` 记录等于库条目，第 2 次的种子和 H 第 2 次相同；`trial_problems` 没有问题。
  - 冒烟脚本 `logs/train/smoke/run_smoke_cell.sh` 第一次跑对照格子时，内联 Python 把 LIBERO 导入时打印的东西混进了参数（脚本自己的错，不是仓库代码），改成导入时把 stdout 转到 stderr 后重跑。
- **训练结束**（`python -m e51t_report curves` → `outputs/report/e51_train_curves.json`）：
  - e51_nh 16:16:51 exit 0，e51_h 16:18:46 exit 0。两个都只存了第 5000 和 9999 步（`outputs/checkpoints/e51_h` 63 GB、`e51_nh` 61 GB），没有 NaN（200 个日志点）。
  - 速度：全程中位数 H 2.98、NH 2.95 s/步；第 51–201 步 H 2.99、NH 3.48 s/步；从第 1 批到最后 8.34 / 8.31 小时。没有比 E7.1（3.03 s/步）慢。
  - 损失（每 50 步的平均）：第 0 步 H 0.6414、NH 0.1285；第 0–450 步平均 0.1673 / 0.0891；第 4500–5000 步 0.0462 / 0.0468；第 9500–9999 步 0.0321 / 0.0320。
  - 样本类别：训练正好用一遍 320,000 个样本序号，五类 79,917 / 80,029 / 31,950 / 31,748 / 96,356 = 0.2497 / 0.2501 / 0.0998 / 0.0992 / 0.3011，和第 1.3 节差最多 0.0011（< 0.01）。按批累计到第 10,001 批（最后一步之后取出、没用来训练）是 79,925 / 80,033 / 31,954 / 31,750 / 96,370。
  - H 和 NH 的目标帧摘要 201/201 次相同（第 1 到 10,001 批，每 50 批一次）。
  - 结论：M3 通过（参数报告、第 0 步核对、两个模型训完 10k 步，没有 NaN，存了第 5000、9999 步，比例差 < 0.01，摘要相同）。

## M4、M5（2026-12-05 16:21 起，d9r42）

- 开跑前：8 张卡 3 MiB、0%，没有计算进程；`logs/driver.lock` 不存在；两个仓库工作区干净，libero_latent `e51_train_m1-2-g6da214d`（tag 之后只改了报告和核对代码，运行器、数据、模型代码没动；这个版本上 `scripts/unit_tests.sh` 67 个通过，`logs/train/m1/unit_tests_6da214d.log`），code_cf `e51_train_m1`。评测格子跑完之前不改两个仓库里任何已跟踪的文件。
- 16:21:20 起驱动：`setsid nohup bash $R/logs/train/run_driver.sh >> $R/logs/train/driver.log`（`python -m driver --queue $R/logs/queue_train.txt --per_gpu 3 --log_dir $R/logs/train/eval`），队列先只放 `e51t_repro` 的 7 个格子，没有 `#end`。
- 16:21:20 两个探针同时启动（`MEM=0.3 scripts/e71_gpu_job.sh`）：第 5000 步在 GPU 6，第 9999 步在 GPU 7（`logs/train/m4/probe_{5000,9999}.log`）。
- **复现**（16:21:20–16:23:49，7 个格子都是 exit 0、一次写出结果）：`python -m e51t_checks repro` → `outputs/report/e51t_repro.json`：`e51t_repro` 35/35 次第 1 次尝试和 E5.0 逐个相同（L1 bowl 空指令对 `$LL/outputs/eval/e50/l1_bowl_empty` 比选中的候选，L2 30° 6 个任务对 `e50/l2_t30` 比成败；另外步数、查询次数、末端轨迹、场景哈希都相同）。wine 的 R0 和 Oracle 在主格子里，跑完再核对。
- 16:26:03 把 `e51t_main` 的 148 个格子追加到队列（先写临时文件再 `mv`；只有复现格子的队列另存 `logs/train/queue_repro_only.txt`）：H 37 个在前，然后 Oracle 的 L1 7 个、L2 30 个，NH 37 个，B0 37 个；每个条件里 wine（50 个初始状态）在前。16:26:50 24 个槽排满（24 个 H 格子）。
- 17:22 Oracle 的 37 个格子全部有结果。q（第 1 次的成功率）：L1 bowl 45/45、switch 30/30、wine 94/100；L2 15° 90/90、25° 89/90、28° 90/90、31° 90/90、45° 90/90。每个区块都 ≥ 85%，没有第 7 节要停的情况。wine 的 Oracle 和 E5.0 的专家（`e50/l1_wine_{cabinet,rack}`）逐个相同：50/50 + 50/50（选中的候选、步数、查询次数、末端轨迹、场景哈希）。
- 18:45 `e51t_h` 37/37（最后两个是 wine，各 50 × 7 次，16:26–18:4x）、`e51t_or` 37/37 有结果，`python -m e51_bank`（`logs/train/e51_bank.log`，exit 0）写了 44 个库（`outputs/bank/e51t_{ca,cb}/...`，汇总 `outputs/report/e51_bank.json`）。成功库 (b) 里 Oracle 没成功、给空上下文的条目：wine cabinet 1 个、wine rack 5 个，其余 0（和 wine 的 q 94/100 一致）。L1 库条目的 `success` 是来源那次尝试在它自己格子（该组第一个候选的 H 格子）里的成败，分析用的是 `completed`（它完成的候选）。
- 18:46:13 把 `e51t_ca` 37 个、`e51t_cb` 7 个和一行 `#end` 追加到队列（先写临时文件再 `mv`；追加前的队列另存 `logs/train/queue_before_controls.txt`）。队列里共 199 个格子（7 个复现 + 192 个测试格子）。
- 19:24:16 驱动写了 `driver end: 199/199 cells have results`，自己退出，锁已删（`logs/train/driver.log`）。199 个格子每个都是 try 1、exit 0、一次写出结果，没有重试。评测 16:21:20–19:24:16（约 3 小时），24 个槽 + 两个探针。跑完以后两个仓库工作区仍然干净，没有改过已跟踪的文件。
- **M5 核对**（19:27，`python -m e51t_checks` → `outputs/report/e51t_checks.json`，`ok: true`，44 s，`logs/train/e51t_checks.log`）：
  - 192/192 个测试格子有结果、全部通过，问题 0 个；共 11,600 次尝试（H/R 4,375、NH 2,500、R0 2,500、Oracle 625、对照 a 1,250、对照 b 350），和任务书第 1.6 节一致；7 个复现格子另算（35 次）。
  - 每个格子的次数、初始状态、K、种子、指令、判定、隐藏目标、θ、补偿、模型和检查点、`--demo` / `--branches` / `--history` / `--save_context` / `--context_bank`、颜色修正、主机、GPU（0–7，CUDA = EGL 编号，显存 0.18）、记录的命令行就是格子的参数；版本只有一种 `e51_train_m1-2-g6da214d` / `e51_train_m1`，不带 dirty。
  - 同一（任务，初始状态）在所有条件里场景哈希相同：155 个键、3,300 条记录，每个只有一个哈希（L1 switch 和 L2 "turn on the stove" 都是 LIBERO-Goal 任务 7、偏移 35，两者也相同）。
  - H 分支里上下文为空的尝试和 R 的同一次逐位相同：586/586。对照格子的第 1 次和 H 格子的第 1 次逐位相同：800/800。L1 同一初始状态、不同隐藏目标的格子里，H/R 的第 1 次、R 分支、NH、R0 的轨迹逐个相同：1,140/1,140（隐藏目标没有进入策略的输入）。
  - B0 / Oracle 的 74 个格子设置和 E5.0 相同（检查点、配置、seed、replan、等待步数、最大步数、渲染方式、纹理色彩空间）。Oracle 的 q 每个区块 ≥ 85%（见 17:22 那条）。
  - 库：44 个库文件和按 `e51_bank` 的规则现在重算的结果相同；每个对照格子第 2 次的 `context_bank` 记录等于库条目，上下文记录（尝试号、步数、`context_source: bank`）和库一致，库条目为空时上下文为空。
  - 复现：235/235 逐个相同（`e51t_repro` 35/35，wine 的 R0 对 `e50/l1_wine_empty` 100/100，Oracle 对 `e50/l1_wine_{cabinet,rack}` 100/100）。
  - 结论：M5 通过。
- **M4 探针**（16:21–19:20，和评测同时，所以慢：第 5000 步 10,148 s，第 9999 步 10,683 s；`outputs/report/e51_probe_{5000,9999}.json`）：L1 10 个验证场景 4,603 帧，L2 76 个有失败的验证场景 4,383 帧（每 4 步 1 帧），(b) 都找得到。
  - 第 5000 步：L1 (a) 0.06976、(b) 0.08095、(c) 0.07454，(b) − (a) = +0.01119 [+0.00875, +0.01348]，(c) − (a) = +0.00478 [+0.00358, +0.00617]；L2 (a) 0.06637、(b) 0.09965、(c) 0.07902，(b) − (a) = +0.03328 [+0.03022, +0.03652]，(c) − (a) = +0.01264 [+0.01114, +0.01431]。
  - 第 9999 步：L1 (a) 0.08098、(b) 0.09210、(c) 0.08604，(b) − (a) = +0.01113 [+0.00868, +0.01372]，(c) − (a) = +0.00506 [+0.00324, +0.00694]；L2 (a) 0.07351、(b) 0.12101、(c) 0.08537，(b) − (a) = +0.04750 [+0.04351, +0.05163]，(c) − (a) = +0.01185 [+0.00992, +0.01391]。
  - 两个检查点、L1 和 L2 都是同一场景的失败给出最低的损失，区间都在 0 以上（E7.1 的 (b) − (a) 区间包含 0）。L1 按 (b) 那次尝试完成的候选分开：完成的正是这一帧的隐藏目标时 (b) − (a) = +0.0286 / +0.0281（1,821 帧），完成的是别的候选或没有完成时约 0（2,782 帧）。也就是说，L1 里模型读的是上下文里完成了哪个候选，不是场景本身的细节。只是诊断。
  - 结论：M4 完成。
- 占用：`$E51` 共 210 GB（`data/e51` 53 GB，检查点 124 GB，评测结果和状态文件 2.1 GB，库 0.4 MB），在 250 GB 以内。

## M6 分析和报告（2026-12-05 19:30 起，d9r42）
- 19:30–19:56 依次运行（都在 `$R/lib`，结果文件都在 `outputs/report/`）：
  - `python -m e51_goals --procs 21`（42 个 L1 格子、3,500 次尝试，约 1 分钟）→ `e51_goals.json`。本组候选的 goal 步和运行时记录一致 3,257/3,500；不一致的 243 处都是 `model_xml` 重建场景的误差：运行时在最后一步看到、重建没看到 116 处，两边都看到但步数不同 127 处（111 处只差 1 步）。只用来看 none 的尝试做了什么。
  - `python -m e51_analysis` → `e51_stats.json`；`python -m e51t_report all` → `e51_train_curves.json`、`e51_train_m0.json`、`numbers_e51_train.json`、`e51_figures/`、`e51_block_curves.csv`、`REPORT_E51_TRAIN.md`。
- 看到结果以后改的代码（都只是分析和报告，评测结果、数据、模型没动）：`e51_goals` 记录不一致的种类和每个 none 尝试完成了哪个别的组的目标；报告第 0 节加上每个对照的读法、G2 没有达到的原因、"合起来看"；第 6 节改成表；第 3 节加探针的读法；加里程碑表；`test_cells_e51t` 在评测后（真的库文件已经存在）也检查"没有库就报错"（用一个空的库目录）。提交 00669fc、1681b6b、4f74c3b。最后在 4f74c3b（`e51_train_m1-5-g4f74c3b`，工作区干净）上重新生成了全部核对、分析和报告文件，`scripts/unit_tests.sh` 67 个通过（`logs/train/m6_unit_tests_final.log`）。
- 主要结果（`REPORT_E51_TRAIN.md` 第 0 节，数字来自 `numbers_e51_train.json`）：
  - L1 训练过的两组（75 个场景）4 次内累计：H 64.0%、R 45.3%（McNemar p = 0.004）、NH 52.0%（p = 0.150）、R0 20.0%。switch H 90.0% 对 R 53.3%（p = 0.003）、NH 50.0%；bowl H 46.7% 对 R 40.0%（p = 0.508）、NH 53.3%。Oracle 的 q 都是 100%，记住全部失败的后验采样参考是 100%，H 低 36.0 个点。wine：H、R、NH 都是 0%，R0 13%。
  - 空指令下 H 的很多尝试做的是另一组的事（离线标签：bowl 场景 157 次 none 里 146 次开了炉子或抽屉；switch 场景 82 次里 78 次动了碗），这是任务书第 1.9 节第一条的风险。
  - L2 4 次内累计：训练角度 H 97.8%、R 81.5%、NH 84.1%、R0 61.5%；15° 98.9% / 94.4% / 95.6% / 87.8%；45° 62.2% / 28.9% / 30.0% / 30.0%。
  - 对照：L2 训练角度第 1 次失败的 119 个场景，第 2 次对照 a 41.2%、H 80.7%（p < 0.001）、R 34.5%：L2 的提升来自本场景的失败。L1 训练过的组 60 个场景，对照 a 25.0%、H 28.3%（p = 0.791）、R 16.7%；对照 b（本场景 Oracle 的成功）5.0%，低于 R（p = 0.016）。
  - 探针：两个检查点、L1 和 L2 都是同一场景的失败给出最低的损失（区间在 0 以上）。
  - **G2 没有达到**：H − R = +18.7 个点（≥ 15，满足），但 H 比后验采样参考低 36.0 个点（要求 10 以内），对照 a 的第 2 次高于 R（25.0% 对 16.7%，不显著），对照 b 和 R 显著不同（p = 0.016）。
- 结论：M6 完成。

## 收尾（2026-12-05 20:00，d9r42）

- 只写了 `$E51`：`$LL`（HEAD fc67abc，工作区干净）、`$LL/code_cf`（a05e24a）、`$CF/outputs/checkpoints/b0`、`$CF/data`、`$ZW/embodied_icl`、`$ZW/icl/.cache/openpi`、`$ZW/.cache/huggingface`、共享 `~/.nv` 里没有 12-04 16:28 以后的新文件。两处有新文件，都不是本任务写的：`$CF/code` 工作区里 `libero_icl/eval_libero.py`、`contextflow/pipeline.py`、`contextflow/report.py` 有未提交的修改，时间 12-04 19:07–19:30；共享 `~/.cache/jax` 有 2 个条目和自动调优目录在 12-05 02:46–02:48 更新。这两段时间本会话没有执行任何命令（12-04 16:31 到 12-05 05:50 之间），本任务的进程只用 `$R/code_cf`，HOME 都在 `$R/.cache` 下面。
- 占用：`$E51` 共 210 GB（`data/e51` 53.46 GB，检查点 124 GB，评测结果 2.1 GB），在 250 GB 以内。
- 结束时没有驱动、评测、训练或测试进程在跑，`logs/driver.lock` 不存在。两个仓库工作区干净：`$R` 在 `e51_train` 分支 `e51_train_m1-5-g4f74c3b`，`$R/code_cf` 在 `e51_train` 分支 `e51_train_m1`；没有 push（push 地址都是 `DISABLED_no_push`）。
- 任务书第 6 节的验收：M0、M1、M2、M3、M4、M5、M6 全部通过（`REPORT_E51_TRAIN.md` 第 12 节有表）。
