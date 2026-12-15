# ici_rr 执行记录（7qgg5）

任务书 `$RR/GOAL.md`。时间都是 UTC。`$ZW` = `/high_perf_store3/users/fuhu/zero-wam`，`$IV0` = `$ZW/ici_vla`（只读），`$RR` = `$ZW/ici_rr`，`$RC` = `$RR/code`。M0 的原始记录都在 `$RC/logs/m0/` 和 `$RC/outputs/m0/`。

## M0 环境（2026-12-09 14:17 – ）

**机器**（`logs/m0/host.txt`、`gpus.txt`、`machine.txt`、`ps.txt`）

- `hostname`：`t-20261203164853-7qgg5-worker-0`。8 张 NVIDIA H20，每张 97,871 MiB，驱动 535.261.03；CPU Intel Xeon Platinum 8457C 180 核，内存 1,882 GB，Ubuntu 20.04.5，内核 5.4.250。
- 14:17 和 14:20 两次 `nvidia-smi`：8 张卡都是 3 MiB、0%，`--query-compute-apps` 没有进程。容器自带的保活进程 `scripts/keep_gpu_alive_8gpu.py`（pid 716，`--auto-pause --process-scope nvml`）在，不算占用；它看到外部 GPU 进程就自己让开。
- 本机的 tmux 会话 `icl`（kiro-cli，pid 2295006，就是本会话所在的窗格）没有 GPU 进程，没有动它。
- 这个工具环境里直接跑 `ps` 会报 `Signal 17 (CHLD) caught by ps`；用 `bash -c 'trap - CHLD; ps ...'` 就正常。/proc 检查脚本不依赖 `ps`，直接读 `/proc/<pid>/stat`。

**克隆和路径提交**

- 14:20 `GIT_OPTIONAL_LOCKS=0 git clone --no-hardlinks $IV0 $RC && git -C $RC checkout -b rr 9374de0`，`git remote set-url --push origin DISABLED_no_push`。克隆前后 `$IV0/.git`、`index`、`HEAD`、`refs/heads`、`refs/heads/master`、`objects` 的 mtime 不变（`logs/m0/src_git_mtime_{before,after}.txt`）。
- 提交 `732ac1d`：只改 3 行，`env.sh`、`env_client.sh` 的 `export IV=$ZW_ROOT/ici_vla` → `export IV=$ZW_ROOT/ici_rr/code`；`scripts/run_queue.py` 的 `IV = pathlib.Path(".../ici_vla")` → `.../ici_rr/code`。注释里的 "ici_vla" 是项目名，没改。
- `printf '/data\n/models\n/envs\n' >> $RC/.git/info/exclude`，然后 `ln -s $IV0/{data,models,envs} $RC/`。`git status --ignored` 把三个软链接列为忽略。
- `mkdir -p $RC/logs $RC/outputs/{cells,m0,m1,m2}`。
- 依赖（同样 `--no-hardlinks`、禁推送；源仓库 `.git` 的 mtime 前后不变，`logs/m0/clones_git_mtime_*.txt`）：
  - `$RC/clones/pb_code` ← `$IV0/clones/pb_code`，检出 `35227afade0327b0881dbdbb46bff2fe26c3c1da`，`git describe` = `pc_b_m1-1-g35227af`（和 r5hcz 的 `pb_code_version` 相同）；
  - `$RC/clones/layout_lib` ← `$IV0/clones/layout_lib`，检出 `5d22a59d36930b696377c75496705edb6e49cf4c`，`git describe` = `layout_m1`。
  - 没克隆 `pa`；导入检查里没有任何模块来自 `pa`。
  - 和 r5hcz 的一点不同：r5hcz 的 layout_lib 用 sparse checkout 把 `env_cf.sh`、`env_vid.sh`（里面写着旧 shared 目录）排除在工作区外。本任务照任务书只做 clone + checkout，这两个文件在工作区里，但没有任何东西 source 它们；`grep -rl /high_perf_store3/users/fuhu/shared $RC/clones`（不含 `.git`）只有这两个文件。
- 之后的提交 `c343e4f` 只加了 `scripts/rr_*`。`git diff 9374de0 rr --stat`：`env.sh`、`env_client.sh`、`scripts/run_queue.py` 各 1 行，其余都是 `scripts/rr_*`；`git diff 9374de0 rr -- iv/` 为空（0 行）。

**导入检查**（`scripts/rr_import_check.py`，`logs/m0/import_check_{client,server}.json`，都 ok）

- `env_client.sh`（`conda_envs/openpi`）：`libero.libero.__file__` = `$SH/libero/LIBERO/libero/libero/__init__.py`；`iv.__file__` = `$RC/iv/__init__.py`，`libero_icl.__file__` = `$RC/clones/pb_code/libero_icl/__init__.py`，`layout_eval.__file__` = `$RC/clones/layout_lib/lib/layout_eval.py`（`VERSION` = `layout_m1`）；`iv.consts.IV` = `iv.eval_main.IV` = `$RC`；`libero_icl.eval_libero`、`layout_eval`、`eicl.cf_colorspace_eval`、`eicl.libero_subtasks`、`iv.eval_main`、`iv.client` 都能导入；`sitecustomize` 来自 `$RC/lib/iv_site`。已加载的模块里没有一个的真实路径在 `$IV0` 下。
- `env.sh`（`$RC/envs/vlm/bin/python`）：`import iv.consts; print(iv.consts.IV)` 打印 `$RC`；`iv.server.IV` = `$RC`；`importlib.metadata`：vllm 0.19.1、torch 2.10.0、transformers 5.5.4、flashinfer-python 0.6.6、triton 3.6.0。除了 `$IV0/envs/` 下的包（经软链接只读加载，244 个模块），没有模块来自 `$IV0`。
- 两个环境脚本在 `$RC/.cache/` 下建了缓存目录（`ls $RC/.cache`），没有写 `$IV0`。

**三个 sha256**（14:32:43–14:34:23，`outputs/m0/sha256_start.txt`）

| 文件 | sha256 |
|---|---|
| `$IV0/outputs/policy/r3/step_4000/model.safetensors` | `74f9c025abcd94fddd6a2e7adea5a1ea8aa59d2b0da7178c1a5c79ae31095f56` |
| `$IV0/outputs/policy/r1/step_4000/model.safetensors` | `2844319d4ba8420512a479ef6e8ad4cdc9466252630fbc3fe65fb4b8d1562ac0` |
| `$IV0/outputs/retriever/round_1/model.safetensors` | `7520df32f83842d217d43ba79622f57e0ae1542c17eacd7c8344d2a5083b73b6` |

- `$RR/.t0` 建于 14:32:43。建之前查过：第 6 节 `find` 的 8 个路径里最新的文件分别是 data 12-08 10:08、models 12-08 10:22、envs 12-08 08:59、policy/r1 12-09 09:33、policy/r3 12-09 05:08、retriever 12-08 10:00、val/r1 12-09 09:39、val/r3 12-09 05:28，都早于 `.t0`。

**cell 文件**（`scripts/rr_make_cells.py`，`outputs/cells/{b0,r1,a,a0,b,c}.json` 和 `groups.json`）：每组 16 个 cell、80 次；先 8 个 `init_offset` 40（task_index 0、1、10、11、20、21、30、31），再 8 个 45；`out_dir` = `$RC/outputs/rr/<组>/i<init_offset>/<suite>`。

**/proc 检查脚本**（`scripts/rr_proc_check.py`）：按 `run_queue.py` 的会话号收集客户端，按它起的每个服务端的进程组收集服务端和改了名的 `VLLM::EngineCore`，再加所有后代；读 `/proc/<pid>/fd` + `fdinfo` 的 `flags`、`/proc/<pid>/maps` 的权限。违规：旧 shared 目录或 `~/.cache/huggingface/lerobot` 下的任何路径；`$IV0` 下 `flags & 3` 为 1 或 2 的 fd；`$IV0` 下的 `rw-s` 映射。
- 空跑自检（`--selftest`，`outputs/m0/proc_selftest.json`）：一棵假的进程树（假 queue 起一个新会话的假服务端和一个同会话的假客户端，假服务端再起一个同进程组的子进程），把临时目录当成 `$IV0` 和旧目录，故意埋 4 个违规（写模式 fd、读写 fd、`rw-s` 映射、旧目录下的 fd）和 3 个不算违规的（只读 fd、`r--s` 映射、`$IV0` 外的写模式 fd）。脚本找到 4 个进程、正好这 4 个违规；用真实前缀再查一遍，0 个违规，并看到了经 `$RC/data` 软链接只读打开的 `$IV0/data/stats.json`。**通过**。

**渲染自检：GPU 2 和 GPU 5 和第 1.4 节的值不同**（`outputs/m0/render_check.json`、`render_check_run2.json`、`render_check_run3.json`、`render_summary.json`，日志 `logs/m0/render_*.txt|log`）

- 14:21:57 按第 7 节的命令跑（`source $RC/env_client.sh; cd $RC/clones/pb_code; python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $RC/outputs/m0/render_check.json`）：GPU 0、1、3、4、6、7 是 `top_sum` 17989059、`wrist_sum` 18617173；**GPU 2 是 17990747 / 18617922，GPU 5 是 17988044 / 18618377**，`all GPUs rendered identical frames: False`。
- 又跑了两遍 8 卡同时的，以及 GPU 2、5、3 各 3 遍单卡依次跑的：GPU 0、1、3、4、6、7 每次都和预期值相同（GPU 3 是 6/6）；**GPU 2 是 0/6，GPU 5 是 0/6，而且每次的值都不一样**（GPU 2 的 `top_sum` 在 17989372–17992517 之间，GPU 5 在 17988044–17991563 之间）。`std` 都在 50.26–50.27 / 63.29–63.30，不是空白画面。
- 逐像素比（`scripts/rr_render_diff.py`，`outputs/m0/render_frames/gpu{0,1,2,5}.npz`）：GPU 1 和 GPU 0 逐像素相同；GPU 2 的俯视图有 2,151/50,176 个像素（4.3%）和 GPU 0 不同，最大差 57，不同的像素平均差 2.8 个灰度级，散在整幅图上；腕部图 1,696 个像素（3.4%），最大差 26；GPU 5 类似（2,135 个、最大 54；腕部 1,813 个、最大 47）。
- 只是渲染的问题，CUDA 计算没有问题：`scripts/rr_cuda_det.py` 在 8 张卡上各算两遍固定种子的 bf16 / fp32 4096² 矩阵乘和一个卷积，8 张卡 × 2 遍的结果哈希全部相同（逐位）。
- `nvidia-smi -q`：GPU 2、5 和 GPU 0 在 ECC（全 0）、重映射行（无）、时钟、温度、功耗上没有区别。机器上没有别的计算进程。
- robosuite 要求 `MUJOCO_EGL_DEVICE_ID` 在 `CUDA_VISIBLE_DEVICES` 里（`CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=2` 直接断言失败），所以客户端只能在自己 `CUDA_VISIBLE_DEVICES` 的那张卡上渲染。
- **这是第 9 节第 2 条（渲染自检和第 1.4 节的值不同）。已停下来问用户；在得到答复之前不打 `rr_m0`、不启动任何评测。**
- **用户的决定（12-10 06:14 收到）：选方案 1**：照原设计用 8 张卡，接受 GPU 2、5 的渲染噪声。门槛的 40 次里有 10 次的第一轮在这两张卡上（cell 2 = goal 8、cell 5 = object 4，初始状态 40–44）。如果 G1/G2/G3 因此没过，再停下来问。其余 cell 跑在哪张卡上由 `run_queue.py` 按空闲顺序分，这两张卡上的随机性不偏向哪一组。每份结果都记了 `args.server.gpu`，报告里会按卡分开列出门槛的比对。
- **M0 收尾**（12-10 06:14–06:15）：恢复后重新查过：8 卡 3 MiB、0%，没有计算进程；第 6 节的 `find`（`outputs/m0/find_pre_m1.txt`）为空。新加 `scripts/rr_preflight.py`（端口、GPU、新 tag、`out_dir` 为空）和 `scripts/rr_launch.sh`（第 3.3 节的启动命令，`setsid nohup`），提交 `9427ab6`，打 tag **`rr_m0`**（annotated）。`git describe --tags --always --dirty` = `rr_m0`。
- **计时**：12-09 14:37 停下来问用户，12-10 06:14 收到答复，中间约 15.6 小时没有任何进程在跑。第 8 节的预算只算实际工作时间，不算这段等待（自己的决定）。

## M1 门槛（12-10 06:15 – ）

### 第一次 `b0`（tag `rr_b0`）：GPU 2、5 的客户端崩溃，之后报 `blank camera image`

- 06:15:32 `bash scripts/rr_launch.sh b0 rr_b0 m1`。启动前检查（`outputs/m1/preflight_rr_b0.json`）：端口 8400–8407 空闲，8 卡只有保活进程（pgid 716），tag 是新的，`out_dir` 为空。命令（`logs/rr_b0.log` 第一行）：`python3 $RC/scripts/run_queue.py --cells $RC/outputs/cells/b0.json --gpus 0,1,2,3,4,5,6,7 --slots 1 --tag rr_b0 --policy r3=$IV0/outputs/policy/r3/step_4000 --encoder $IV0/outputs/retriever/round_1 --threshold 0.65 --base_port 8400`，run_queue.py pid 3166412（= 会话号）。
- 06:33 8 个服务端就绪（库编码 792–796 s；r5hcz 是 586 s）。06:44 结束：**9 个 cell done，7 个 failed**（`logs/rr_b0/queue_status.json`）。
  - cell 2（goal 8，i40，GPU 2）和 cell 5（object 4，i40，GPU 5）的第一次尝试跑了 250–255 s 后都以 rc −6（SIGABRT，没有 Python 回溯）退出，时间差不多（06:37:5x–06:38:2x）。
  - 之后在 GPU 2、5 上起的每个客户端，在第 0 步（等待 10 步之后的第一帧）都报 `RuntimeError: blank camera image (std 0.0–1.5, wrist 0.0): broken EGL rendering`，15–20 s 退出。cell 2、5、10、11、12、13、14 各失败 3 次，记为 failed。cell 15（spatial 4，i45）前两次在 GPU 2/5 上失败，第三次分到 GPU 1，跑完。
  - GPU 0、1、3、4、6、7 上的 cell 全部跑完：i40 的 0、1、3、4、6、7，i45 的 8、9、15。
  - **这是第 9 节第 2 条（评测循环报 `blank camera image`）和第 6 条（同一个 cell 失败 3 次）。已停下来问用户。** 06:44 `run_queue.py` 自己停掉了服务端；之后查过没有残留进程，端口空闲。
- 运行中没有做 /proc 检查：06:20–09:24 这段时间本会话没有在执行（工具调用之间断了约 3 小时），回来时这一轮已经结束。重跑时补做。
- 跑完以后的 `find`（`outputs/m1/find_after_rr_b0.txt`）：为空。

**跑完的 cell 和 r5hcz 逐位相同**（`logs/m1/partial_gate_rr_b0.txt`，用 `scripts/rr_gate.py` 的比对函数只比已经跑完的 i40 部分）：GPU 0、1、3、4、6、7 上的 30 次试验，第 0 个查询的检索 30/30 名次相同、相似度差 0.0；`n_tokens` 30/30 相同；置信度差全是 0；每次试验的逐次查询记录（检索到的 id、T_sub、`n_tokens`）30/30 完全相同；成功 1 对 1。这 6 份结果的第 3.3 节检查全部通过。

**原因：EGL 设备 2 和 5 渲染有问题，它们不是 CUDA 的 GPU 2、5**（`logs/m1/egl_devices.json`、`render_by_egl_index.txt`、`render_under_load.txt`、`render_probe_after_b0.txt`）

- robosuite 用 `MUJOCO_EGL_DEVICE_ID` 去索引 `eglQueryDevicesEXT()` 的列表。这个列表的顺序和 CUDA / nvidia-smi 不一样（`scripts/rr_egl_devices.py`，每个 EGL 设备的 DRM 文件和它背后的 PCI 地址）：EGL 0–7 依次是 PCI `6b:02.0`、`6b:03.0`、`69:02.0`、`69:03.0`、`67:02.0`、`67:03.0`、`65:02.0`、`65:03.0`，即 nvidia-smi 的 GPU 6、7、4、5、2、3、0、1；EGL 8、9 是 card8、card7 的重复，用不了（`'MjRenderContextOffscreen' object has no attribute 'con'`）。设不设 `CUDA_VISIBLE_DEVICES`，这个列表都一样。
- 不设 `CUDA_VISIBLE_DEVICES`、逐个 EGL 设备渲染：只有 **EGL 2（PCI 69:02.0，nvidia-smi GPU 4）和 EGL 5（PCI 67:03.0，nvidia-smi GPU 3）** 和预期值不同，其余 6 个都是 17989059 / 18617173。所以 M0 里"GPU 2、GPU 5 渲染不对"，实际是这两块物理卡的 EGL 渲染不对。
- 所以评测时，GPU 2 的客户端在物理 GPU 4 上渲染，GPU 5 的客户端在物理 GPU 3 上渲染，也就是服务端 4 和 3 所在的卡。这两个客户端崩溃之前，服务端 3、4 生成得很慢：cell 3、4 第 0 次试验的平均生成时间 24.6 s、25.3 s 一个查询（r5hcz 3.2 s、3.4 s），第 0 次试验 323 s、317 s（r5hcz 50 s、51 s）。两个客户端退出以后恢复到 3.0–3.2 s。结果本身不受影响（上面的逐位比对）。
- 服务端停掉以后，EGL 2、5 又能渲染（不是空白，但仍有噪声）。拿 45 GiB 显存加矩阵乘压着物理 GPU 2 再渲染（`scripts/rr_egl_load_probe.py`），也不是空白。所以单靠负载复现不出空白画面。空白画面是在那次 SIGABRT 之后、服务端还在跑的时候出现的。
- 同一个 EGL 设备上同时跑两个渲染（`logs/m1/render_two_per_device.txt`，EGL 4 和 EGL 3 各两个进程）：4 个结果都等于预期值。
- 09:4x 停下来问用户，给了三个方案：A 只用 6 张卡（`--gpus 0,1,3,4,6,7`，客户端渲染在 EGL 0、1、3、4、6、7，不改代码）；B 8 个服务端照旧，只把 GPU 2、5 的客户端挪到 EGL 4、3 上渲染（新加 `scripts/rr_run_queue.py`）；C 停止。两种方案下 b0 都用新 tag `rr_b0_2` 重跑，已完成的 9 个 cell 按 `run_queue.py` 的规则跳过。
