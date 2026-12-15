# pi0_check A: execution record (GOAL.md section 3, milestones section 8 A)

Host for everything below: t-20261202200040-r5hcz-worker-0 (r5hcz), 8x H20. Times are UTC (`date -u`).
Paths: `$ZW=/high_perf_store3/users/fuhu/zero-wam`, `$PA=$ZW/pi0_check/A`, `$CO=$ZW/cf_official`.

## 2026-12-05 05:55 M0 environment check done (t-20261202200040-r5hcz-worker-0)

Note on the clock: the first commands of this session printed 2026-12-04 16:28-16:35 UTC, the next ones 2026-12-05
05:52 UTC (the session was paused in between; nothing ran). All times below are the ones the commands printed.

- `hostname` = t-20261202200040-r5hcz-worker-0.
- **GPUs idle**: 2026-12-04 16:28 and again 2026-12-05 05:53, 8x H20 with 3 MiB / 97871 MiB used each, 0 % utilisation,
  `nvidia-smi --query-compute-apps` empty. (The container entrypoint runs a keep-alive script of another project,
  `/high_perf_store3/evad-autolabeling/fuhu/spatialforcing_openpi_sf_offline/scripts/run_keep_gpu_alive_8gpu.sh`, with
  `AUTO_PAUSE=1`, `AUTO_RESUME_DELAY=30`, `MEMORY_GB=2.0`: it holds no GPU memory now and pauses while other GPU
  processes run. Not touched.)
- **`$PA`**: `git init`, local identity root@<hostname>, `.gitignore` as GOAL.md 3.1 (cfo/, code_cf/, layout_lib/,
  assets/, checkpoints/, envs/, outputs/, logs/, .cache/, PROGRESS.md; plus `__pycache__/`, `*.pyc`).
- **Read-only clones** (detached HEAD, `git status` clean):
  - `cfo` = clone of `$CO` at `official_m1` = 176de5b83e2e95382f78ffd514bdc211a4bb2bb7;
  - `code_cf` = clone of `contextflow_pi05/code` at `demo_swap_m1` = 808064fe71a21cb921ab0f3dcf39995e52386c11;
  - `layout_lib` = clone of `layout_test` at `layout_m1` = 5d22a59d36930b696377c75496705edb6e49cf4c.
- **Official code**: `$CO/code_official` HEAD c6dee891f0afd520aec5a8869891e9b06b99f856, no tracked changes
  (`git --no-optional-locks status --short --untracked-files=no` empty); LIBERO submodule f78abd68.
- **Server / training env** (`$CO/tools/fallback_env/bin/python`, used read only): imports the official `openpi` from
  `$CO/code_official/src`, `lerobot` from `tools/fallback_env/.../site-packages/lerobot`; its `direct_url.json` names
  `$CO/.cache/lerobot_6674e368249472c91382eb54bb8501c94c7f0c56.tar.gz` with sha256 509d8fb8...3317, and that file has this
  sha256 (= lerobot @ 6674e368). Python 3.11.16, jax 0.5.3, flax 0.10.2, orbax-checkpoint 0.11.13, optax 0.2.8,
  datasets 2.21.0, huggingface-hub 0.36.2, numpy 1.26.4, torch 2.7.1+cu126, transformers 4.53.2, websockets 14.2.
  `get_config("pi0_libero_without_delta")`: 30000 steps, ema_decay 0.99.
- **pi0_base**: `/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params` exists, 24 files,
  12,014,416,199 bytes (orbax OCDBT; `_CHECKPOINT_METADATA` commit timestamp 1738115428).
- **Render check** (`lib/pc_render_check.py` = `cappro/code/contextflow/render_check.py`, video_icl 73fdea5, with the
  child started as `-m pc_render_check`; env `env_client.sh`; `outputs/report/render_check.json`,
  `logs/m0/render_check.log`): all 8 GPUs `top_sum` 17989059, `wrist_sum` 18617173, top_std 50.26, wrist_std 63.29,
  `all_identical: true` = the r5hcz values of `$ZW/cappro/PROGRESS.md` M0.

Environment scripts written (all caches under `$PA/.cache`):
- `env_train.sh`: `$CO/env_server.sh` with TMPDIR / XDG_CACHE_HOME / HF_DATASETS_CACHE / JAX_COMPILATION_CACHE_DIR
  (`$PA/.cache/jax/<hostname>`) moved, JAX_DEFAULT_MATMUL_PRECISION not set, WANDB_MODE=disabled, `$PA/lib` on
  PYTHONPATH. HF_LEROBOT_HOME (pointed into `$CO/.cache`, not read by lerobot @ 6674e368) left unset; LEROBOT_HOME unset.
- `env_server.sh`: `$CO/env_server.sh` with the caches moved and `$PA/lib` on PYTHONPATH (keeps
  JAX_DEFAULT_MATMUL_PRECISION=float32 as the original).
- `env_client.sh`: `$CO/env_client.sh` with `$CO/{code_cf,layout_lib,lib}` -> `$PA/...`, caches under `$PA/.cache`.
- `env_official_client.sh`: `$CO/env_official_client.sh` for `examples/libero/main.py` (no LEROBOT_HOME: main.py
  does not read tasks.jsonl), LIBERO config copied to `$PA/.cache/libero_config_official`.
- Decision: `lib/sitecustomize.py` (copy of the cappro guard) keeps numpydantic from rewriting
  `conda_envs/openpi/.../numpydantic/ndarray.pyi` at import time (openpi.shared.normalize imports numpydantic). That
  file's mtime is 2026-12-05 02:45:30, i.e. other sessions rewrite it; with the guard none of this task's processes do.
- Decision: the official `scripts/train.py` sets `jax_compilation_cache_dir` to `~/.cache/jax`
  (`/high_perf_store3/users/fuhu/.cache/jax`, read only for this task). `lib/pc_train.py` redirects exactly that
  `jax.config.update` call to `$JAX_COMPILATION_CACHE_DIR` (in-process, no official file changed).

**M0 acceptance**: host recorded; 8 GPUs idle; render check identical on 8 GPUs with the expected sums; code_official
at c6dee89; fallback_env imports the official code, lerobot @ 6674e368; pi0_base present (24 files, 12.0 GB); the
three clones at official_m1 / demo_swap_m1 / layout_m1. M0 passed.

## 2026-12-05 06:45 M1 in progress: configs, norm-stats paths, client, dry runs (t-20261202200040-r5hcz-worker-0)

Code (`$PA`, commits c5cd232, afaaa36; nothing in code_official changed):
- `lib/pc_configs.py`: `pc_a32` / `pc_a40` = `dataclasses.replace` of the official `pi0_libero_without_delta`
  (GOAL.md 3.3 table); `register()` adds them to `openpi.training.config._CONFIGS_DICT` of the running process.
- `tests/test_configs.py` (CPU, `logs/m1/test_configs.log`): 6 passed. `pc_a32.train_episode` = the 1350 episodes of
  `meta/episodes.jsonl` whose task_index is not in {1, 5, 10, 17, 25, 28, 35, 36} (223,060 frames, 32 tasks); `pc_a40`:
  None (1693 episodes, 273,465 frames); the 8 `LIBERO_UNSEEN_TASKS` map to exactly those task indices; field diff to
  `pi0_libero_without_delta`: only name, data.base_config.local_files_only, (A32: data.remove_task_list,
  data.episode_json_path), ema_decay, weight_loader.params_path, num_workers, keep_period, wandb_enabled,
  assets_base_dir, checkpoint_base_dir, exp_name; recipe values checked (30k, batch 32, seed 42, cosine 1000 / 2.5e-5 /
  30k / 2.5e-6, AdamW 0.9 / 0.95 / clip 1.0, save_interval 5000, fsdp 1, use_delta_joint_actions False).
- `lib/pc_norm_stats.py` (+ `scripts/norm_stats.sh`): the official `scripts/compute_norm_stats.py main(config_name)`
  for the registered derived configs (legacy path, default `use_delta_joint_actions=True`), and its fast branch
  (`openpi.training.libero_norm_stats`) for the derived configs.
- **Subset check of the two paths** (`python -m pc_norm_stats subset_check`, `outputs/norm_stats/subset_check.json`,
  `logs/m1/norm_stats_subset_check.log`): 8 A32 episodes (first two of task_index 0, 12, 24, 33: episodes 0, 18, 382,
  383, 813, 818, 1267, 1269; 1467 frames). **Not bitwise equal**: state q99 differs in dims 2 and 3 (max 5.0e-4); mean,
  std, q01 of state and all action statistics are bitwise equal. Diagnosis (same file): the 366 accumulated samples
  (state [32], actions [50, 32]) of the legacy dataset (images decoded, official transforms) and of the numeric dataset
  are bitwise equal; the two accumulators on the same samples differ. `SparseRunningStats._update_histograms`
  compares the float32 values with the numpy float64 scalar `edges[-1]` (`values == edges[-1]`), which NumPy 1.26 does
  in float32: for the first value of a dimension (edges min - 1e-10 .. max + 1e-10 with min == max) the comparison is
  true and the value goes to the last bin (np.histogram of `RunningStats` puts it in bin 2500); when a later value
  lowers the minimum, `_adjust_histograms` drops that count (state dims 1, 2, 3, 7: 1466 instead of 1467 counts).
  **Decision**: the statistics the trainings use come from the legacy path, i.e. the official main() itself
  (GOAL.md 3.4 allows the fast path only if the outputs are bitwise equal). The legacy path decodes every image four
  times (about 1 h per config here); the fast path is computed as well and compared on the full data.
- Full statistics running (`scripts/norm_stats.sh pc_a40` / `pc_a32`, two processes started 06:13 / 06:14,
  `logs/m1/norm_stats_pc_a40.log`, `..._pc_a32.log`). A first single process for both configs (06:07,
  `logs/m1/norm_stats_full_sequential_stopped.log`) built the A40 arrow cache and was stopped at 4 % of the A40 loop to
  run the configs in parallel. HF arrow caches (`$PA/.cache/hf_datasets/parquet/`): A40 33 GB built by that first
  process alone (06:07-06:09), A32 27 GB built by the pc_a32 process alone (06:14-06:15; the pc_a40 process reused its
  cache: no "Generating train split" in its log), subset 178 MB.
- `lib/pc_serve.py`, `lib/pc_client.py`, `lib/pc_eval.py` (from `cfo/lib/official_client.py`, `official_eval.py`),
  `lib/pc_official_client.py` (from `cfo/lib/m2a_client.py`, adapted to `examples/libero/main.py`: its video file
  name has no episode number, so the kept videos are renamed `..._ep<NNN>_<outcome>.mp4`), `scripts/eval_cell.sh`,
  `scripts/official_client_job.sh`, `scripts/run_cells.sh` (ports 8600 + 10 g + slot).
- `tests/test_client.py` (EGL GPU 0, `logs/m1/test_client.log`): 7 passed. For trial 0 (init state 0, env.seed(7),
  after the 10 settle steps) the request of PcPolicy through `eval_libero.run_task` equals the request of the official
  `main.py` (official LIBERO submodule, runpy, recorder client): the four fields observation/image,
  observation/wrist_image, observation/state, prompt; images uint8 and state float64 bit for bit; S1 original
  rendering and O2 colour fix. With `--instruction butter` / `empty` (O1, O2) images and state are still bit for bit
  main.py's and only the prompt differs ('pick up the butter and place it in the basket' / '').
- `lib/pc_train.py` + `scripts/train.sh`: official `scripts/train.py main(config)` with the derived config object.
  Records `outputs/train/<config>/<exp>/{info.json,metrics.jsonl,steps.jsonl}` (wrapping `init_wandb`'s wandb.log and
  the progress bar class; the training computation is untouched).

Dry runs (GPUs 0-3 / 4-7, statistics of the fast path in `$PA/.cache/dryrun/assets`, checkpoints in
`$PA/.cache/dryrun/ckpt`, deleted afterwards):
- 30 steps each (06:26-06:31, `logs/m1/train/pc_a*_dry1_async_dirs.log`): both train (step-0 loss A32 1.9658, A40
  2.5659; peak 55.4 GB per GPU of the 92 GB limit; 2.6 s/step for steps 10-20 with both running and the two norm-stats
  processes on the CPU). **Checkpoint save broken**: pc_a40's step-29 checkpoint had an empty `assets/` (no
  norm_stats.json), pc_a32's save failed with `FileExistsError: .../29.orbax-checkpoint-tmp-0` and the process hung
  holding GPUs 0-3 (killed). Cause: orbax-checkpoint 0.11.13 creates the step and item temporary directories in
  background futures (`AsyncOptions.create_directories_asynchronously=True`), while openpi's `CallbackHandler.async_save`
  writes `assets/<asset_id>/norm_stats.json` immediately (`mkdir(parents=True)`); orbax then found the step directory
  already there and removed it ("Removing existing directory since it is not finalized", pc_a40) or lost the race to
  create it (pc_a32). **Fix** (`pc_train.synchronous_checkpoint_directories`, in-process): `ocp.AsyncOptions` gets the
  default `create_directories_asynchronously=False` (dataclass subclass; checkpoints.py looks it up at call time), so
  orbax creates the step directory, then the item directories, before any item is written. Saved content unchanged.
- 10 steps each with the fix (06:35-06:41, `logs/m1/train/pc_a*_dry.log`): step-0 losses identical to the first dry runs
  (1.9658 / 2.5659); both step-9 checkpoints contain `assets/physical-intelligence/libero/norm_stats.json`, byte-identical
  to the statistics the training loaded; no orbax warning. (The first pc_a32 retry hit OOM because the hung process
  still held GPUs 0-3: `logs/m1/train/pc_a32_dry2_oom_old_process.log`.)
- Server test on the pc_a40 step-9 dry checkpoint (GPU 4, port 8640, `logs/m1/srvtest/`): `pc_serve` ready in 13.8 s,
  8.7 GB GPU memory (MEM_FRACTION 0.25, no preallocation); `pc_eval` O2, 1 trial, `--instruction empty`: 280 steps,
  56 inferences, 17 s; task_05.json / .layout.json / video written; the server reported prompt '' for all 56
  inferences and step 9; texture colourspaces {'auto': 2, 'linear': 12} = b0h's.

## 2026-12-05 07:52 M1 done (t-20261202200040-r5hcz-worker-0)

**Normalization statistics** (official `compute_norm_stats.main(<config>)`, legacy path, default
`use_delta_joint_actions=True`; `logs/m1/norm_stats_pc_a32.log`, `..._pc_a40.log`):
- `assets/pc_a32/physical-intelligence/libero/norm_stats.json` (sha256 20c3f112..., 3544 s) and
  `assets/pc_a40/physical-intelligence/libero/norm_stats.json` (sha256 1f6c9117..., 4753 s).
- On the full data the fast path gives byte-identical files for both configs (`outputs/norm_stats/full_check_pc_a32.json`,
  `..._pc_a40.json`: bytes_equal true; the subset difference does not occur here). The trainings read the legacy files.
- **Against ContextFlow_run1** (`python -m pc_norm_stats compare`, `outputs/report/norm_stats_compare.json`):
  A32 (same 32 training tasks) differs by up to 0.085 (actions q01 dim 4; mean up to 0.029, std up to 0.076; e.g.
  state mean dim 3: A32 2.9484, run1 2.9723; actions mean dim 3: A32 -2.9470, run1 -2.9716). **A40 (all 40 tasks)
  matches run1**: state / actions mean and std bitwise equal, quantiles within 6.4e-7. So the statistics carried by the
  official ContextFlow_run1 checkpoint were computed on all 1693 episodes, including the 8 held-out tasks, although
  run1 was trained on the 32 tasks. Recorded for the report; A keeps the official default flow per config (A32's
  statistics on its own 32 tasks), as GOAL.md 3.4 says.
- Both files show the delta-statistics pattern of GOAL.md 1.4 (actions mean dim 3 = -2.947 / -2.972 ~ -state mean dim 3).

**Speed test** (`scripts/train.sh <config> --exp_name speed --num_train_steps 200`, both at once on GPUs 0-3 / 4-7,
07:33-07:45; `logs/train/pc_a*_speed.log`; `python -m pc_monitor speed` -> `outputs/train/speed_speed.json`):
- pc_a32 2.574 s/step, pc_a40 2.576 s/step (steps 20-190); peak 51.6 GiB per GPU (limit 85.7 GiB at
  MEM_FRACTION 0.9); losses step 0 / 100: 1.966 / 0.565 (A32), 2.566 / 0.713 (A40); step-199 checkpoints saved with
  their norm_stats.json; no "Generating train split" in either log (arrow caches reused).
- Estimate: 30k steps x 2.575 s = 21.5 h, both at once. Below 30 h, so the two run concurrently as planned (no switch
  to sequential 8-GPU runs); below the 36 h stop threshold.

**Smoke test** (`scripts/m1_smoke.sh`, 07:46-07:49, step-199 checkpoints, `outputs/smoke/`, `logs/m1/smoke/`):
- O2, 2 trials per cell: a32 `true` / `butter` / `empty` as three pairs at once on GPU 0, a40 `true` alone on GPU 1.
  All four cells wrote task_05.json, task_05.layout.json and videos/task_05_trial_0_failure.mp4; 0/2 each (200-step
  model, every trial a 280-step timeout, 56 inferences). The server reported the prompt actually sent for all 112
  inferences of each cell ('pick up the tomato sauce ...' / 'pick up the butter ...' / '') and step 199.
- Official client (main.py via `lib/pc_official_client.py`), libero_object, 1 trial per task (GPU 2): 10 episodes,
  libero_object.json + .episodes.json + 10 videos, server metadata a32 / step 199 recorded, 4 request fields, the
  server's prompt per task = the task language. (The EGL error at interpreter exit is robosuite's renderer destructor,
  exit code 0.)
- `lib/pc_numbers.py` check on these files: only the expected flags (no pc_a_m1 tag yet; N = 1 / 2 trials).
- Measured: each server process 8.6-8.7 GB GPU memory (nvidia-smi, `logs/m1/smoke/nvidia_smi.csv`; MEM_FRACTION 0.25,
  no preallocation), clients only EGL contexts; GPU 0 with 3 pairs 26.0 GB in total. Trial time (280-step timeout):
  15.5-15.9 s / 12.8-13.1 s with 3 pairs on the GPU, 14.4 / 11.6 s alone (~10 % slower). **Decision: 3 pairs per GPU**
  (24 slots) for M3.
- The speed-run checkpoint directories `checkpoints/pc_a{32,40}/speed` were deleted after the smoke test (GOAL.md
  3.5); `outputs/train/pc_a*/speed/` (records) kept.

**LeRobot dataset (M1 check)**: `find -L .../physical-intelligence/libero/meta .../data -newermt "2026-12-04 16:00:00
UTC"` lists nothing; the listing with sizes and mtimes (`logs/lerobot_check/snapshot_m1_end.txt`, 1703 entries) is
identical to the one taken before the first data access (`snapshot_m1_start.txt`).

**M1 acceptance**: 3.3 configs and tests (6 passed), 3.4 statistics (official default flow, compared with run1),
3.6 server / client / tests (7 passed) and smoke test, speed test done. Tag `pc_a_m1` set on the commit below.

## 2026-12-05 07:52:43 M2 training watch (auto: lib/pc_monitor.py, t-20261202200040-r5hcz-worker-0)
- watch started (pid 635079, interval 300 s, exp run)
- 2026-12-05 07:52:46 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 139 GB

## 2026-12-05 07:58 M2 started (t-20261202200040-r5hcz-worker-0)

- `scripts/m2_start.sh` (07:51:43): `scripts/train.sh pc_a32` on GPUs 0-3 and `scripts/train.sh pc_a40` on GPUs 4-7 at
  once (setsid nohup; `logs/train/pc_a32_run.log`, `pc_a40_run.log`; records `outputs/train/pc_a*/run/`), PA `pc_a_m1`.
  Step-0 loss 1.9658 (A32) / 2.5659 (A40), the same as in the dry and speed runs (same seed, same first batch). Arrow
  caches reused (no "Generating train split").
- Watch `lib/pc_monitor.py watch` (pid 635079, every 300 s): loss line every 1000 steps below, alerts, hourly LeRobot
  and $PC size checks. First hourly check: 0 newer LeRobot files, $PC 139 GB.
- `scripts/m3_after_m2.sh` waits for both trainings and their checkpoints 10000 / 20000 / 29999, then starts M3
  (`run_cells.sh SET=m3 TAG=M3`, 3 pairs per GPU) unless the watch raised an alert.
- 2026-12-05 08:36:59 pc_a32 step 1000: loss 0.0380 (mean of the window 0.0944), grad_norm 0.493, 2.57 s/step, ETA 20.7 h
- 2026-12-05 08:36:59 pc_a40 step 1000: loss 0.0392 (mean of the window 0.1104), grad_norm 0.550, 2.57 s/step, ETA 20.7 h
- 2026-12-05 08:52:47 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 139 GB
- 2026-12-05 09:19:53 pc_a32 step 2000: loss 0.0323 (mean of the window 0.0346), grad_norm 0.379, 2.57 s/step, ETA 20.0 h
- 2026-12-05 09:19:52 pc_a40 step 2000: loss 0.0335 (mean of the window 0.0354), grad_norm 0.433, 2.57 s/step, ETA 20.0 h
- 2026-12-05 09:52:48 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 139 GB
- 2026-12-05 10:02:47 pc_a32 step 3000: loss 0.0309 (mean of the window 0.0314), grad_norm 0.374, 2.57 s/step, ETA 19.3 h
- 2026-12-05 10:02:45 pc_a40 step 3000: loss 0.0318 (mean of the window 0.0321), grad_norm 0.407, 2.57 s/step, ETA 19.3 h
- 2026-12-05 10:45:41 pc_a32 step 4000: loss 0.0296 (mean of the window 0.0299), grad_norm 0.330, 2.57 s/step, ETA 18.6 h
- 2026-12-05 10:45:39 pc_a40 step 4000: loss 0.0301 (mean of the window 0.0305), grad_norm 0.344, 2.57 s/step, ETA 18.6 h
- 2026-12-05 10:52:50 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 139 GB
- 2026-12-05 11:28:34 pc_a32 step 5000: loss 0.0286 (mean of the window 0.0287), grad_norm 0.313, 2.57 s/step, ETA 17.9 h
- 2026-12-05 11:28:32 pc_a40 step 5000: loss 0.0289 (mean of the window 0.0291), grad_norm 0.319, 2.57 s/step, ETA 17.9 h
- 2026-12-05 11:52:51 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 201 GB
- 2026-12-05 12:11:38 pc_a32 step 6000: loss 0.0270 (mean of the window 0.0277), grad_norm 0.270, 2.58 s/step, ETA 17.2 h
- 2026-12-05 12:11:35 pc_a40 step 6000: loss 0.0276 (mean of the window 0.0285), grad_norm 0.292, 2.58 s/step, ETA 17.2 h
- 2026-12-05 12:52:52 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 262 GB
- 2026-12-05 12:54:31 pc_a32 step 7000: loss 0.0271 (mean of the window 0.0267), grad_norm 0.284, 2.57 s/step, ETA 16.4 h
- 2026-12-05 12:54:29 pc_a40 step 7000: loss 0.0281 (mean of the window 0.0276), grad_norm 0.291, 2.57 s/step, ETA 16.4 h
- 2026-12-05 13:37:23 pc_a32 step 8000: loss 0.0251 (mean of the window 0.0261), grad_norm 0.262, 2.57 s/step, ETA 15.7 h
- 2026-12-05 13:37:20 pc_a40 step 8000: loss 0.0262 (mean of the window 0.0271), grad_norm 0.274, 2.57 s/step, ETA 15.7 h
- 2026-12-05 13:52:54 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 262 GB
- 2026-12-05 14:20:14 pc_a32 step 9000: loss 0.0252 (mean of the window 0.0254), grad_norm 0.264, 2.57 s/step, ETA 15.0 h
- 2026-12-05 14:20:10 pc_a40 step 9000: loss 0.0261 (mean of the window 0.0264), grad_norm 0.260, 2.57 s/step, ETA 15.0 h
- 2026-12-05 14:52:55 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 262 GB
- 2026-12-05 15:03:06 pc_a32 step 10000: loss 0.0248 (mean of the window 0.0247), grad_norm 0.276, 2.57 s/step, ETA 14.3 h
- 2026-12-05 15:03:01 pc_a40 step 10000: loss 0.0251 (mean of the window 0.0253), grad_norm 0.289, 2.57 s/step, ETA 14.3 h
- 2026-12-05 15:46:02 pc_a32 step 11000: loss 0.0225 (mean of the window 0.0235), grad_norm 0.222, 2.58 s/step, ETA 13.6 h
- 2026-12-05 15:45:57 pc_a40 step 11000: loss 0.0241 (mean of the window 0.0248), grad_norm 0.241, 2.58 s/step, ETA 13.6 h
- 2026-12-05 15:52:57 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 262 GB
- 2026-12-05 16:28:53 pc_a32 step 12000: loss 0.0225 (mean of the window 0.0227), grad_norm 0.239, 2.57 s/step, ETA 12.9 h
- 2026-12-05 16:28:47 pc_a40 step 12000: loss 0.0239 (mean of the window 0.0239), grad_norm 0.243, 2.57 s/step, ETA 12.9 h
- 2026-12-05 16:52:58 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 262 GB
- 2026-12-05 17:11:43 pc_a32 step 13000: loss 0.0212 (mean of the window 0.0217), grad_norm 0.227, 2.57 s/step, ETA 12.1 h
- 2026-12-05 17:11:38 pc_a40 step 13000: loss 0.0232 (mean of the window 0.0231), grad_norm 0.236, 2.57 s/step, ETA 12.1 h
- 2026-12-05 17:53:00 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 324 GB
- 2026-12-05 17:54:34 pc_a32 step 14000: loss 0.0197 (mean of the window 0.0209), grad_norm 0.204, 2.57 s/step, ETA 11.4 h
- 2026-12-05 17:54:29 pc_a40 step 14000: loss 0.0217 (mean of the window 0.0224), grad_norm 0.226, 2.57 s/step, ETA 11.4 h
- 2026-12-05 18:37:26 pc_a32 step 15000: loss 0.0192 (mean of the window 0.0197), grad_norm 0.225, 2.57 s/step, ETA 10.7 h
- 2026-12-05 18:37:20 pc_a40 step 15000: loss 0.0218 (mean of the window 0.0218), grad_norm 0.234, 2.57 s/step, ETA 10.7 h
- 2026-12-05 18:53:01 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-05 19:20:23 pc_a32 step 16000: loss 0.0180 (mean of the window 0.0188), grad_norm 0.197, 2.58 s/step, ETA 10.0 h
- 2026-12-05 19:20:15 pc_a40 step 16000: loss 0.0201 (mean of the window 0.0206), grad_norm 0.212, 2.58 s/step, ETA 10.0 h
- 2026-12-05 19:53:03 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-05 20:03:14 pc_a32 step 17000: loss 0.0170 (mean of the window 0.0176), grad_norm 0.204, 2.57 s/step, ETA 9.3 h
- 2026-12-05 20:03:06 pc_a40 step 17000: loss 0.0194 (mean of the window 0.0198), grad_norm 0.215, 2.57 s/step, ETA 9.3 h
- 2026-12-05 20:46:06 pc_a32 step 18000: loss 0.0166 (mean of the window 0.0167), grad_norm 0.198, 2.57 s/step, ETA 8.6 h
- 2026-12-05 20:45:57 pc_a40 step 18000: loss 0.0180 (mean of the window 0.0183), grad_norm 0.207, 2.57 s/step, ETA 8.6 h
- 2026-12-05 20:53:05 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-05 21:28:57 pc_a32 step 19000: loss 0.0158 (mean of the window 0.0159), grad_norm 0.198, 2.57 s/step, ETA 7.9 h
- 2026-12-05 21:28:47 pc_a40 step 19000: loss 0.0172 (mean of the window 0.0176), grad_norm 0.208, 2.57 s/step, ETA 7.9 h
- 2026-12-05 21:53:07 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-05 22:11:49 pc_a32 step 20000: loss 0.0149 (mean of the window 0.0151), grad_norm 0.187, 2.57 s/step, ETA 7.1 h
- 2026-12-05 22:11:38 pc_a40 step 20000: loss 0.0163 (mean of the window 0.0167), grad_norm 0.191, 2.57 s/step, ETA 7.1 h
- 2026-12-05 22:53:08 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-05 22:54:44 pc_a32 step 21000: loss 0.0130 (mean of the window 0.0140), grad_norm 0.171, 2.58 s/step, ETA 6.4 h
- 2026-12-05 22:54:33 pc_a40 step 21000: loss 0.0153 (mean of the window 0.0159), grad_norm 0.184, 2.57 s/step, ETA 6.4 h
- 2026-12-05 23:37:36 pc_a32 step 22000: loss 0.0123 (mean of the window 0.0128), grad_norm 0.169, 2.57 s/step, ETA 5.7 h
- 2026-12-05 23:37:23 pc_a40 step 22000: loss 0.0149 (mean of the window 0.0152), grad_norm 0.183, 2.57 s/step, ETA 5.7 h
- 2026-12-05 23:53:09 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-06 00:20:27 pc_a32 step 23000: loss 0.0120 (mean of the window 0.0123), grad_norm 0.170, 2.57 s/step, ETA 5.0 h
- 2026-12-06 00:20:14 pc_a40 step 23000: loss 0.0143 (mean of the window 0.0144), grad_norm 0.175, 2.57 s/step, ETA 5.0 h
- 2026-12-06 00:53:11 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 386 GB
- 2026-12-06 01:03:04 pc_a40 step 24000: loss 0.0132 (mean of the window 0.0137), grad_norm 0.161, 2.57 s/step, ETA 4.3 h
- 2026-12-06 01:03:18 pc_a32 step 24000: loss 0.0111 (mean of the window 0.0117), grad_norm 0.148, 2.57 s/step, ETA 4.3 h
- 2026-12-06 01:46:09 pc_a32 step 25000: loss 0.0107 (mean of the window 0.0109), grad_norm 0.153, 2.57 s/step, ETA 3.6 h
- 2026-12-06 01:45:55 pc_a40 step 25000: loss 0.0123 (mean of the window 0.0130), grad_norm 0.164, 2.57 s/step, ETA 3.6 h
- 2026-12-06 01:53:12 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 448 GB
- 2026-12-06 02:29:04 pc_a32 step 26000: loss 0.0102 (mean of the window 0.0104), grad_norm 0.152, 2.58 s/step, ETA 2.9 h
- 2026-12-06 02:28:50 pc_a40 step 26000: loss 0.0119 (mean of the window 0.0122), grad_norm 0.163, 2.58 s/step, ETA 2.9 h
- 2026-12-06 02:53:13 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 448 GB
- 2026-12-06 03:11:55 pc_a32 step 27000: loss 0.0098 (mean of the window 0.0100), grad_norm 0.154, 2.57 s/step, ETA 2.1 h
- 2026-12-06 03:11:40 pc_a40 step 27000: loss 0.0113 (mean of the window 0.0115), grad_norm 0.167, 2.57 s/step, ETA 2.1 h
- 2026-12-06 03:53:15 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 448 GB
- 2026-12-06 03:54:46 pc_a32 step 28000: loss 0.0091 (mean of the window 0.0093), grad_norm 0.145, 2.57 s/step, ETA 1.4 h
- 2026-12-06 03:54:31 pc_a40 step 28000: loss 0.0111 (mean of the window 0.0109), grad_norm 0.158, 2.57 s/step, ETA 1.4 h
- 2026-12-06 04:37:37 pc_a32 step 29000: loss 0.0085 (mean of the window 0.0087), grad_norm 0.148, 2.57 s/step, ETA 0.7 h
- 2026-12-06 04:37:21 pc_a40 step 29000: loss 0.0105 (mean of the window 0.0107), grad_norm 0.160, 2.57 s/step, ETA 0.7 h
- 2026-12-06 04:53:16 hourly check: LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0; size of $PC 448 GB

## 2026-12-06 05:22:34 M2 over, M3 started (auto: scripts/m3_after_m2.sh, t-20261202200040-r5hcz-worker-0)
- pc_a32 checkpoints: 10000 20000 29999 
- pc_a40 checkpoints: 10000 20000 29999 
- LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: 0

## 2026-12-06 05:23:04 M3 started (auto: scripts/run_cells.sh, t-20261202200040-r5hcz-worker-0)
- 42 cells (m3), 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 cells per GPU; PA pc_a_m1-3-g12614b0
- 2026-12-06 05:23:17 pc_a32 finished; checkpoint directory: ['10000', '20000', '29999']
- 2026-12-06 05:23:17 pc_a40 finished; checkpoint directory: ['10000', '20000', '29999']
- 2026-12-06 05:23:17 both trainings finished; watch ends

## 2026-12-06 05:30 M2 done (t-20261202200040-r5hcz-worker-0)

- Both trainings ran 07:51 (2026-12-05) - 05:20 (2026-12-06) at once, without interruption or alert: 30,000 steps,
  2.573 / 2.572 s/step (steps 1000-29900), 21.4 h each from step 0 to the last log; peak 51.6 GiB per GPU; no NaN
  (`outputs/train/pc_a*/run/metrics.jsonl`, every 100 steps; per 1000 steps in `loss_1000.json` and the watch lines
  above). Loss (official log = mean of the last 100 steps): step 0 1.966 / 2.566, step 10000 0.0248 / 0.0251,
  step 20000 0.0149 / 0.0163, step 29900 0.0083 / 0.0102 (A32 / A40); decreasing throughout, A40 slightly above A32
  (it also has to fit the 8 tasks A32 never sees).
- Checkpoints (`checkpoints/pc_a32/run/`, `checkpoints/pc_a40/run/`): exactly 10000, 20000, 29999 (5000, 15000,
  25000 removed by the official keep_period logic), 29 GB each; each has
  `assets/physical-intelligence/libero/norm_stats.json` byte-identical to the statistics in `assets/<config>/`; no
  orbax warning or error in the logs.
- LeRobot dataset (`python -m pc_monitor lerobot --tag m2_end`, `outputs/report/lerobot_check_m2_end.json`): nothing
  under meta/ or data/ newer than 2026-12-04 16:00 UTC, listing of the 1703 entries identical to the one before the
  first data access (also every hourly check of the watch: 0 newer files). $PC at the last hourly check: 448 GB.
- M3 started automatically 05:23 (`scripts/m3_after_m2.sh` -> `run_cells.sh SET=m3 TAG=M3`, `logs/m3/`).

## 2026-12-06 06:31:58 M3 finished (auto: scripts/run_cells.sh, t-20261202200040-r5hcz-worker-0)
- all 42 cells have their result files

## 2026-12-06 06:40 M3 done (t-20261202200040-r5hcz-worker-0)

- Queue `scripts/run_cells.sh SET=m3 TAG=M3` (05:23:04-06:31:58, 24 slots = 3 server / client pairs per GPU, PA
  `pc_a_m1-3-g12614b0`; `logs/m3/run_cells.log`, per-cell logs `logs/m3/cells/`): the 2 official-client jobs and the
  40 cells of GOAL.md 5 part A, every one on the first attempt (no rerun), every client exit 0.
  - 40 cells x 50 trials = 2000 trials (`outputs/eval/<model>/<step>/<instruction>/<suite>/task_XX.json` +
    `.layout.json` + `videos/`), 10.5 s per trial on average (max 19.9 s).
  - official client (`outputs/eval/official_client/a32/<suite>.json`, `.episodes.json`, `server_<suite>.log`,
    `videos/<suite>/`): libero_spatial and libero_object, 10 tasks x 50 each = 1000 episodes, 1.1 h per suite.
  - In all 3000 trials.
- Check (`python -m pc_numbers check`, `outputs/report/checks.json`): **40/40 cells and both official-client jobs pass,
  all_ok true** (50 trials, init states 0-49, seed 7, replan 5, perturb none, layout_m1, colour fix = render
  colorspace_linear and the scene's texture colourspaces equal b0h's, model / config / step / checkpoint path, official
  commit, PA / layout_lib / code_cf versions, instruction and the prompt actually sent = the server's received prompt
  for every inference, the server's step, layout.json vs task json trial by trial; official client: 50 episodes per
  task, recorded successes = official results file, server A32 step 29999, 4 request fields, prompts = task language).
  The evaluation code at `pc_a_m1-3-g12614b0` is identical to tag `pc_a_m1` (`git diff` of the evaluation files empty).
  - One fix of the check itself (24e9fb8): it first expected the texture colourspaces of the Object scenes
    ({'auto': 2, 'linear': 12}) for every cell; the Spatial scenes have {'auto': 2, 'linear': 14}, as in b0h's
    layout files. The check now compares per suite with b0h's values. No result was changed.
- Results at step 29999 (from `outputs/report/numbers.json`):
  - A32: S1 31, S2 6, O1 7, O2 31 (/50); Object 38/100, Spatial 37/100; training tasks TS1 50, TS2 42, TO1 50,
    TO2 50 = 192/200 (gate passed).
  - A40: S1 47, S2 47, O1 50, O2 49; Object 99/100, Spatial 94/100; training tasks 50, 48, 46, 48 = 192/200 (passed).
  - Both gates >= 140/200, so no stop.
- LeRobot dataset after M3 (`outputs/report/lerobot_check_m3_end.json`): 0 newer files, listing identical.
- Read-only directories (find -newermt "2026-12-04 16:00 UTC"): nothing new in `$CO` (incl. code_official, tools,
  fallback_env, checkpoints, .cache), in pi0_base, in `icl/.cache/openpi`. `~/.cache/jax` has 21 files from
  2026-12-05 02:46-02:48, before this task's first process (2026-12-05 05:53) and while the session was paused: not
  this task. `conda_envs/openpi/.../numpydantic/ndarray.pyi` was rewritten at 2026-12-06 01:09:44 by another process:
  a test run under env_train.sh (parent and a spawned child) has the stand-in of `lib/sitecustomize.py` and leaves the
  file's mtime unchanged.
- Cleanup: 16 data-loader workers and the resource tracker of the first pc_a32 dry run (killed with SIGKILL on
  2026-12-05 06:33 because it hung) had stayed alive, idle, without GPU memory; found and stopped now. No process of
  this task is left; GPUs idle.

## 2026-12-06 06:42 M4 done (t-20261202200040-r5hcz-worker-0)

- `python -m pc_numbers numbers` -> `outputs/report/numbers.json`; `python -m pc_report report` ->
  `outputs/report/REPORT_A.md`; `python -m pc_report done` -> `outputs/DONE_A.json` (PA `pc_a_m1-5-g149cd9c`,
  conda_envs/openpi python; plain json / math, no GPU).
- REPORT_A.md: summary; 0 setup (versions, field diffs of the derived configs against pi0_libero_without_delta and
  pi0_libero_heldout, norm stats paths and their comparison with ContextFlow_run1, training curves and speed,
  environment checks); 1 success rates of both models at 10000 / 20000 / 29999 with Wilson 95 % intervals and the
  training gate; 2 comparison with the paper (interval rule of GOAL.md 6); 3 A40 vs A32 (paired exact McNemar, the
  decision rule of GOAL.md 6); 4 official client vs our client (A32, S1 S2 O1 O2, TS1 TS2 TO1 TO2, both suites'
  training tasks); 5 destinations (first close, lifted, in basket for O1 / O2 x true / butter / empty); 6 checks;
  7 decisions, fixes and limits. Every number comes from `outputs/` (paper row copied to
  `outputs/report/paper_values.json` from `contextflow_pi05/GOAL.md` line 49).
- DONE_A.json: root, versions, both models' checkpoint paths (10000 / 20000 / 29999), every cell (path, layout path,
  model, step, instruction, task, checkpoint, config, successes, code versions, finish time, check result) and both
  official-client jobs; checks_all_ok true.
- Key numbers: A32 Object 38/100 at step 29999 (paper 63/100: lower than the paper; per task O1 7 vs 23 lower, O2 31
  vs 40 lower, S1 31 vs 26 consistent, S2 6 vs 0 higher); A40 Object 99/100 (higher than the paper; vs A32 +61,
  discordant 61 / 0, p = 8.7e-19: higher). Official client vs ours for A32: Object 34 vs 38, held-out 69 vs 75, training
  192 vs 192 (no clear difference).
- Disk: `$PA` 232 GB (6 checkpoints x 29 GB, HF arrow caches 60 GB), `$PC` 418 GB in total (< 900 GB).
