# CapPro offload, role A on d9r42: pi05lora_l36 (train_lora, eval_lora_t1)

Task book: `cappro/GOAL_offload.md` (role A). All times are UTC. `$CP=/high_perf_store3/users/fuhu/zero-wam/cappro`,
`$OF=$CP/offload/d9r42`. Write locations follow GOAL_offload.md section 2.

## 1. Environment (2026-12-03 02:16–02:26)

**Machine**
- `hostname` = `t-20261129233922-d9r42-worker-0`, 8×H20 (97,871 MiB each).
- 02:20:00 `nvidia-smi` (`$OF/logs/gpus_at_start.txt`): every GPU 3 MiB used, 0% util, `--query-compute-apps` empty.
  02:28:28, just before training (`$OF/logs/gpus_before_train.txt`): the same.
- The only other GPU user on this machine is the platform's `keep_gpu_alive_8gpu.py --auto-pause --memory-gb 2.0`
  (pid 743, started by the container entrypoint). It takes up to 2 GB per GPU while the GPUs are idle and releases them
  as soon as it sees another GPU process (its log:
  `/high_perf_store3/evad-autolabeling/fuhu/spatialforcing_openpi_sf_offline/logs/keep_gpu_alive_8gpu.log`).
  My first `nvidia-smi` at 02:16 caught its workers (≈2.5 GB per GPU); 5 s later they were gone. It is not an
  experiment, stays under the 4 GB limit, and yields to our processes, so I left it alone (layout_test and demo_swap
  recorded the same daemon). `ps` on this machine prints `Signal 17 (CHLD) caught by ps`; process lists come from
  `ps -eo` / `/proc`.

**Code**
- `git clone $CP/code $OF/code`; `git -C $OF/code checkout --detach cappro_m3` → HEAD 2b301a5
  (`git describe --tags` = `cappro_m3`), clean working tree. `third_party/openpi` (merged tree, including
  `assets/paligemma_tokenizer.model`) and `cappro_site/sitecustomize.py` came with the clone; the r5hcz repo has no
  ignored or untracked files that the clone could miss (`git status --ignored` empty).
- r5hcz's repo has moved on since GOAL_offload.md was written: HEAD is now 9fba4fa. `git diff --stat cappro_m3 HEAD`
  touches only `cappro_captions.py`, `cappro_nhat.py`, `cappro_phases.py`, `cappro_pipeline.py`, `cappro_report.py` and
  `tests/test_cappro.py`. The new `cappro_pipeline.py` (cef6d95) marks train_lora / eval_lora_t1 / train_nocap /
  eval_nocap_t2 as offloaded and never runs them. Training, data, config, model, policy and eval files are the same
  as in cappro_m3; the r5hcz trainer running now is the cappro_m3 version.

**`$OF/env.sh`**: copied from `$CP/env.sh` with the two changes of GOAL_offload.md 3:
1. `ICL_CODE=$OF/code/third_party/openpi`; PYTHONPATH =
   `$OF/code:$OF/code/cappro_site:$ICL_CODE/src:$ZW/icl/openpi/packages/openpi-client/src:$SH/libero/LIBERO:$ZW/embodied_icl`
   (same entries and order as `$CP/env.sh`, with `$CP_ROOT/code` → `$OF/code`).
2. `XDG_CACHE_HOME=$OF/.cache`, `TMPDIR=$OF/.cache/tmp`, `JAX_COMPILATION_CACHE_DIR=$OF/.cache/jax`,
   `CUDA_CACHE_PATH=$OF/.cache/nv`, `MPLCONFIGDIR=$OF/.cache/matplotlib`.

`CP_ROOT=$CP` is unchanged; `OPENPI_DATA_HOME=$CP/.cache/openpi` and `HF_HOME=$CP/.cache/huggingface` as before
(read-only use). One addition: `export OF=$CP_ROOT/offload/d9r42`, used by the two changed lines.

**Checks**
- `JAX_PLATFORMS=cpu python -m contextflow.cappro_envcheck $OF/outputs/envcheck.json` (log `$OF/logs/envcheck.log`):
  30 modules import, 0 failed. Every `contextflow.*` module and every `openpi.*` module comes from `$OF/code`
  (`$OF/code/contextflow/...`, `$OF/code/third_party/openpi/src/openpi/...`); `openpi_client` from
  `$ZW/icl/openpi/packages/openpi-client/src`, `eicl.cf_colorspace_eval` from `$ZW/embodied_icl`, as on r5hcz.
  Same versions as r5hcz M0: jax 0.5.3, flax 0.10.2, orbax 0.11.13, optax 0.2.8, torch 2.7.1+cu126, av 17.0.1,
  h5py 3.16.0, robosuite 1.4.1, mujoco 3.8.1.
  The script exits 1 only because its merged-tree flag compares against the hard-coded `$CP_ROOT/code/third_party/...`
  path (`openpi_is_merged_tree: false`); the merged tree actually used is the clone's copy of the same commit.
- `numpydantic/ndarray.pyi` in the conda env keeps its mtime (2026-12-02 22:53:52) across the import check
  (`$OF/logs/ndarray_pyi_before.txt`): the sitecustomize guard is active, nothing in conda_envs is written.
- `python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $OF/outputs/render_check.json`
  (02:25:29, log `$OF/logs/render_check.log`): all 8 GPUs top_sum 17989059, wrist_sum 18617173, top_std 50.26,
  wrist_std 63.29, `all_identical: true`. Every field of every GPU equals r5hcz's `$CP/outputs/report/render_check.json`.

## 2. Claim (2026-12-03 02:25–02:26)

- 02:25:52 before writing (`$OF/logs/claim_precheck.txt`): `$CP/state` did not exist, so neither marker existed.
  `$CP/logs/pipeline.log` had no `stage train_lora: start` or `stage eval_lora_t1: start`. Its stage lines were
  `stage train_cappro: start` at 19:30:59 (first driver, pid 1008874) and again at 02:23:17: r5hcz restarted its driver
  (pid 1428262, new stage list with nhat_cappro, nhat_nocap), which found the cappro_l36 trainer (pid 1008876) still
  running and waits for it. cappro_l36 was at step 9,050 of 30,000.
- 02:26:29 wrote, with `set -o noclobber` (a write fails if the file exists), one line each:
  `$CP/state/stage_train_lora.done` and `$CP/state/stage_eval_lora_t1.done`, content
  `2026-12-03 02:26:29 claimed by t-20261129233922-d9r42-worker-0 (offload, see PROGRESS_offload_d9r42.md)`.
- 02:26:29 after writing (`$OF/logs/claim_postcheck.txt`): `$CP/state` holds exactly these two files; pipeline.log
  unchanged (last line 02:23:17, waiting for the cappro_l36 trainer). r5hcz has not started either stage.

## 3. Training pi05lora_l36 (started 2026-12-03 02:28:28)

- Before starting: `$CP/checkpoints/pi05lora_l36/run` did not exist; the directory held only `speed_4gpu_fsdp4` and
  `speed_8gpu_dp`, which I did not touch.
- Command (the driver's `train()`, cappro_m3 lines 63–80, run from `$OF/code`):
  ```bash
  source $OF/env.sh; cd $OF/code
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 setsid nohup \
    $ICL_ENV/bin/python -m contextflow.cappro_train --config pi05lora_l36 --exp_name run --fsdp_devices 1 --overwrite \
    >> $OF/logs/train_pi05lora_l36.log 2>&1 < /dev/null &
  ```
  pid 3018671. `/proc/3018671`: cwd `$OF/code`, PYTHONPATH and caches as in `$OF/env.sh`.
- Environment beyond env.sh: the login shell (`/root/.bashrc` on this machine) exports
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_FLAGS=--xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=/root/miniconda3`.
  r5hcz's `train_config.json` of `cappro_l36/run` and of `pi05lora_l36/speed_8gpu_dp` also record
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`; r5hcz does not record XLA_FLAGS. I left both as they are; the bit-exact step-0
  match below shows the numerics are the same.
- `train_config.json`: identical to r5hcz's `speed_8gpu_dp` except exp_name, num_train_steps (30000 vs 41),
  log_interval (50 vs 10), save_interval (2000 vs 0), host and time; apart from the model, identical to r5hcz's
  `cappro_l36/run` except name, host and time. `param_report.json` is byte-identical to `speed_8gpu_dp`'s
  (51 tensors from pi05_base, 20 new LoRA tensors). Dataset line: 1,516 episodes, 251,068 frames, 36 tasks,
  video False, captions False, seed 42.

**Step-0 consistency check: passed** (`$OF/outputs/step0_check.txt`)

| metric at step 0 | r5hcz `speed_8gpu_dp` (2026-12-02 19:26:05) | d9r42 `run` (2026-12-03 02:31:02) | relative difference |
| --- | --- | --- | --- |
| action_loss | 0.08124876022338867 | 0.08124876022338867 | 0 |
| loss | 0.08124876022338867 | 0.08124876022338867 | 0 |
| grad_norm | 0.2639244794845581 | 0.2639244794845581 | 0 |
| param_norm | 1803.863037109375 | 1803.863037109375 | 0 |
| lr | 2.497472451068461e-08 | 2.497472451068461e-08 | 0 |
| peak_mem_gb | 23.382884352 | 23.382884352 | 0 |

The values agree to the last printed digit, well inside the 1e-3 tolerance.

**Speed over the first 200 steps** (`step_time` in `metrics.jsonl`, mean over each 50-step logging window):

| steps | s/step |
| --- | --- |
| 0 (compile) | 41.49 (r5hcz: 41.91) |
| 1–50 | 1.1966 |
| 51–100 | 1.1923 |
| 101–150 | 1.1935 |
| 151–200 | 1.1936 |

About 1.19 s/step against r5hcz's 1.20 s/step, so not slower. 30k steps ≈ 9.9 h, so training should end around 12:30.
Peak memory 23.38 GB per GPU (r5hcz 23.38). `nvidia-smi` at 02:35: one process (pid of the trainer) on all 8 GPUs,
34 GB each, 100% util. The keep-alive daemon has stepped aside.

**Evaluation waiter**: `setsid nohup bash $OF/eval_lora_t1.sh >> $OF/logs/eval_lora_t1.log` (pid 3027088,
02:37:58). It waits until no pi05lora_l36 trainer is running. Then, only if `run/29999` has `_CHECKPOINT_METADATA` and
`params`, it runs the driver's eval_lora_t1 commands (section 4 below) and both checks. It never writes stage markers.
