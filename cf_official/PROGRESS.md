# cf_official PROGRESS (main task, GOAL.md)

Host for everything below: t-20261126001512-qkjhj-worker-0 (8x H20). Times are UTC.

## 2026-12-02 17:08 M0 start (t-20261126001512-qkjhj-worker-0)

- `hostname` = t-20261126001512-qkjhj-worker-0.
- GPUs at 17:08: 8x H20, 3-4 MiB used each, no compute processes (`nvidia-smi`).
- `$CO` initialised as a git repository (`.gitignore` per GOAL.md 3.5), local git identity root@<hostname> (same as the
  other repositories' commits).

## 2026-12-02 17:25 M0 done (t-20261126001512-qkjhj-worker-0)

All M0 items pass.

- **GPUs idle**: 3-4 MiB per card, no processes (17:08 and again 17:24 after the checks).
- **Render check** (`scripts/m0_egl.sh`, method of demo_swap/scripts/m0_egl.sh): 4 processes of
  `contextflow.render_check --child` at once on every GPU; all 32 frames are top std 50.26, wrist 63.29, pixel sums
  17989059 / 18617173 = the earlier self-check. Good GPUs: 0-7 (`logs/m0/egl_good_gpus.txt`,
  `outputs/report/render_check_m0.json`).
- **Official code**: `code_official` HEAD c6dee891f0afd520aec5a8869891e9b06b99f856; submodule `third_party/libero`
  f78abd68ee283de9f9be3c8f7e2a9ad60246e95c.
- **Checkpoints** (`scripts/m0_manifest_check.sh`): every file of run1 (20 files), run2 (22), run3 (14) has the size
  and sha256 of its MANIFEST line, no unlisted files (`logs/m0/manifest_check.json`). MANIFEST sha256:
  run1 15a3f781802880a6463ad65ab802637ee4329a9c4c6bdb71a10960cd1a3c206a,
  run2 d37baa15e0195b55fc7b61e30fae5a3bde11c666cedc1f816c218d5cf94d1e1b,
  run3 9cc7419d8c5cce2af00d07ef6ffd7a9ff67ff9ac247b5c79d169136a15d4d433.
- **Server env** (`tools/fallback_env/bin/python`, `env_server.sh`): imports the official `openpi` from
  `code_official/src`; `lerobot` from `tools/fallback_env/.../site-packages/lerobot` (installed from
  `.cache/lerobot_6674e368249472c91382eb54bb8501c94c7f0c56.tar.gz`, i.e. @6674e368). Versions: Python 3.11.16, jax /
  jaxlib 0.5.3, flax 0.10.2, orbax-checkpoint 0.11.13, transformers 4.53.2, torch 2.7.1+cu126, datasets 2.21.0,
  huggingface-hub 0.36.2, numpy 1.26.4, s3fs 2024.9.0, websockets 14.2.
- **GPU load** (`scripts/m0_gpu.sh` + `scripts/m0_gpu_load.py`, construction of scripts/prep/cpu_load_test.py on the
  GPU, offline override `policy_local_files_only=True`, float32): a real S1 request (S1 init state 0 after the 10
  settle steps, colour fix, request fields of main_incontext.py) on GPU 1/2/3 for run1/2/3. All three load in 27.7 s,
  infer 50x7 finite actions (first call 9.1 s with compilation, second 0.15 s), peak GPU memory 8.4 / 8.6 / 8.4 GiB,
  and the server log line is `[InjectDemoFromCustomDataset] Test task: 'pick up the black bowl on the cookie box and
  place it on the plate' (index=35), demo episode(s): [1278]` for each run (`outputs/report/gpu_load_m0.json`,
  `logs/m0/gpu_load_run*.log`).
- **Clones**: `code_cf` = clone of contextflow_pi05/code, detached at demo_swap_m1
  (808064fe71a21cb921ab0f3dcf39995e52386c11); `layout_lib` = clone of layout_test, detached at layout_m1
  (5d22a59d36930b696377c75496705edb6e49cf4c).
- **Rendering consistency** (`scripts/m0_render.py`, `outputs/report/render_consistency_m0.json`): O2 init state 0,
  env.seed(7), top view (agentview rotated 180 degrees, 256x256), against LeRobot episode 821 frame 0
  (mean RGB 143.9 / 138.1 / 130.1). Mean |difference| / 255, right after set_init_state (t0) and after the 10 settle
  steps (t10):

  | rendering | t0 | t10 | mean RGB t0 |
  | --- | --- | --- | --- |
  | official LIBERO submodule, no fix | 0.1577 | 0.1535 | 112.0 / 102.0 / 92.9 |
  | our env (shared LIBERO), no fix | 0.1577 | 0.1535 | 112.0 / 102.0 / 92.9 |
  | our env, colour fix | 0.0270 | 0.0199 | 145.6 / 138.8 / 132.2 |

  The two unfixed renderings are the same image bit for bit (the official submodule and the shared LIBERO differ only
  in `torch.load(..., weights_only=False)` of the init states and a download helper). With mujoco 3.8.1 one texture is
  rendered as sRGB (texture colourspaces auto 2 / linear 11 / sRGB 1); the fix sets all 12 file textures to linear and
  brings the frame within 0.02-0.03 of the dataset frame (the rest is the different object layout of init state 0 and
  the demo's scene).

Decisions and findings recorded at M0:
- **LeRobot root of the server.** lerobot @6674e368 (the one that `tools/fallback_env` provides) takes the dataset root
  from `LEROBOT_HOME` (default `~/.cache/huggingface/lerobot`), not from `HF_LEROBOT_HOME`
  (`lerobot/common/datasets/lerobot_dataset.py` line 71; the base env's newer lerobot is the one that reads
  `HF_LEROBOT_HOME` and refuses `LEROBOT_HOME`). The official config also reads `LEROBOT_HOME`
  (`DEFAULT_LIBERO_EPISODE_JSON`). So with `LEROBOT_HOME` unset, as GOAL.md 3.2 requires and as the prepared CPU check
  ran, the server reads `/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero`
  (symlink to shared/datasets/libero_lerobot) instead of the private root `$CO/.cache/lerobot`. The CPU check log shows
  the same path (`Returning existing local_dir ...`). The data are the same files: the private root's `meta/` is
  byte-identical to the shared `meta/` (cmp of all 4 files) and its `data/` is a symlink to the shared `data/`. With
  `local_files_only=True` lerobot only reads there (snapshot_download returns the existing directory; the arrow cache
  goes to `HF_DATASETS_CACHE=$CO/.cache/hf_datasets`, whose existing 33 GB cache was built from this path and is
  reused). I keep the prepared setting (no `LEROBOT_HOME` in the server) and check that nothing is written there: a
  listing of the shared dataset (1703 entries with size and mtime, `logs/m0/lerobot_shared_snapshot_before.txt`) and
  a marker file `.cache/m0_marker` (17:20); after the M0 GPU checks `find ... -newer .cache/m0_marker` lists nothing in
  the shared dataset or in `~/.cache/huggingface/lerobot`. The same check is repeated after M2.
- **Official client in our env**: the official LIBERO submodule loads the init states with `torch.load(path)`; torch
  2.7.1 defaults to `weights_only=True` and refuses them (UnpicklingError, checked). `env_official_client.sh` sets
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, which restores the old default without touching the official files (checked:
  libero_object task 5 init states load, shape 50x110). `LIBERO_CONFIG_PATH=$CO/.cache/libero_config_official`
  (config.yaml with every path inside the submodule).
- `openpi_client`: our `icl/openpi/packages/openpi-client` and the official one have identical `image_tools.py`,
  `msgpack_numpy.py` and `base_policy.py`; `websocket_client_policy.py` differs only in the constructor (api_key, URI
  parsing). Our client imports the official `websocket_client_policy.py` by file path.
- The prepared server needs ~8.5 GiB of GPU memory and 0.15 s per inference (float32) at M0; M1 measures it under load.

## 2026-12-02 17:50 M1 done (t-20261126001512-qkjhj-worker-0)

Modules (`$CO/lib`, nothing in code_official changed):
- `serve_official.py` (server env): builds the policy as `scripts/serve_policy.py policy:checkpoint
  --policy.config=ContextFlow --policy.dir=<ckpt> --policy.inference_dtype=float32` does
  (`create_trained_policy_incontext`, float32, `JAX_DEFAULT_MATMUL_PRECISION=float32`), with the in-process config
  change `policy_local_files_only=True`. `--official` runs `code_official/scripts/serve_policy.py` itself through
  runpy (only `get_config` is wrapped to return the offline config): this is the M2a server. Without `--official`,
  `DemoServer` serves the same policy with the request field `demo_parts`; the official `InjectDemoFromCustomDataset`
  in the transform chain is replaced by a hook that calls the replaceable `build_demo(task_index, request)` (cache key
  (task_index, extension fields)), and a second hook after `CustomLeRobotLiberoIncontextInputs` applies an optional
  `post_inputs` function (for the extension's mask changes). Each part named in `demo_parts` is cut by the official
  `load_incontext_demonstration` with `select_incontext_episode` replaced for the call. The response carries
  `demo_source`. Startup log and server metadata: official commit, checkpoint, MANIFEST sha256, `$CO` version,
  environment variables. Our server binds 127.0.0.1 (the official one keeps 0.0.0.0).
- `official_client.py` (our client env): `OfficialPolicy` (set_task / infer / demo_info) over the official
  `websocket_client_policy.py` (loaded by file path); replaceable `request_fn` (default `default_request` = the
  fields of main_incontext.py, plus `demo_parts`); checks on every inference that the server's `demo_source` is the
  expected episode for every part.
- `official_eval.py`: `--perturb/--demo_parts/--render/--port/--run` + the eval_libero options; colour patch if
  `--render colorspace_linear`, then `layout_eval.install`, then `libero_icl.eval_libero.run_task` with
  `OfficialPolicy`. Decision: `libero_icl.common.obs_to_state` is replaced in-process by the float64 state of
  main_incontext.py (eval_libero casts it to float32), so the request equals the official client's bit for bit
  (tested). Results name perturb, layout_eval, demo_parts, render, port, run, official commit, checkpoint + MANIFEST
  sha256, the `$CO` versions of server and client, layout_lib version.
- `m2a_client.py`: runs `examples/libero/main_incontext.py` unchanged via runpy (our conda env), colour patch
  optional; wraps `imageio.mimwrite` to record every episode (success = the file-name suffix, i.e. main_incontext's
  `done`; replay frames) into `<results>.episodes.json` and to keep only the first 5 videos per task.
- Drivers: `scripts/eval_cell.sh` (fresh server + client per cell, port 8100 + 10 GPU + slot),
  `scripts/m2a_job.sh` (official server + official client), `scripts/run_cells.sh` (one queue, at most 3 pairs per
  GPU, done cells skipped, up to 2 reruns).

Unit tests (`scripts/unit_tests.sh`, 17:42-17:43, `logs/m1/unit_tests.log`): all pass.
- `tests/test_server_demo.py` (CPU, no model), 34 passed: without `demo_parts` `build_demo` equals the official
  `InjectDemoFromCustomDataset` bit for bit (images, states, actions, selected_episode) for S1 S2 O1 O2 TO1 TO2; the
  model inputs up to Normalize are bit-identical to the official chain, also with `demo_parts` = own episode for every
  part; for S1 S2 O1 O2 x 5 replacement conditions every replaced part equals the paired episode's official part and
  the rest is unchanged; images are the dataset frames at `np.linspace(0, n-1, 8, dtype=int)`, states / actions the
  rows at `np.linspace(0, n-1, min(128, n), dtype=int)` padded with the last row. Floor vs rounding (CF*): 3 of 8 demo
  frames differ for S1 S2 O1 O2 TO1 (0 for TO2), and 63 of 128 state/action steps for O1 O2 TO1 TO2 (S1 and S2 are
  shorter than 128 steps, so every step is used; `logs/m1/demo_positions.json`).
- `tests/test_perturb_none.py` (CPU), 6 passed: layout_lib's `sim_cases.case_bitwise` for the 6 tasks, wrapped vs
  unwrapped with `--perturb none`: simulation state, numpy global random state and observations bit-identical.
- `tests/test_client.py` (EGL), 3 passed: the request OfficialPolicy sends through `eval_libero.run_task` equals the
  request the real `main_incontext.py` sends for the same trial (S1 original rendering, O2 colour fix): same fields,
  images and float64 state bit for bit, same task_index / prompt / split; demo_parts requests of all conditions name
  1278/1280/814/821 as expected.
- `tests/test_server_gpu.py` (GPU 0), 1 passed: four fresh run1 servers on one GPU, A = official serve_policy.py,
  B = DemoServer, C = DemoServer with demo_parts = own, D = DemoServer with states+actions of the pair. For 4 real
  requests (S1, S1 with changed state, O2, S1 again) B == A and C == A bit for bit; D differs (mean |D - A| 0.07-0.09).
- First attempt failed: the official server got `--port` after the tyro subcommand, and the demo test applied the
  data config's repack transform, which `create_trained_policy_incontext` does not apply (its repack argument is
  empty). Fixed; the first fixture also leaked three servers (killed; the fixture now stops them in `finally`).

GPU smoke test (`scripts/m1_smoke.sh`, 17:44-17:46, outputs/smoke/, logs/m1/smoke/), all jobs at once, 3 pairs on
GPU 0 and 3 on GPU 1:
- official server + official client, O2, 2 trials, colour fix: 2/2, `libero_object_unseen0.json` and
  `.episodes.json` written, 2 videos; server log `demo episode(s): [821]`. (An EGL error is printed at interpreter
  exit by robosuite's renderer destructor; exit code 0, results complete.)
- our client: O2 none 2/2, S1 none 2/2, O2 shift10 0/1, O2 swap 0/1 (other_success = True: the milk, now at the
  sauce's place, went into the basket), O2 parts_actions 1/1. Result files have all fields (run1, official commit,
  MANIFEST sha256, layout_m1, render colorspace_linear, seed 7, replan 5, float64 state); demo part episodes as
  expected (821 / 1278; parts_actions images 821, states 821, actions 814). The first frames of the trial-0 videos
  show the sauce moved 10 cm (shift10) and exchanged with the milk (swap) (`logs/m1/smoke/first_frames_none_shift10_swap.png`).
- Measured: every server process 16796 MiB (nvidia-smi, 3 per GPU, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25`,
  preallocation off as serve_policy.py); the clients run JAX on the CPU and use no CUDA memory. Server start 20 s,
  first inference ~9 s (compilation), then ~0.15 s per inference. Trial times with 3 pairs per GPU: 8-16 s for a
  success, 23 s for a 280-step timeout. Decision: 3 pairs per GPU (24 slots), MEMFRAC 0.25.

## 2026-12-02 17:50:10 M2 started (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- 56 cells (m2), 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 cells per GPU; CO official_m1

## 2026-12-02 18:20 M2a done (t-20261126001512-qkjhj-worker-0)

All 9 M2a jobs finished (`scripts/run_cells.sh SET=m2`, queue started 17:50; `outputs/eval/m2a/`). Successes /50
(paper S1 43, S2 21, O1 38, O2 45 = 147/200):

| | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| run1, colour fix | 46 | 17 | 39 | 47 | 149 |
| run2, colour fix | 48 | 22 | 42 | 47 | 159 |
| run3, colour fix | 49 | 10 | 46 | 45 | 150 |
| run1, no fix | 47 | 15 | 38 | 50 | 150 |

- Paper value outside our Wilson 95% interval: run1 none, run2 S1, run3 S1 S2 O1 (run1 without fix: O2). The stop
  condition of GOAL.md 9 (in each of the three runs 2 or more tasks outside) does not hold (0 / 1 / 3 tasks).
- Server logs: demo episodes S1 1278, S2 1280, O1 814, O2 821 in every job (`[InjectDemoFromCustomDataset]` lines).
- Determinism: run1 O2 with the fix run again with a fresh server (`run1_colorspace_linear_repeat`): 47/50 and 47/50,
  success and steps identical for all 50 init states.

## 2026-12-02 18:27 read-only directories check during M2 (t-20261126001512-qkjhj-worker-0)

- Shared LeRobot dataset: listing with sizes and mtimes (`logs/m0/lerobot_shared_snapshot_m2.txt`) identical to the
  one before the first server start; `find -newer .cache/m0_marker` lists nothing in the shared dataset or in
  `~/.cache/huggingface/lerobot`.
- `find -newer .cache/m0_marker` over contextflow_pi05, layout_test, demo_swap, relayout, video_icl, icl,
  embodied_icl, paper_icml2027 (outside `.git` contents) shows two changes that are not mine:
  `relayout/outputs/eval/rl_app/` (new directory, 17:38; its claim files name host t-20261129224425-xl5lq-worker-0,
  i.e. the relayout session on another machine sharing this storage) and the directory entry of `icl/openpi/.git`
  (mtime 17:22:35, no file inside changed, the pattern of another session's `git status`). None of my processes runs
  git in those repositories (all git calls here target `$CO`, its clones and `$EXT`).

## 2026-12-02 18:34:58 M2 finished (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- all 56 cells have task_XX.json and task_XX.layout.json

## 2026-12-02 18:45 M2 done (t-20261126001512-qkjhj-worker-0)

- Queue (`scripts/run_cells.sh SET=m2`, 17:50:10-18:34:58, 24 slots = 3 server/client pairs on each of GPUs 0-7):
  the 9 M2a jobs and the 47 M2b cells (22 perturbation, 4 render control, 20 demo-part, 1 repeat), every one on the
  first attempt.
- Check (`python -m official_report check`, `outputs/report/checks.json`): 47/47 M2b cells and 9/9 M2a jobs pass
  (50 trials, init states 0-49, seed 7, replan 5; perturbation, demo parts, render (args and texture colourspaces of
  layout.json), run, checkpoint path and MANIFEST sha256, official commit, `$CO` version official_m1 in client and
  server, layout_lib layout_m1, code_cf demo_swap_m1; server-reported demo episodes per part as expected, one source per
  cell; layout.json and task_XX.json trial by trial; every perturbed trial's displacement equal to layout_test's cf_a2
  cell and its conditions met; M2a: 50 recorded episodes per task with the same success count as the official JSON,
  first 5 videos per task, `[InjectDemoFromCustomDataset]` lines 1278 / 1280 / 814 / 821, MANIFEST sha and commit in
  the server log).
- Determinism (M2b): O2 `none` run again (`none_repeat`, fresh server): 47/50 and 47/50, success and steps identical
  for all 50 init states. Together with the M2a repeat: closed-loop results are reproducible bit for bit.
- run1, our protocol, `none`: S1 46, S2 22, O1 38, O2 47 = 153/200. Render control (no fix): 47 / 18 / 44 / 50 = 159.
  M2a vs M2b: S1 and O2 identical trial by trial (success and steps, with and without the fix); S2 and O1 differ
  because M2a tests them second in one server process (the random key sequence continues).
- Read-only directories: shared LeRobot dataset unchanged (snapshot identical, nothing newer than the M0 marker).
- `lib/official_report.py` (check / numbers / report), `lib/official_report_md.py`, `lib/official_conclusions.py`
  written for M3; statistics copied from layout_test `lib/layout_report.py` at e60d758 (wilson, mcnemar_exact, fmt_p,
  where, cell_numbers, aggregate), adapted to several sources.

## 2026-12-02 19:02:32 T2 started (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- 44 cells (t2), 50 trials each; GPUs 0 1 2 3 4 5 6 7, at most 3 cells per GPU; CO official_m1-2-g3b6ae13-dirty

## 2026-12-02 19:05 M3 report written; T2 started (t-20261126001512-qkjhj-worker-0)

- `outputs/report/REPORT.md` (`python -m official_report report`, numbers in `outputs/report/numbers.json`, checks in
  `outputs/report/checks.json`): sections 0 setup (versions, checkpoints and MANIFEST hashes, envs and their
  differences from uv.lock, offline setting, demo episodes, known differences to CF*), 1 M2a vs the paper (Wilson
  intervals, mean / range of the runs, run1 with and without the fix), 2 protocol comparison (M2a / M2b, fix / no
  fix, trial-level identity), 3 perturbations (layout_test sections 1-5 format: success, McNemar vs none, where it
  went, fate of the unperturbed successes, displacement statistics), 4 comparison with CF*, CF*+DS, B1, V-R, B0,
  replay_open, replay_state (paired McNemar per cell and group, fate at shift10), 5 demo-part replacement next to
  demo_swap's CF* (O1/O2 paired), 6 answers to the six questions. The T2 section is added when T2 is done.
- Main findings (all from numbers.json): M2a 149 / 159 / 150 of 200 for run1 / 2 / 3 (paper 147); our protocol run1
  153/200 (CF* 138, p = 0.09); swap O1+O2 0/100 with the first close nearer the old place 100/100; shift10: 59/153
  unperturbed successes lost to the old place (CF* 59/138, B1 6/161); demo states of the paired task: 4/200 (CF* 97),
  demo actions of the paired task: 154/200 (CF* 4); unperturbed vs open-loop replay 153 vs 142, p = 0.23.
- T2: `scripts/t2_after_ext.sh` waited until the extension's X2 queue had placed all 30 of its cells (19:02:32), then
  started `scripts/run_cells.sh SET=t2` (44 cells). `run_cells.sh` now counts the policy servers of both drivers per
  GPU (`busy_on`), so no GPU carries more than 3 server / client pairs while the two queues overlap. The evaluation
  code is unchanged since official_m1 (`git diff official_m1 HEAD -- lib/serve_official.py lib/official_client.py
  lib/official_eval.py lib/m2a_client.py scripts/eval_cell.sh env_*.sh` is empty); later commits touch only the
  report modules and the drivers, so the T2 cells record `$CO` versions official_m1-N-g...

## 2026-12-02 19:44:53 T2 finished (auto: scripts/run_cells.sh, t-20261126001512-qkjhj-worker-0)
- all 44 cells have task_XX.json and task_XX.layout.json

## 2026-12-02 19:50 T2 done, REPORT.md complete (t-20261126001512-qkjhj-worker-0)

- T2 (`scripts/run_cells.sh SET=t2`, 19:02:32-19:44:53): the 22 perturbation cells for run2 and run3, all 44 on the
  first attempt (`outputs/eval/official_run2/`, `official_run3/`). Check (`python -m official_report check --runs
  run2,run3`, `outputs/report/checks_run2_run3.json`): 44/44 pass (same items as M2b; displacements equal to
  layout_test's cells trial by trial).
- Results (held-out /200, swap O1+O2 /100): run2 none 159, shift5 118, shift10 83, swap 0; run3 146, 121, 73, 0
  (run1 153, 137, 86, 0). Swap: first close nearer the old place 100/100 in all three runs; shift10: unperturbed
  Object successes lost to the old place 58% / 56% / 60%.
- REPORT.md regenerated with section 7 (T2) and the T2 sentence in question 6 (`python -m official_report report`).
  The M0 / M1 check files the report cites are copied to `outputs/report/manifest_check_m0.json` and
  `outputs/report/demo_positions_m1.json`, so every number of REPORT.md comes from a file under `outputs/`
  (`numbers.json` lists the result file of every cell, including the other projects' files it reads).
- Final read-only check: the shared LeRobot dataset listing (`logs/m0/lerobot_shared_snapshot_final.txt`) is identical
  to the one before the first server start, nothing under `shared` or `~/.cache/huggingface/lerobot` is newer than the
  M0 marker; contextflow_pi05, layout_test, demo_swap, video_icl, embodied_icl, paper_icml2027 have no newer files.
  relayout's newer files (training checkpoints rl_app / rl_shape / rl_app8, eval logs, rl_app results) all come from
  host t-20261129224425-xl5lq-worker-0 (claim files), and icl only shows the `.git` directory entry (17:22, see the
  18:27 entry). GPUs idle (3-4 MiB), no evaluation processes left.
