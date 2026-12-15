# necessity: execution log (E0.1 / E0.2)

Host: t-20261129233922-d9r42-worker-0 (8 x H20). Times are UTC. Task book: `GOAL.md`.

## M0 environment (2026-12-02 08:36 - 09:50 UTC, t-20261129233922-d9r42-worker-0)

- `hostname`: `t-20261129233922-d9r42-worker-0` (`logs/m0/hostname.txt`).
- GPUs at 08:36:57, before any job: 8 x H20, 3 MiB used on each, no compute process (`logs/m0/gpus_at_start.txt`).
- Code: three clones of `contextflow_pi05/code`, detached at the tags, no local changes (`logs/m0/code_clones.txt`):
  - `code_demo_swap_m1` = `demo_swap_m1` 808064f (cf_a, cf_b, cf_a2, cf_a2_demo_siglip, cf_a2_full, b0);
  - `code_video_icl_m2` = `video_icl_m2` 05f398a (vid_a, vid_b, vid_a_robot, vid_b_robot);
  - `code_video_icl_D_m2` = `video_icl_D_m2` 922336b (vid_a_ds, vid_b_ds).
  Every config of the table in GOAL.md section 1 exists in the tag named there (checked by loading, below).
  `compute_loss` is identical in the three tags (diff of the method body).
- Environment scripts `env_demo_swap_m1.sh`, `env_video_icl_m2.sh`, `env_video_icl_D_m2.sh`: copies of
  `contextflow_pi05/env.sh` / `video_icl/env.sh`; PYTHONPATH starts with `$NE/code_<tag>` and ends with `$NE/lib`;
  in addition ICL_ROOT, XDG_CACHE_HOME, TMPDIR, MPLCONFIGDIR and the JAX compilation cache point into `$NE`/`$NE/.cache`,
  PYTHONDONTWRITEBYTECODE=1, XLA_PYTHON_CLIENT_PREALLOCATE=false.
- Checkpoints: all 29 load (13 runs x 10000/19999, B0 x 10000/20000/29999) with `restore_params(dtype=bfloat16)` and
  `config.load` (which checks that every model parameter is in the checkpoint with its shape); the video models have
  16 demo frames in the checkpoint as in their train_config.json. `scripts/m0_load_check.py` ->
  `outputs/report/m0_load_check_*.json` (29/29 ok, logs in `logs/m0/`).
- Model sizes (parameters): cf_a / cf_b 3.52B (Gemma 2B context expert; cf_a random init), cf_a2 2.16B,
  cf_a2_demo_siglip 2.57B, cf_a2_full 2.14B, vid_a* 2.09B (vid_a_ds 2.50B), vid_b* 3.45B (vid_b_ds 3.86B), b0 3.35B.

Decisions:
- The CF models and B0 were trained with TrainConfig's default seed 42 (exp_name `run`); their loss files are named
  `<config>_s42_<step>.npz`.
- LIBERO-Ego frames are read from `video_icl/data/ego_frames` (the 16 frames per video that `contextflow.prep_ego`
  extracted from `embodied_icl/data/LIBERO-Ego` and that training and the closed-loop evaluation read), with the
  code's own `human_demo_arrays`: the frame selection is exactly the training one.

## M1 code (2026-12-02 09:00 - 10:00 UTC, t-20261129233922-d9r42-worker-0)

- `lib/nec/queries.py`, `scripts/build_queries.py` -> `outputs/loss/queries.json` (written 09:28): 2,880 training-
  distribution frames (36 training tasks x 10 converted episodes x 8 frames) and 320 held-out frames (S1, S2, O1, O2 x
  80: the 24 frames of `demo_swap/outputs/probe/cf_a2.json`, i.e. converted episodes 1-3, then converted episodes
  4-10 x 8 frames), 400 groups of 8 frames (one query episode each). 960 training frames have a same-scene swap
  (LIBERO-Goal 10 tasks: 800; LIBERO-10 LIVING_ROOM_SCENE2, task ids 105 and 107: 160); the scene groups are checked
  against the BDDL files.
- Decisions on the query set:
  - frames of an episode: `np.linspace(5, length - 10, 8).astype(int)`, the rule of the demo_swap and video_icl probes
    (it reproduces the 24 probe frames exactly; asserted), also for the training distribution;
  - the training-distribution episodes are drawn with `np.random.default_rng([SEED, task])`; the demos of a group with
    `np.random.default_rng([SEED, task, episode])`, so the 8 frames of an episode share their demo in every condition
    (this lets the demo encoder run once per group);
  - correct demo: another converted episode of the task (CF: 8 frames x 2 cameras + states + actions; robot-video
    models: the top camera of the same episode, 16 frames) and, for the human-video models, a LIBERO-Ego video of the
    task drawn from its 50; random swap: a uniformly drawn other training task of the 35; same-scene swap: a uniformly
    drawn other task of the same scene;
  - held-out: converted episode 0 is the A8 demo (LeRobot 1278 / 1280 / 814 / 821, asserted) and is never a query;
    human-video models get LIBERO-Ego `demo_00` of the task (swap: of the paired task), as in h4 / h5.
- `lib/nec/loss.py`: for each query frame and each of its 8 noise keys, the model's own `compute_loss(key, obs[None],
  actions[None], train=False)` (batch of one, mean over the 50 action steps of the 7-dim MSE). The batch of one is
  vectorised with `jax.vmap` (keys, frames of a group, groups). Keys: `jax.random.split(jax.random.fold_in(
  PRNGKey(20261203), qid), 8)`; compute_loss draws (epsilon, tau ~ Beta(1.5, 1)) from them as in training, so every
  model and condition sees the same noise. Inputs come from the code's own `CFTransform`, `action_chunk`,
  `demo_arrays` / `human_demo_arrays` / `robot_video_demo_arrays` / `empty_demo`. Parameters are loaded in bf16 as in
  the closed-loop policy. Decision: `train=False` (no image augmentation) for the M2 values.
- Loss check against the training logs (`scripts/check_train_loss.py`, `outputs/report/m1_train_loss_check_*.json`,
  `logs/m1/train_loss_check_*.log`): 4 batches of 32 from the model code's own `train.CFDataLoader` (training demo
  source, instruction dropout, seed), loss = mean of `compute_loss` as in train.py's loss_fn. 29/29 checkpoints pass:
  ratio to the mean logged loss within +-500 steps between 0.87 and 1.17 (with and without augmentation).
- Unit tests `tests/test_loss.py` on the real checkpoints of all 14 runs (`logs/m1/unit_tests_final_*.log`):
  74 passed, 2 skipped (B0 has no demo for the masking test):
  - same model, same demo, computed twice: bitwise identical (train and held-out groups);
  - demo masked: three different demo contents (empty_demo placeholder, the group's correct demo, a swapped demo)
    give bitwise identical losses, while the unmasked correct demo gives a different loss;
  - vmapped batch-of-one vs `compute_loss` called on its own with the same key: relative difference median 0.13%,
    max 1.13% over 56 values (14 runs x 4; bf16 rounding of differently shaped kernels); with the next key instead,
    7.1% to 686% (mean 78%), so the vmapped values use the intended noise. Earlier rounds (`unit_tests_*.log`,
    `unit_tests_r2_*.log`) failed only this comparison, at tolerances 0.2% and 1%, which are below bf16 rounding; the
    final threshold is 2% with the other-key negative control.
- Speed (`logs/dev/`): 65 ms per (query frame, key) for the Gemma-2B context experts (cf_a, cf_b, vid_b*; note that
  cf_a is Gemma 2B too, with random init), 25 ms for the MLP-4096 ones (cf_a2*, vid_a*); a bf16 GEMM benchmark on
  these H20s reaches 53 TFLOPS and the model 46, so the job is compute bound. compute_loss computes the prefix and the
  action tokens in one pass, so the 8 keys repeat the prefix. Decision: keep the model's compute_loss as GOAL.md
  requires instead of a faster re-implementation with a KV cache; M2 is then about 42 GPU hours, ~5.5 h on 8 GPUs
  instead of the estimated 1-2 h.
- Smoke runs of `scripts/run_loss.py --limit_groups 2` (`.cache/smoke`, not results) work end to end; first
  observation: for the video models the masked-demo loss is ~15x the correct-demo loss (vid_a_robot 19999: 0.94 vs
  0.06), i.e. masking is far out of their training distribution (they never saw a masked demo).

## M2 computation (2026-12-02 10:00 - 15:47 UTC, t-20261129233922-d9r42-worker-0)

- `scripts/m2_driver.py --gpus 1,2,3,4,6,7,0,5` (setsid nohup; `logs/m2/driver.log`, `logs/m2/driver_status.json`,
  one log per job `logs/m2/<run>_<step>.log`): 29 jobs (13 runs x 2 checkpoints + B0 x 3), short CF / B0 jobs first.
  Every job starts with the bitwise repeat check and the masked-demo check on its own checkpoint and stops if one
  fails.
- The jobs run the code of commit 7380714 (`lib/nec/loss.py`, `lib/nec/queries.py`, `scripts/run_loss.py` unchanged
  since; checked with `git diff 7380714 HEAD`).
- 10:37: the 6 cf_a2-family files (37 min each, 3.2 s per call of 128 query-key rows) and B0 10000 / 20000 (22 min
  each) are written; every start-of-job check so far is bitwise equal. The vid_b family started at 10:36
  (7.5 s per call, ~2.75 h per checkpoint). Expected end of M2 around 15:45.
- First look at the CF* family (`.cache/partial_report`, not a result file): N_swap on the training distribution is
  +82e-3 for cf_a2 at 19999 (L(correct) 0.063, random swap 0.145), larger at 20k than at 10k, and the same-scene swap
  hurts more than the random swap on the same frames.
- 13:35: the 8 vid_b-family files are written (168 min each); 18 of 29 files done, every start-of-job check bitwise
  equal. cf_a / cf_b (8.3 s per call, ~1.5 h per checkpoint) and the vid_a family (3.0 s per call, ~1.1 h) are
  running; expected end ~15:45.
- Analysis scripts checked on the finished files (`.cache/partial_report`, not results): `scripts/summarize.py`,
  `scripts/conclusions.py`, `scripts/report.py`. Added after looking at the first files: the training-distribution
  N_swap split into the 12 same-scene tasks and the other 24 (for the video models nearly all of the dependence sits
  in the same-scene tasks), a per-suite breakdown, and Spearman within the CF and the video family.
- 15:47: all 29 jobs finished, none restarted (`logs/m2/driver.log`: "all jobs finished: 29/29 done"); 42.1 GPU
  hours in total. `scripts/check_m2.py` -> `outputs/report/m2_files_check.json`: 29/29 files, 3,624,960 loss values,
  every expected key with shape [n_split, 8], NaN exactly where the same-scene swap does not apply, the query ids of
  queries.json, tau identical in all files (shared noise), all start-of-job checks bitwise equal, checkpoint and code
  as in the registry; 0 problems. (`necessity_commit` in a file's meta is HEAD at the time it was written; the code
  that computed the values is that of 7380714, see above.)
- After M2 the unit tests were rerun with test names (`logs/m1/unit_tests_verbose_*.log`): 74 passed, 2 skipped,
  the vmap-against-direct values identical to the final round (`outputs/report/m1_unit_tests.json`).

## M3 report (2026-12-02 15:48 - 16:30 UTC, t-20261129233922-d9r42-worker-0)

- `scripts/closed_loop.py` -> `outputs/report/closed_loop.{json,md}`: c1 and c3 recounted from the per-trial records
  of every result file; 13/13 equal the GOAL.md table, the video ones also their table.md and the paper's tab:video;
  each file checked for 50 trials (init states 0-49), seed 7, config, final checkpoint, demo mode and instruction
  setting; 0 problems. Machine B's files hold relative checkpoint paths (run from video_icl/code); they are resolved
  against `video_icl/code`. The contextflow_pi05 CF result files do not record the rendering; the demo_swap CF* files
  record S1 / S2 `default` and O1 / O2 `colorspace_linear` (noted in the report).
- `scripts/quote_external.py` -> `outputs/report/external_probes.json`: the demo_swap and video_icl probe numbers and the
  icl `gap_training/*` values the report quotes, with their source files (not recomputed).
- `scripts/summarize.py` -> `outputs/report/summary.json`, `scatter.json`, `scatter_train.png`, `scatter_held.png`,
  `steps.png`; `scripts/conclusions.py` -> `conclusions.md`, `summary_top.md`; `scripts/report.py` -> `REPORT.md`,
  `per_task_train.md`; `scripts/collect_tests.py` -> `m1_unit_tests.json`. Every number of REPORT.md is formatted by
  the scripts from these files.
- Decisions: intervals by bootstrap over query frames as GOAL.md says (summary.json also holds the bootstrap over
  query episodes); the scatter uses N_swap at 19999 with the closed-loop instruction setting (CF with, video without);
  the scatter axes are symmetric-log (linear within +-1e-3); ratios (N_none / N_swap, 20k / 10k) are shown only where
  the intervals exclude 0; "no dependence" means |N_swap| < 1e-3 on the training distribution (cf_b, vid_b s43);
  the same-scene comparison counts the models whose random swap raises the loss on those frames by more than 5%.
- Results (REPORT.md section 8):
  - training distribution: N_swap is near zero for CF-P (cf_b, +0.4e-3) and V-P s43 (vid_b s43, 0.0), +12 to +36e-3
    (24-57% of L(correct)) for the other video models, +82 to +144e-3 (130-208%) for CF-R and the CF* family;
    held-out: +31 to +40e-3 for those CF models, -7.1 to +4.1e-3 for the video models; masking is out of
    distribution (up to 15.5x L(correct), CF*+DS) and is not an estimate of the necessity;
  - 10k -> 20k: the training-distribution N_swap grows for 11 of 13 models (x1.13 to x1.98), the held-out one changes
    little (icl v2 decayed instead);
  - Spearman of c1 - c3 with the training-distribution N_swap 0.46 [-0.22, 0.80] (12 models; -0.12 within the video
    models), below the plan's 0.6; with the held-out N_swap 0.85 [0.50, 0.98];
  - a wrong demo from the same scene hurts more than one from another scene (10 of 11 models with a dependence); the
    video models' dependence sits in the 12 same-scene tasks; given a video, 6 of 8 video models do not use the
    instruction (L(correct) and N_swap within 2%);
  - B0 has a lower loss than every demo model on the training distribution and a higher one than 8 of 13 on the
    held-out tasks (B0 at 20000); reference only, not N_pair.
