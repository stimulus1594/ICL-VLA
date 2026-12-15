# cf_official PROGRESS_EXT (extension task, GOAL_EXT.md)

Host: t-20261126001512-qkjhj-worker-0 (8x H20), same as the main task. Times are UTC.
`$CO=/high_perf_store3/users/fuhu/zero-wam/cf_official`, `$EXT=$CO/ext`.

## 2026-12-02 17:58 X0 start (t-20261126001512-qkjhj-worker-0)

Started while the main task's M2 evaluations run (no GPU used by X0).

- `$EXT` initialised as its own git repository (tracks `lib/`, `scripts/`, `tests/`, `env_ext.sh`; `.gitignore`
  excludes `core/`, `relayout_code/`, `.cache/`). Local git identity root@<hostname>.
- `$EXT/relayout_code`: clone of relayout/code, detached at f7a82b9a4a93250dc54c4ac85390d518c12dc21c.
- `$EXT/core`: clone of `$CO`, detached at tag official_m1 (176de5b83e2e95382f78ffd514bdc211a4bb2bb7). READY_M1.json
  was already written (17:49), so the clone was made in X0.
- Decision (path resolution of the main modules): the main modules locate their data relative to their own file
  (`CO = Path(__file__).parents[1]`: checkpoints, code_official, the LeRobot meta copy, layout_lib). Imported from
  `$EXT/core/lib` they would look inside `$EXT/core`. Instead of patching module constants, `$EXT/core` gets four
  symlinks to the main task's directories, used read only: `checkpoints`, `code_official`, `layout_lib`,
  `.cache/lerobot`. They are git-ignored in the clone (the main `.gitignore` excludes them), so `git describe` of
  `$EXT/core` stays `official_m1` and the versions the modules report name the code really imported.

## 2026-12-02 18:03 X0 done (t-20261126001512-qkjhj-worker-0)

Read: official `custom_dataset.py` (`load_incontext_demonstration`: 8 frames at `np.linspace(0, n-1, 8, dtype=int)`,
states / actions at `np.linspace(0, n-1, min(128, n), dtype=int)` from cached float32 columns, padded with the last
row), `transforms.py` (`InjectDemoFromCustomDataset`: split "test" takes the task's first episode, single-slot
cache by task_index), `libero_incontext_policy.py` (`CustomLeRobotLiberoIncontextInputs` makes the masks
`dem_prompt_images_mask` per camera, `dem_prompt_all_states_mask`, `dem_prompt_all_actions_mask`, all True), and
`models/contextflow.py` (`ObservationIncontext.from_dict` maps them to `incontext_image_masks`,
`incontext_state_masks`, `incontext_action_masks`; demo images are only encoded if any mask is True
(`jax.lax.cond`), the Perceiver compressors use the masks in cross-attention, and the compressed tokens of a part
are valid only if any of its inputs is valid; masked tokens are excluded from the attention of all other tokens).
So `demo_off` (all masks False) removes the demonstration from the model's computation.

Code (`$EXT`, commit see git log):
- `lib/serve_ext.py`: `setup(server)` for `serve_official.main(setup=...)`: adds `demo_arrays` and `demo_off` to the
  DemoServer's `ext_fields` and wraps `build_demo`. `demo_arrays` swaps the dataset's cached state / action columns
  for copies with the demo episode's rows replaced, then calls the official `load_incontext_demonstration`
  (through the core's `load_episode`), so steps are taken and normalised the official way; images untouched.
  `demo_off` returns `post_inputs` that sets all three masks False. The cache key already covers both fields (the
  core's `demo_key` hashes every extension field).
- `lib/ext_eval.py`: `ExtPolicy(OfficialPolicy)` with a `request_fn` that adds the fields; `--retarget` reads d_T / d_P
  at the first inference of a trial (positions from the simulator minus `demo_sources.json` settled_xy, objects of
  relayout's `SPEC`) and rewrites the LeRobot arrays with `relayout.retarget.retarget_arrays` (float64 in, as
  relayout); d_T, d_P and the sha1 of the sent arrays go into the trial's `retrieval` record. The env is attached by
  wrapping `common.make_env` after layout_eval's wrapper, a trial starts at every `set_init_state`.
- `lib/probe_official.py`: offline probe through `DemoServer.infer` (same demo assembly as the closed loop).
- `env_ext.sh` / `env_ext_server.sh`, `scripts/eval_cell.sh` (fresh server per cell, ports 8300 + 10 GPU + slot),
  `scripts/run_cells.sh`, `scripts/unit_tests.sh`.
- Decision: relayout's functions are imported, not copied: `relayout.gen` imports only the standard library and numpy
  at module level, and with `$EXT/relayout_code` last on PYTHONPATH `contextflow` / `libero_icl` still come from
  `$CO/code_cf` (tested). So there is no `retarget_copy.py`.
- Decision: the extension's JAX cache `$EXT/.cache/jax/<host>` starts as a byte copy of the main task's single cache
  entry (sha256 fcc233d8...), so the extension's servers run the same compiled executable (needed for the bitwise
  `arrays_identity` check against the main task's cell).

Tests without weights (`scripts/unit_tests.sh PART=noweights`, 18:01, `$CO/logs/ext/unit_tests_x0.log`): all pass.
- `test_ext_noweights.py` 8 passed: imports (relayout from relayout_code, contextflow / libero_icl from code_cf, main
  modules from core); d_T = d_P = 0 leaves the four A8 demos unchanged bit for bit; a 10 cm d_T shifts the states by
  the offset schedule and the actions by (o(t+1) - o(t)) / G; the probe's query frames are demo_swap's (24 per task,
  3 episodes, not the demo); the LeRobot arrays equal relayout's libero4 arrays: max |difference| 0.0 for states and
  actions of 1278, 1280, 814, 821 (`$CO/logs/ext/x0_arrays_check.json`).
- `test_ext_server_cpu.py` 13 passed: client-read arrays = server dataset rows bit for bit; identity `demo_arrays`
  gives the default demo and model inputs bit for bit, changed arrays appear at the official step positions; with
  `demo_off` every demo mask is False and the rest of the inputs is unchanged; a later request without the fields is
  the default again.

## 2026-12-02 18:41 X1 done (t-20261126001512-qkjhj-worker-0)

Started at 18:35, right after the main task's M2 queue finished (18:34:58, all GPUs free: 3-4 MiB each, no
evaluation processes).

- Unit tests (`scripts/unit_tests.sh PART=all`, GPU 2), all pass: `test_ext_noweights.py` 9 passed (added after the
  smoke failure below: the request fields of every ExtPolicy mode, the retarget record at a trial's first inference and
  the per-trial reset, with a fake client and env), `test_ext_server_cpu.py` 13 passed, `test_ext_gpu.py` 6 passed:
  identity `demo_arrays` gives the same actions bit for bit (S1, O2; same random key); with `demo_off`, other episodes
  for every part or changed arrays leave the actions bit-identical, and they differ from the unmasked demo's (mean
  |difference| 0.21 S1, 0.19 O2); an empty instruction gives finite 50x7 actions (mean |difference| to the
  instruction's 0.076 S1, 0.069 O2). `$CO/logs/ext/unit_tests_x1.log`, `unit_gpu.log`.
- GPU smoke (`scripts/x1_smoke.sh`, results `$CO/outputs/eval/ext/smoke/`, logs `$CO/logs/ext/smoke/`):
  - first attempt: no_prompt, no_demo and demo_ep2 ran; rt_shift10 failed at `set_task` (KeyError 'O2'): ExtPolicy
    kept demo_sources.json in `self.sources`, the attribute OfficialPolicy uses for its demo-source counter and resets
    in `set_task`. Renamed to `retarget_sources`; the failed attempt's logs are in `$CO/logs/ext/smoke_attempt1/`.
  - rt_shift10 O2, 2 trials: 1/2. Per trial d_T = (0.1, 0) and (-0.1, 0) (= the layout_eval displacement, since O2's
    init state places the sauce where the demo's scene had it), d_P 1.8 cm and 2.4 cm, sha1 of each trial's arrays
    recorded; the server reports images 821, states / actions "arrays" with the same sha1 (one source per trial).
  - no_prompt O2 1/1 (server log: prompt '', official demo 821); no_demo O2 0/1 (server: `demo_off: true`); demo_ep2
    O2 1/1 (all parts from episode 830, the task's 2nd episode).
- Committed and tagged `ext_m1` (see `git -C $EXT log`).

## 2026-12-02 18:50 X2: equivalence check passed, the other 30 cells started (t-20261126001512-qkjhj-worker-0)

- Offline probe (`scripts/probe.sh run1 1`, 18:41-18:43, GPU 1): `$CO/outputs/eval/ext/probe/official.{json,txt}`.
- `arrays_identity` O2 (`scripts/run_cells.sh SET=identity`, GPU 0, 18:41-18:49): 47/50. Against the main task's
  `none` O2 (`$CO/outputs/eval/official/none/libero_object/task_05.json`): success identical for 50/50 init states and
  success and steps identical for 50/50 (`python -m ext_report check`, `$CO/outputs/eval/ext/report/checks_ext.json`).
  Sending the dataset's own arrays through `demo_arrays` therefore changes nothing in the closed loop; the extension
  server (same compiled executable via the copied JAX cache entry) reproduces the main server bit for bit.
- 18:50: `scripts/run_cells.sh SET=rest` (30 cells, 24 slots on GPUs 0-7).

## 2026-12-02 19:20 X2 done (t-20261126001512-qkjhj-worker-0)

- `scripts/run_cells.sh SET=rest`: 30 cells, 18:50:14-19:16:17, all on the first attempt (24 slots, then the main
  task's T2 queue filled the slots this queue freed, at most 3 server / client pairs per GPU in total).
- Check (`python -m ext_report check`, `$CO/outputs/eval/ext/report/checks_ext.json`): 31/31 cells pass (50 trials,
  init states 0-49, seed 7, replan 5; condition, perturbation, colour fix (args and layout.json texture colourspaces),
  run1, official commit, `$EXT` (ext_m1...), core (official_m1), layout_lib (layout_m1); server-reported demo source:
  `arrays` with the sha1 the client sent for re-targeted / identity cells, `demo_off` for no_demo, the official demo
  for no_prompt, the 2nd / 3rd episode for demo_ep2 / demo_ep3; every perturbed trial's displacement equal to
  layout_test's cf_a2 cell; every re-targeted trial's d_T equal to the settled target position of layout.json minus
  the demo scene's (demo_sources.json), within 2e-5 m).
- Results (`$CO/outputs/eval/ext/report/numbers_ext.json`): re-targeted demo none 161, shift5 132, shift10 95 of 200,
  swap 47/100 (O1 0, O2 47); without re-targeting 153 / 137 / 86 / 0; CF* + re-targeting 135 / 122 / 99 / 48.
  no_prompt 108/200, no_demo 0/200, demo_ep2 142/200, demo_ep3 145/200 (A8 demo 153).
- Probe (`$CO/outputs/eval/ext/probe/official.{json,txt}`): change of the first 5 actions: images 0.0016-0.0023,
  states 0.0415-0.0700, actions 0.0006-0.0007, no demo 0.243-0.289, no instruction 0.028-0.067.

## 2026-12-02 19:20 X3 done (t-20261126001512-qkjhj-worker-0)

- `$CO/outputs/report/REPORT_EXT.md` (`python -m ext_report report`; `lib/ext_report.py`, `lib/ext_report_md.py`,
  `lib/ext_conclusions.py`; statistics copied from layout_test `lib/layout_report.py` at e60d758): section 0 setup
  (relation to the main task, protocol, conditions, re-targeting and demo_off, checks, equivalence check), 1
  re-targeted demo (success table with paired tests against the main task's cells, CF* and CF* + re-targeting side
  by side, first close old / new, the old-place losses at shift10, the swapped-in objects, displacements), 2
  instruction / demo controls and other demo episodes (paired against the main task's none; CF-R, CF-P, CF*+DS next to
  them with the rendering caveat), 3 probe next to CF* and CF*+DS, 4 answers to the six questions (question 6 uses
  the main task's numbers.json, written before this report).
- Decision: question 2's "does the demo say which task to do" is answered from the success without instruction and
  the paired-task completions (0/200 in no_prompt); the main REPORT.md was complete (sections 0-6) before this report.

## 2026-12-02 19:52 extension complete (t-20261126001512-qkjhj-worker-0)

- REPORT_EXT.md regenerated after the main task's T2 (`python -m ext_report report`); the X0 arrays check it cites is
  copied to `$CO/outputs/eval/ext/report/arrays_check_x0.json`. Every number comes from
  `$CO/outputs/eval/ext/report/numbers_ext.json` (which names the result file of every cell, this task's and the
  earlier projects'), the probe files and `checks_ext.json`.
- Milestones: X0 (18:03), X1 (18:41, tag ext_m1), X2 (19:20, 31/31 cells, probe), X3 (19:20). `$EXT` repository
  clean; GPUs idle, no extension processes left.
