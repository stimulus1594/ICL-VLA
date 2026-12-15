---
license: mit
task_categories:
- robotics
tags:
- world-model
- libero
- counterfactual
- action-conditioning
- benchmark
size_categories:
- 10K<n<100K
---

# LIBERO branch-rollout benchmark (EXP-20260722-004, C-line + Tier-1)

Data generated for a study on **metric readiness for video world models**: specifically,
whether a learned model's outputs actually respond to the *action* it is conditioned on,
rather than to the presence of a conditioning signal at all.

Everything here was produced by live MuJoCo simulation on an AMD MI325X node.
It is **not** a repackaging of the public LIBERO release. See "What is NOT here".

## What is here

### `c2_branches/` — 9,000 branch rollouts (28 GB)

10 `libero_spatial` tasks x 50 demos x 3 branch points x 6 rungs.

For each `(task, demo)`:

1. The sim is forced into the demo's own recorded initial layout
   (`reset_from_xml_string` -> `sim.reset()` -> `set_state_from_flattened(states[0])` -> `sim.forward()`).
2. The demo's recorded actions are stepped forward **once, continuously**, producing a freshly
   simulated trajectory. Live sim state is saved at trajectory fractions **0.25 / 0.5 / 0.75**,
   and frames are rendered at every step (the shared `history_*` prefix).
3. From each saved checkpoint state, for each of **K=6 rungs** (1 anchor + 5 graded negatives),
   the state is restored exactly and the rung's action continuation is rolled out, rendering
   every step and calling `check_success()` every step.

Rung families present per branch point:

| file | meaning |
| --- | --- |
| `branch_<t>_anchor.npz` | the demo's own true action continuation |
| `branch_<t>_noise_sigma_<s>.npz` | true actions + Gaussian noise, graded sigma |
| `branch_<t>_single_dim_freeze.npz` | one action dimension held constant |
| `branch_<t>_cross_demo.npz` | actions taken from a different demo |
| `history_<t>.npz` | shared frame prefix up to the branch point |
| `_result.json` | per-demo labels and metadata |

Frames are stored as compressed `uint8` `.npz` (`agentview` and `eye_in_hand`), deliberately
not encoded to mp4: OSMesa rendering was the measured bottleneck at ~200 ms/step and the
downstream pipeline consumes raw frame tensors directly.

**Every label is computed by simulating forward, not copied.** A rollout is positive iff
`check_success()` returned True at any step *of that specific rollout*. Nothing here depends
on reproducing the upstream hdf5's own recorded outcome — C1 established that recorded-future
comparison diverges quickly due to a known upstream MuJoCo determinism issue, so the design
avoids depending on it entirely.

### `tier1/` — contrastive retrieval runs (3.3 GB)

- `replay/` — `oracle.npz` and per-demo futures used as the retrieval pool
- `runs/` — 12 trained checkpoints (`b1_*` effective-N sweep, `b2_task_strat`, `b3_action_blind`)
- `evals_panel/`, `evals/`, `line_c/`, `report_tables.md` — evaluation outputs and the results table

`report_tables.md` contains the measured 8-GPU speedup (6.36x at constant effective N=512)
and the retrieval / ablation table.

### `hires_figs1024/` — 1024px renders (180 MB) and `rung_survey.json`

### Provenance code

`c2_branch_collect.py` and `hires_render.py` are the exact scripts that produced this data.

## What is NOT here, and why

Three things were deliberately excluded because they are reproducible from elsewhere:

| excluded | size | how to get it back |
| --- | --- | --- |
| `datasets/libero_spatial` (10 hdf5) | 5.9 GB | official LIBERO dataset download |
| `LIBERO/` upstream repo | 744 MB | `git clone` the LIBERO project |
| `tier1/cache/{fut,hist,act}.npy` | 7.2 GB | derived tensor cache, rebuilt from `replay/` |

## Regenerating `c2_branches`

```bash
PYTHONPATH=/path/to/LIBERO python3 c2_branch_collect.py \
    --shard-id 0 --num-shards 128 \
    --datasets-dir /path/to/datasets/libero_spatial \
    --out-dir /path/to/c2_branches
```

Collection is resumable: one `_result.json` per `(task, demo)` is written atomically
(temp file + rename) only after all branch points and rungs for that demo complete, and any
demo with an existing result file is skipped on restart.

Be aware this is expensive: 9,000 rollouts rendered at ~200 ms/step.

## Caveat on the associated metric

The action-response diagnostic used with this data reports two quantities. The
`between_actions` variant (same noise, same history, same timestep, **only the action differs**)
is the meaningful one. The `vs_null` variant is a known trap: a model scores well on it merely
by learning that *some* conditioning signal is present, without distinguishing which action.
Do not report `vs_null` as evidence of action conditioning.

## Citation / contact

Part of EXP-20260722-004. Released with approval.
