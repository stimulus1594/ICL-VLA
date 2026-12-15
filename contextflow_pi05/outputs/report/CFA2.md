# CF-A' (closer to the paper) and B1 with the paper's learning rate

All on pi0.5, same data/schedule as cf_a (20k steps, batch 32, cosine 2.5e-5 -> 2.5e-6), 50 trials per task, demo = A8 demo (c1).
LIBERO-Object evals use embodied_icl/eicl/cf_colorspace_eval.py (texture colour fix); Spatial uses the plain eval.

## Changes (code branch contextflow)
- `cf_a2`: robot state is a continuous token of the action expert (`ContextFlowConfig.continuous_state`, `state_proj`, state
  removed from the prompt), SigLIP trained (`freeze_siglip=False`), context expert `gemma_2b_mlp4096` (MLP 4096, random init), LoRA action expert as before.
- `cf_a2_full`: cf_a2 with the whole action expert trained (no LoRA). Ablation, added after the probe showed cf_a2 ignores the state token.
- `b1_paper`: B1 with constant lr 2.5e-6 (was 2.5e-5).
- Unit tests: `contextflow/tests` 12 passed (2 new: state token reaches the actions, variant shapes).
- Not done: pi0_base (pi0) backbone; the demo SigLIP tokens still get stop_gradient (SigLIP is trained through the current images only).

## Closed-loop successes (of 50)
| model | S1 | S2 | O1 | O2 |
|---|---|---|---|---|
| old CF-A (cf_a) | 0 | 0 | see REPORT.md | 21 -> 25 (colour fix) |
| B1, lr 2.5e-5 (old) | 37 | 32 | 14 (11 colour-fixed) | 34 |
| B1, lr 2.5e-6 (b1_paper) | 21 | 50 | 49 | 45 |
| cf_a2 (LoRA action expert) | 35 | 30 | 25 | 48 |
| cf_a2_full (full action expert) | 14 | 0 | 36 | 41 |
| cf_a2_full @10k | 10 | 0 | 43 | 41 |

## Probes (offline, same noise; "change" = mean abs change of the first 5 predicted actions, env units)
| model | state +40 steps (S1 / O2 / train TO1) | demo images swapped | demo state+actions swapped (S1) |
|---|---|---|---|
| cf_a (old) | 0.006 (S1) | 0.0004 | 0.06-0.14 |
| cf_a2 | 0.005 / 0.001 / 0.001 | 0.0003-0.0006 | 0.114 |
| cf_a2_full | 0.114 / 0.013 / 0.010 | 0.0003 | 0.154 |

Training loss at the last step: cf_a 0.084, cf_a2 ~0.063, cf_a2_full ~0.069, CF-B 0.045 (earlier report).

## Reading
- Acceptance "S1, S2 no longer 0": met by cf_a2 (35, 30). cf_a2_full gets S1 14 but S2 0.
- Acceptance "probe shows the model uses the state": met only by cf_a2_full. With a LoRA action expert the new state token is not read
  (change 0.005 at steps 2k, 4k, 6k, 10k and 20k); with a fully trained action expert it is read from step 2k on.
- Using the state did not help Spatial generalisation here (cf_a2_full S2 0/50); the LoRA model that ignores the state does better.
  The two goals in the task description therefore pull apart in this setup. One run per model: differences of ~14 points are within the
  run-to-run spread reported earlier, so per-task comparisons are weak.
- Demo images are still not read by either model (change <= 0.0006), same as the old CF-A. The demo is used through its state/action sequence only.
- B1 with the paper lr: O1 14 -> 49 and S2 32 -> 50, S1 37 -> 21, O2 34 -> 45. The learning rate explains most of the low O1 number.
