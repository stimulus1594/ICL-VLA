# ICML 2027 draft: "Replaying Instead of Imitating: Layout Coupling Makes In-Context Robot Policies Copy Demonstrated Trajectories"

The next draft follows `OUTLINE.md` (2026-12-03): a policy reads from its demonstration only what the training pairs make necessary (replay, scene recognition, memorised targets and non-targets).

Official ICML 2027 style (copied from `$ZW/paper_icml2027`, which is not modified). Main file `main.tex`, sections in
`sections/`, figures in `figures/`, generated tables in `generated/`. Compile: `../tools/tectonic -X compile main.tex`
(tectonic 0.15.0 in `relayout/tools/`, downloads TeX packages on first use).

Research plan: `relayout/PLAN.md`; execution log: `relayout/PROGRESS.md`.

## Where every number comes from

Paths relative to `/high_perf_store3/users/fuhu/zero-wam`.

| Paper part | Source |
| --- | --- |
| Table 1 (generated: `generated/replay_table.tex`), released ContextFlow rows and Sec. 2 sentences | `cf_official/outputs/report/numbers.json` (`agg`, `compare`, `parts`; written on host qkjhj, read only) |
| Table 2 (generated: `generated/retarget_table.tex`) | `relayout/outputs/report/layout_tables_r7.json`, `cf_official/outputs/report/numbers.json`, `cf_official/outputs/eval/ext/report/numbers_ext.json` (`rt`) |
| Sec. 3 Proposition 3 (linear model) check | `paper/scripts/check_linear_model.py` -> `generated/linear_model_check.json` |
| Sec. 3 / App. replayability across datasets | `relayout/outputs/report/replay_ratio.json` (`python -m relayout.replay_ratio`), table `generated/replay_ratio_table.tex` |
| Sec. 4 group statistics (v2 / v3 / v4, held-out textures on targets) | `relayout/data/relayout_{app,shape,same}_v1/task_*/{summary.json,g*/m*/meta.json}` -> `numbers.json` (`groups/*`) |
| Sec. 5.1 toy shape-noise / same-shape numbers, Fig. toy (e) | `relayout/toy/runs/{shape,shapejit*,shapesame}_fixmix0.4_*.json` -> `numbers.json` (`toy_shape/*`) |
| Table 1, Sec. 2 (layout perturbations of CF*, CF*+DS, V-R, B1, B0) | `layout_test/outputs/eval/<model>/<perturb>/<suite>/task_XX{,.layout}.json` (read only), tables by `relayout/code/relayout/report.py` -> `relayout/outputs/report/layout_tables.json`, `LAYOUT.md` |
| Table 1 replay row, Sec. 2 replay comparisons | `relayout/outputs/eval/replay_{open,state}/...`, same report |
| Table 2 (re-targeted demonstration), App. B0 numbers | `relayout/outputs/eval/{cf_a2_rt,b0h}/...`, report -> `relayout/outputs/report/layout_tables_r7.json`, `LAYOUT_R7.md` |
| Sec. 2 retrieval numbers, App. retrieval | `outputs/icl_exploration_20261126/numbers.json` (`rate/*`), `icl-exploration.md` |
| Sec. 2 / App. component swaps | `demo_swap/outputs/report/numbers.json` (`closed_loop`), table by `paper/scripts/make_tables.py` -> `generated/swaps_table.tex` |
| Sec. 3 replay-predictor errors | `relayout/outputs/report/replayability.json` (`python -m relayout.replayability`) |
| Sec. 4, App. re-arranged demonstrations, Fig. gen | `relayout/data/relayout_v1/task_*/{plan.json,mode_*/summary.json}`; table `generated/gen_table.tex`, figure `figures/gen.pdf` (`make_tables.py`, `make_figures.py`) |
| Sec. 5.1, Table toy, Fig. toy | `relayout/toy/runs/{sweep,tr,div,mixed}_*.json`, `baselines.json`; `generated/toy_table.tex`, `generated/numbers_toy2.json`, `figures/toy.pdf` |
| Table main (CF*-LC, CF*-LD, CF*-LDA) | `relayout/outputs/eval/{rl_cpl,rl_dec,rl_dec_c2,rl_dec_c3,rl_app,rl_app_np,rl_app_c2,rl_app_c3,rl_app8,rl_app8_np}/...`; no-instruction controls `relayout/outputs/eval/{cf_a2_np,rl_dec_np}/...`; tables by `relayout/code/relayout/report.py` -> `relayout/outputs/report/layout_tables.json` |
| R8 (LIBERO-90 living-room tasks 46-54 without 51) | `relayout/outputs/eval_l90/<model>/<perturb>/libero_90/task_XX{,.layout}.json` (20 trials per cell), test demonstrations and specs `relayout/data/l90_demos/`; tables by `relayout/code/relayout/report_l90.py` -> `relayout/outputs/report/l90_tables.json`, `L90.md` |

| Table probe (generated: `generated/probe_table.tex`), Sec. 5.2 probe sentences | `relayout/outputs/eval_probe/from{8,1}/<model>/none/libero_object/task_{09,04}.layout.json` (scene-versus-demonstration probe, `scripts/probe_cells.sh`), read by `relayout/code/relayout/probe.py` |
| Sec. 5.2 and App. E R8 scene-task sentences (first grasps at an object of the scene's LIBERO-10 training task, both objects lifted, target lifted, successes on LIBERO-90 48, 49, 52, 53) | `paper/scripts/make_tables.py` `r8_scene_task_numbers` over `relayout/outputs/eval_l90/<model>/none/libero_90/task_{48,49,52,53}.layout.json` -> `numbers.json` (`r8scene/<model>`) |
| Sec. 5.2 first closures nearer the new / old place after shift10 and swap, App. E distractor substitutions D1 / D2 | `make_tables.first_close_numbers` over the layout records (`first_close.dist_target_new/old`; D1 / D2 from `relayout/outputs/eval_dsub`, `relayout.novel` task ids 4, 5) -> `numbers.json` (`fc/<model>/<task>/<perturb>`, `dsub/<model>/<task>`) |
| App. Table pertask (generated: `generated/pertask_table.tex`), App. B per-task sentence | `relayout/outputs/report/layout_tables.json` (`per_task`); the S2 plate numbers (raised by more than 1 cm: CF* 9, CF*-LC 43 of 50; 29 of CF*-LC's 34 failures after lifting the bowl) from `max_lift` / `lifted` / `done` in `layout_test/outputs/eval/cf_a2/none/libero_spatial/task_08.layout.json` and `relayout/outputs/eval/rl_cpl/none/libero_spatial/task_08.layout.json` |
| Table heldobj (generated: `generated/heldobj_table.tex`) | layout files of O1 / O2 (`relayout/outputs/eval`, `layout_test/outputs/eval`) and N1-N3 (`relayout/outputs/eval_novel`), read by `relayout/code/relayout/grasps.py` |
| App. groups table (generated: `generated/groups_table.tex`), Sec. 4 group counts | `relayout/data/relayout_{app,shape,same,mate,mate_held,shuffle}_v1/task_*/{summary.json,g*/m*/meta.json}` -> `numbers.json` (`groups/*`) |
| Sec. 5.2 final \oursheldshf{} paragraph: offline fit of the group pairs, App. pairfit (generated: `generated/pairfit_table.tex`) | `relayout/outputs/report/pairfit/<model>[_np].json` (`python -m relayout.pairfit`, driver `relayout/scripts/pairfit_runs.sh`) -> `numbers.json` (`pairfit/<model>/<group kind>|<layout kind>`, `pairfit/<model>/identity|swap|texture`) |
| Sec. 5.2 share of group pairs with a swap layout (41%) | `relayout/data/relayout_{mate_held,shuffle}_v1/task_*/g*/m*/meta.json` and `relayout/data/relayout_v1/task_*/plan.json` -> `numbers.json` (`swappairs/<directory>`, `make_tables.swap_pair_shares`) |
| Sec. 5.2 first grasps after the swap (62 / 75 of 100 at the object on the old spot) | layout files of the swap cells (`relayout.grasps`) -> `numbers.json` (`swapgrasp/<model>/<task>`) |
| Abstract / Sec. 1 / Sec. 5.2 never-seen objects after the 10 cm shift (78 and 88 of 150, CF* 47) | `relayout/outputs/report/novel_tables.json` -> `numbers.json` (`novel/<model>/<perturb>`) |
| Sec. 5.1 non-target and task-scene numbers, Fig. toymem | `relayout/toy/runs/{shapepool,shapepool_absent,bankpool,banktex,bankheld,shapesame}_fixmix0.4_s*_10k.json`, `ts*_s*_10k.json`, `pr*_s*_10k.json` (`toy/r4c_summary.py`); `make_figures.fig_toy_memory` |
| Sec. 5.2 natural-look groups (\oursnat{} = rl_mate_nat_shf, v9; \oursrtx{} = rl_mate_rtx_shf, v10), Table main rows, Fig. 1a red bars | `relayout/outputs/eval{,_novel,_l90}/rl_mate_{nat,rtx}_shf[_np|_s43|_s43_np]/...` via `relayout/outputs/report/{layout,novel,l90}_tables.json` -> `numbers.json` (`main/*`, `novel/*`, `heldobj/*`, `swapgrasp/*`); Fig. 1 from `make_figures.fig_replay` (`FINAL` names the policy) |
| Sec. 5.2 intermediate checkpoints (v7 and v9 at 10k, the appearance-group policy at 10k) | `layout_tables.json` keys `<model>_10000|held|<perturbation>` (the 10k models are in `scripts/reports_r8r9.sh`'s list) -> `numbers.json` (`layout/<model>/...`, `make_tables.checkpoint_numbers`) |
| Sec. 5.2 second seeds of the pairing rule (92 vs 21 of 100) and other quoted paired tests | `layout_tables.json` (`paired`) -> `numbers.json` (`paired/<a>|<b>|<group>|<perturbation>`, `make_tables.paired_numbers`) |
| App. groups rows v9 / v10 | `relayout/data/relayout_{natmate,natretex}_v1/task_*/{summary.json,g*/m*/meta.json}` -> `numbers.json` (`groups/*`) |
| App. pairfit on re-textured natural-mesh groups (v10 data) and on v9's natural-look groups | `relayout/outputs/report/pairfit_{rtx,nat}/<model>.json` (`scripts/pairfit_rtx.sh`) -> `numbers.json` (`pairfit_rtx/<model>/swap|<split>`, `pairfit_nat/<model>/swap|<split>`) |

Regenerate: `source relayout/env.sh; python paper/scripts/make_tables.py; python paper/scripts/make_figures.py`.

## Open items

- Length (2026-12-04 12:50): the main text ends at the bottom of page 8 (ICML allows 8 pages before the statements, references
  and appendix). Fig. toymem, Table heldobj and Table probe are now in the appendix; adding v7 / v8 results needs cuts elsewhere.

- Fill Table main, the R2 controls and the abstract when `rl_dec` / `rl_cpl` are evaluated; teaser figure (`make_figures.py`
  draws it once `rl_dec` results exist); second training seed.
- The 8 references added by hand (Dasari 2020, MimicGen, Duan 2017, D'Amour 2022, Finn 2017, Shah 2020, Instant Policy, KAT) have their conference / journal versions (checked 2026-12-03); the 2026 arXiv entries have no peer-reviewed version yet.
- Before submission: no `TBD` / `\pending`, anonymous supplementary material, AI use statement confirmed by the authors.
