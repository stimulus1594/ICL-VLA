# ICML 2027 draft: "Context Is Used Only When It Is Needed: In-Context Imitation and Self-Improvement for Vision-Language-Action Models"

Official ICML 2027 style (`icml2027.sty`, `icml2027.bst` from https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip).
Main file `main.tex`; sections in `sections/`; figures in `figures/`.

The method and the experiment plan follow `embodied_icl/DESIGN.md` (goals A and B, necessity principle) and
`embodied_icl/ICML2027_PLAN.md`. Where the two differ, the paper follows the plan (its Sec. 6.7: ContextFlow-pi0.5 as
the starting structure, wrist-trajectory stream instead of hand-to-gripper retargeting, latent tasks L1/L2 instead of
H1-H3, counterfactual context pairs, shared-first-attempt protocol, ContextFlow 36/4 split first).
Experiment ids E0-E9 in the text and in the orange boxes are those of the plan (Sec. 7).

## What is real and what is a placeholder

| Part | Status |
| --- | --- |
| Sec. 2 (propositions, retry selection effect, Fig. 2, Table 1) | real: proofs in App. A; data and scripts below |
| Sec. 3 (method) | design from DESIGN.md / PLAN; only the subgoal labels and the latency numbers are measured |
| Sec. 4.2 (diagnosis, E0), Tables 2 and `tab:layout`, Fig. 4, App. E | real, except the boxes for E0.1/E0.2 (necessity estimates) and E0.4; layout tests added 2026-12-07 |
| Sec. 4.3 (critic, E1.1), App. C (`tab:critic`) | real for robot data (added 2026-12-07); E1.2 (human videos), E1.3 (VLM) not run |
| Sec. 4.4 (A), Table 3 | baseline rows real; the rows of our model are placeholders; instruction-only pi0 baselines in App. `app:pi0` (added 2026-12-07) |
| Sec. 4.5 (B), Table `tab:b`, Fig. `fig:curves`, App. `app:b` | real: E5.0, E5.1, E7.1 (added 2026-12-07); E5.2/E5.3 not run |
| Sec. 4.6-4.7 (E8, ablations), Table 5, Fig. 1 | placeholders (`TBD`, orange boxes) |

Rendering: rows from the 2026-12-01 draft (Tables 2 and 3) use the default renderer except where App. `app:protocol` says
otherwise; everything added on 2026-12-07 uses the colour-corrected renderer on every task (B0: 13.5% instead of 10.0%).

Do not type numbers into the TBD cells by hand: each must come from a result file, through a script where possible.

## Where the numbers come from

All paths are relative to `/high_perf_store3/users/fuhu/zero-wam`.

| Paper part | Source |
| --- | --- |
| Sec. 2, Fig. 2, App. D (independent retries, Beta-binomial fit, failure paths, failure labels) | `outputs/dpt_probe/run1/<task>/scenes.jsonl`, `outputs/dpt_probe/run1/summary.json`, `embodied_icl/outputs/failure_videos/always_fail_labels.json`; figure and fit by `scripts/make_figures.py` (`figures/numbers.json`, key `retry`) |
| Table 1, App. A (L1 reference values) | `scripts/latent_reference.py` -> `figures/latent_reference.json` |
| Sec. 3.1, App. B (subgoal labels) | `embodied_icl/outputs/subtasks/libero_raw_summary.json`, `embodied_icl/outputs/subtasks/libero_ego/summary.json` |
| Sec. 3.2 (latency) | `contextflow_pi05/outputs/report/m3_latency_cf_a.json`, `m3_latency_b0_pi05base.json` |
| App. B (detectable differences) | `scripts/mcnemar_power.py` (exact; the plan's simulated table differs by at most 1 point) |
| Table 2, Sec. 4.2, App. E.2 (ContextFlow-style models, B0, B1) | `contextflow_pi05/outputs/eval/{b0,b1,b1_paper,cf_a/c1..c6,cf_b/c1..c6,cf_a2_19999/task,cf_a2_demo_siglip_19999/{task,mismatch,none}}` |
| Fig. 4, App. E.6, E.7 (component swaps, probes) | `demo_swap/outputs/eval/`, `demo_swap/outputs/probe/`, `demo_swap/outputs/report/REPORT.md` |
| Table 2, App. E.8 (pixel-only models) | `video_icl/outputs/eval/<model>/<seed>/{held,train}/`, `.../probe.json`, `video_icl/outputs/report/REPORT.md`, `REPORT_D.md` |
| Table 2, Sec. 4.2, App. E.9 (retrieval policies, probes over training) | `icl/README.md`, `icl/outputs/eval/`, `icl/outputs/offline_eval/probe/`, `outputs/icl_exploration_20261126/{icl-exploration.md,numbers.json}` |
| App. E.10 (scene analysis) | LIBERO BDDL files, `shared/libero/LIBERO/libero/libero/bddl_files/` |
| Table 3 baseline rows | as Table 2; ContextFlow row copied from the ContextFlow paper |
| Table `tab:layout` (layout tests) | `relayout/outputs/report/layout_tables.json` (CF*, CF*+DS, V-R, B1, replay, trajectory transfer; evaluations in `layout_test/` and `relayout/`), `cf_official/outputs/report/numbers.json` (released ContextFlow, three runs, per trial) |
| Sec. 4.3, `tab:critic` (E1.1) | `critic/outputs/eval/metrics.json`, `critic/outputs/eval/fork_rung_prior.json` |
| Table `tab:b`, Fig. `fig:curves`, App. `app:b` (E5.0, E5.1) | `latent_e51/ll/outputs/report/e51_stats.json`, `numbers_e51_train.json` (report: `REPORT_E51_TRAIN.md`) |
| Table `tab:b` ordinary column, App. `app:b` (E7.1) | `libero_latent/outputs/report/numbers_e71.json` (report: `REPORT_E71.md`) |
| App. `app:pi0` (instruction-only pi0 baselines) | `pi0_check/report/numbers.json`, `pi0_check/A/outputs/eval/official_client/a32/` (report: `pi0_check/report/REPORT.md`) |

Every number added on 2026-12-07 is a `\res{<key>}` macro or a generated table row: `scripts/collect_results.py` reads the
files above and writes `generated/macros.tex`, `generated/tab_*.tex`, `generated/results.json` (each value with its source) and
`figures/b_curves.pdf`.

Regenerate (on the experiment machine, not on Overleaf):

```bash
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
python scripts/make_figures.py                       # figures/*.pdf, figures/numbers.json
python scripts/latent_reference.py                   # figures/latent_reference.json
python scripts/mcnemar_power.py                      # App. B table
/high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python scripts/collect_results.py   # generated/, figures/b_curves.pdf
curl -sS "https://export.arxiv.org/api/query?id_list=<first ids in scripts/make_bib.py>&max_results=60" -o /tmp/arxiv_meta.xml
curl -sS "https://export.arxiv.org/api/query?id_list=<remaining ids>&max_results=60" -o /tmp/arxiv_meta2.xml
python scripts/make_bib.py /tmp/arxiv_meta.xml /tmp/arxiv_meta2.xml > references.bib
```

## Open items

- Fill in E0.1/E0.2 (necessity estimates), E0.4, then E2, E3, E5.2, E5.3 and E8 as they finish (plan Sec. 10:
  abstract 2027-01-14, full paper 2027-01-22 AoE). The abstract and Fig. 1 need the A numbers.
- 2026-12-07 results that contradict the plan: the critic fails its gate on held-out tasks; on L1 the history gain does
  not need the scene's own failure and stays 36 points below the Bayes reference; on ordinary tasks the history adds
  nothing (E7.1). The abstract sentence on (B) carries a note; the framing of (B) needs a decision.
- Sec. 3.2 says the context expert is randomly initialized as in CF* (the plan left CF-A vs CF-B to decision G0; the
  diagnosis favours random initialization). Confirm.
- Page limit: with the current placeholders the main text ends on page 8. Results text will replace placeholders;
  re-check after every update.
- Before submission: switch `todonotes` to `disable` and remove every `TBD`; confirm the AI Use Statement; re-check
  every venue in `references.bib` and prefer peer-reviewed versions; keep the paper anonymous (no links to
  non-anonymous repositories).
