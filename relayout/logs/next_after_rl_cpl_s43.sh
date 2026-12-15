#!/bin/bash
# GPUs 4-7 after the rl_cpl seed-43 evaluation (run by the scripts/after_final.sh waiter of rl_cpl s43).
# Revised 2026-12-04 13:30 (PROGRESS.md 2026-12-04 13:30; the 12:50 version, v8 first, is .v3; 10:50: .v2; 12-02: .v1).
# The pair fit on procedural-texture groups (outputs/report/pairfit_proc) shows that rl_mate_held_shf already finds the
# target in swapped pairs of looks it never saw, so v8 (more randomised looks) is not the first suspect either; v9 first:
# rl_mate_nat_shf (natural-look identity groups whose target category varies with the group, data/relayout_mate_nat_v1),
# with the 10k checks of scripts/chain_v7.sh; v8 instead if the v9 data are missing. Then, if the v7 run on GPUs 0-3
# (rl_mate_held_shf_sw) has raised the held-out swaps (O1+O2 swap >= 15/100), rl_mate_held_shf_swo, otherwise rl_dec_ds.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
bash $RL/scripts/reports_r8r9.sh "reports regenerated after the rl_cpl seed-43 evaluation (auto: logs/next_after_rl_cpl_s43.sh, $(hostname))"
if [ -f $RL/data/relayout_mate_nat_v1/task_129/summary.json ] || [ -d $RL/data/relayout_mate_nat_v1/task_129 ]; then
  M=rl_mate_nat_shf; D="v9: natural-look identity groups"
else
  M=rl_mate_proc_shf; D="v8: procedural textures in the identity groups"
fi
echo "- $(ts) GPUs 4-7 (logs/next_after_rl_cpl_s43.sh, revised 2026-12-04 13:30): $M ($D) next" >> $RL/PROGRESS.md
bash $RL/scripts/chain_v7.sh $M "4 5 6 7" "$D" >> $RL/logs/chain_v7_$M.log 2>&1
source $RL/env.sh
SW=$(python - <<PY
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
b = 0
for m in ("rl_mate_held_shf_sw", "rl_mate_held_shf_sw_np"):
    a = t.get(f"{m}|held|swap")
    if a:
        b = max(b, a["success"])
print(b)
PY
)
if [ "${SW:-0}" -ge 15 ]; then NEXT=rl_mate_held_shf_swo; else NEXT=rl_dec_ds; fi
echo "- $(ts) GPUs 4-7 (logs/next_after_rl_cpl_s43.sh): rl_mate_held_shf_sw O1+O2 swap best ${SW:-0}/100 -> $NEXT" >> $RL/PROGRESS.md
if [ $NEXT = rl_mate_held_shf_swo ]; then
  bash $RL/scripts/chain_v7.sh rl_mate_held_shf_swo "4 5 6 7" "v7: swap-only groups only" >> $RL/logs/chain_v7_rl_mate_held_shf_swo.log 2>&1
else
  bash $RL/scripts/train_eval.sh rl_dec_ds run - "4 5 6 7" >> $RL/logs/train_eval_rl_dec_ds.log 2>&1
fi
