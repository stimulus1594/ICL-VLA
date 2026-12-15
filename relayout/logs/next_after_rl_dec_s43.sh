#!/bin/bash
# GPUs 0-3 after the rl_dec seed-43 evaluation (run by the scripts/after_final.sh waiter of rl_dec s43).
# Revised 2026-12-04 13:00 and 19:20 (PROGRESS.md 2026-12-04 19:20; the 2026-12-03 version, which chose among rl_mate /
# rl_same8 / rl_shape_s43 / rl_same_ni, is .v1): by then v9 (rl_mate_nat_shf) has been evaluated (v7 was stopped after its
# 10k check, v8 was not trained; both are still considered if they have final results).
# The one with more held-out swap successes (O1+O2, with or without instruction) gets its second seed if it reaches 15/100
# (rl_mate_held_shf: 2-6); otherwise the separate demonstration encoder is tried (rl_mate_held_shf_sw_ds).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
bash $RL/scripts/reports_r8r9.sh "reports regenerated before the GPU 0-3 decision (auto: logs/next_after_rl_dec_s43.sh, $(hostname))"
source $RL/env.sh
read BEST SW <<< "$(python - <<PY
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
best, b = "none", -1
for cfg in ("rl_mate_nat_shf", "rl_mate_held_shf_sw", "rl_mate_proc_shf"):
    s = max([t[k]["success"] for k in (f"{cfg}|held|swap", f"{cfg}_np|held|swap") if k in t] or [-1])
    if s > b:
        best, b = cfg, s
print(best, b)
PY
)"
if [ "$SW" -ge 15 ]; then CHOICE=${BEST}_s43; else CHOICE=rl_mate_held_shf_sw_ds; fi
echo "- $(ts) decision on GPUs 0-3 (logs/next_after_rl_dec_s43.sh): best held-out swap $BEST $SW/100 -> $CHOICE" >> $RL/PROGRESS.md
if [ $CHOICE = rl_mate_held_shf_sw_ds ]; then
  bash $RL/scripts/chain_v7.sh rl_mate_held_shf_sw_ds "0 1 2 3" "v7 data with a separate demonstration SigLIP" >> $RL/logs/chain_v7_rl_mate_held_shf_sw_ds.log 2>&1
else
  M=${BEST}_s43
  AFTER_LOG=$RL/logs/train_eval_$M.log AFTER_PAT="$M evaluated" PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np" "0 1 2 3" \
    $RL/outputs/checkpoints/$BEST/s43/19999 "probe: $BEST seed 43 (scene-versus-demonstration)" >> $RL/logs/probe_$M.log 2>&1 < /dev/null &
  bash $RL/scripts/train_eval.sh $BEST s43 43 "0 1 2 3" >> $RL/logs/train_eval_$M.log 2>&1
fi
