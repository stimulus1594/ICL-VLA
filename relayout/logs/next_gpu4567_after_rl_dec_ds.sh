#!/bin/bash
# GPUs 4-7 after the rl_dec_ds evaluation (PROGRESS.md 2026-12-05 13:10). Waits for "rl_dec_ds evaluated" in
# logs/train_eval_rl_dec_ds.log and for the 10k checks of v10 (rl_mate_rtx_shf, GPUs 0-3: layout and R9 logs end with
# "done"), then chooses by v10's held-out swaps at 10k (v9 at 10k: O1+O2 33 / 26 of 100 with / without instruction,
# N1-N3 1 of 150 without):
#   N1-N3 swap without instruction >= 15/150, or O1+O2 swap (with or without instruction) >= 45/100
#     -> v10 seed 43 (scripts/train_eval.sh rl_mate_rtx_shf s43 43, with its probe);
#   otherwise -> rl_mate_rtx_shf_ds (the v10 data with CF*+DS's separate trainable demonstration SigLIP: whether the
#     demonstration's encoding limits matching on looks no pair showed), with the 10k checks of scripts/chain_v7.sh.
# start: setsid nohup bash $RL/logs/next_gpu4567_after_rl_dec_ds.sh >> $RL/logs/next_gpu4567_after_rl_dec_ds.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
echo "$(ts) waiting for the rl_dec_ds evaluation"
until grep -q "rl_dec_ds evaluated" $RL/logs/train_eval_rl_dec_ds.log 2>/dev/null; do sleep 120; done
echo "$(ts) waiting for the v10 10k checks"
DONE='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8} done$'  # the last line of mid_check.sh / mid_r9.sh
until tail -1 $RL/logs/mid_rl_mate_rtx_shf_10000.log 2>/dev/null | grep -qE "$DONE" && \
      tail -1 $RL/logs/mid_rl_mate_rtx_shf_r9_10000.log 2>/dev/null | grep -qE "$DONE"; do sleep 120; done
source $RL/env.sh
cd $RL/code
read HELD NOV <<< "$(python - <<PY
import json
from relayout import grasps
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
held = max([t[k]["success"] for k in ("rl_mate_rtx_shf_10000|held|swap", "rl_mate_rtx_shf_np_10000|held|swap") if k in t] or [0])
nov = 0
for k in ("N1", "N2", "N3"):
    c = grasps.cell("rl_mate_rtx_shf_np_10000", "swap", k)
    nov += 0 if c is None else c["success"]
print(held, nov)
PY
)"
if [ "${NOV:-0}" -ge 15 ] || [ "${HELD:-0}" -ge 45 ]; then CHOICE=rl_mate_rtx_shf_s43; else CHOICE=rl_mate_rtx_shf_ds; fi
echo "- $(ts) GPUs 4-7 (logs/next_gpu4567_after_rl_dec_ds.sh): v10 at 10k: O1+O2 swap best $HELD/100, N1-N3 swap without instruction $NOV/150 -> $CHOICE" >> $RL/PROGRESS.md
echo "$(ts) choice $CHOICE (held $HELD, novel $NOV)"
if [ $CHOICE = rl_mate_rtx_shf_s43 ]; then
  AFTER_LOG=$RL/logs/train_eval_rl_mate_rtx_shf_s43.log AFTER_PAT="rl_mate_rtx_shf_s43 evaluated" PER_GPU=1 setsid nohup \
    bash $RL/scripts/probe_cells.sh "rl_mate_rtx_shf_s43_np" "4 5 6 7" $RL/outputs/checkpoints/rl_mate_rtx_shf/s43/19999 \
    "probe: rl_mate_rtx_shf seed 43 (scene-versus-demonstration)" >> $RL/logs/probe_rl_mate_rtx_shf_s43.log 2>&1 < /dev/null &
  bash $RL/scripts/train_eval.sh rl_mate_rtx_shf s43 43 "4 5 6 7" >> $RL/logs/train_eval_rl_mate_rtx_shf_s43.log 2>&1
else
  bash $RL/scripts/chain_v7.sh rl_mate_rtx_shf_ds "4 5 6 7" "v10 data with a separate demonstration SigLIP" \
    >> $RL/logs/chain_v7_rl_mate_rtx_shf_ds.log 2>&1
fi
echo "$(ts) done"
