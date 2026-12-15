#!/bin/bash
# Scene-versus-demonstration probe (relayout.probe): training task 9's scene (orange juice) with task 8's demonstration
# (chocolate pudding), and task 4's scene (ketchup) with task 1's demonstration (cream cheese); no instruction (use _np
# model names), 50 trials, outputs/eval_probe/from<k>. Optionally waits for a checkpoint directory first.
# usage: probe_cells.sh "MODELS" "GPUS" [CHECKPOINT_DIR_TO_WAIT_FOR] [TITLE]
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
MODELS_=$1; GPUS_=$2; WAIT=$3; TITLE=${4:-probe}
ts() { date -u '+%F %T'; }
if [ -n "$WAIT" ]; then
  echo "$(ts) $(hostname) waiting for $WAIT"
  while [ ! -d $WAIT/params ]; do sleep 120; done
  sleep 180
fi
# AFTER_LOG=<file> [AFTER_PAT=<regex>, default " done$"]: also wait until that log has a matching line (e.g. a mid
# check on the same GPUs has finished)
if [ -n "$AFTER_LOG" ]; then
  echo "$(ts) waiting for $AFTER_LOG to match ${AFTER_PAT:- done\$}"
  while ! grep -qE "${AFTER_PAT:- done$}" $AFTER_LOG 2>/dev/null; do sleep 60; done
fi
for pr in "8:9" "1:4"; do
  D=${pr%%:*}; S=${pr##*:}
  C=""; for m in $MODELS_; do C="$C $m:none:libero_object:$S"; done
  DEMO_FROM=libero_object:$D CELLS="$C" GPUS="$GPUS_" PER_GPU=${PER_GPU:-1} N=50 OUT=$RL/outputs/eval_probe/from$D \
    LD=$RL/logs/eval_probe bash $RL/scripts/run_cells.sh
done
source $RL/env.sh
cd $RL/code
{
  echo
  echo "## $(ts) $TITLE (auto: scripts/probe_cells.sh, $(hostname))"
  python -m relayout.probe --models $(echo $MODELS_ | tr ' ' ',') 2>/dev/null | sed 's/^/- /'
} >> $RL/PROGRESS.md
echo "$(ts) done"
