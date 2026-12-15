#!/bin/bash
# Offline fit of the Object training tasks' group pairs (relayout.pairfit; PROGRESS.md 2026-12-04) for several models, on
# the groups of rl_mate_held_shf (identity groups data/relayout_mate_held_v1, shuffled-scene groups data/relayout_shuffle_v1),
# with the task's instruction on the shuffled-scene targets (as in training) and with an empty one.
# usage: GPU=4 pairfit_runs.sh "NAME:CONFIG:CHECKPOINT ..."     results outputs/report/pairfit/<NAME>[_np].json
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 CUDA_VISIBLE_DEVICES=${GPU:-4}
mkdir -p $RL/outputs/report/pairfit
ts() { date -u '+%F %T'; }
for spec in $1; do
  IFS=: read -r NAME CFG CK <<< "$spec"
  for SP in task empty; do
    OUTF=$RL/outputs/report/pairfit/${NAME}$([ $SP = empty ] && echo _np).json
    [ -f $OUTF ] && { echo "$(ts) $OUTF exists"; continue; }
    echo "$(ts) $NAME ($CFG, $CK) shuffled_prompt=$SP"
    python -m relayout.pairfit --config $CFG --checkpoint $CK --out $OUTF --shuffled_prompt $SP \
      --app_dir $RL/data/relayout_mate_held_v1 --shf_dir $RL/data/relayout_shuffle_v1 2>&1 | grep -E "^(identity|shuffled)\|" 
  done
done
echo "$(ts) done"
