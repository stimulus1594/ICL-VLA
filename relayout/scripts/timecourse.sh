#!/bin/bash
# Time course of matching during training (PROGRESS.md 2026-12-05 13:25): for each STEP, wait for checkpoint
# MODEL/run/STEP, then evaluate with an empty instruction the swaps of O1 and O2 (layout cells) and of N1-N3 (R9 cells,
# outputs/eval_novel), and O1 / O2 unperturbed, one process per GPU; append the first grasps to PROGRESS.md.
# Needs a config that keeps the checkpoints (rl_mate_rtx_shf: keep_period 2000) and model names MODEL_np_<step> in
# scripts/eval_cell.sh.
# usage: timecourse.sh MODEL "STEPS" "GPUS"
# start: setsid nohup bash $RL/scripts/timecourse.sh rl_mate_rtx_shf "4000 8000 12000 16000" "0 1 2 3" \
#          >> $RL/logs/timecourse_rl_mate_rtx_shf.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; STEPS=$2; G=$3
ts() { date -u '+%F %T'; }
for S in $STEPS; do
  CK=$RL/outputs/checkpoints/$M/run/$S
  echo "$(ts) waiting for $CK"
  while [ ! -d $CK/params ]; do sleep 120; done
  sleep 150
  N_=${M}_np_$S
  CELLS="$N_:swap:libero_object:7 $N_:swap:libero_object:5 $N_:none:libero_object:7 $N_:none:libero_object:5" \
    GPUS="$G" PER_GPU=1 bash $RL/scripts/run_cells.sh
  rc=$?
  CELLS="$N_:swap:libero_novel:1 $N_:swap:libero_novel:2 $N_:swap:libero_novel:3" GPUS="$G" PER_GPU=1 N=50 \
    OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
  rc1=$?
  source $RL/env.sh
  (
    cd $RL/code
    {
      echo
      echo "## $(ts) $M step $S: swaps of O1, O2, N1-N3 and O1 / O2 unperturbed, without instruction (auto: scripts/timecourse.sh, $(hostname))"
      echo "- checkpoint $CK; layout cells exit $rc, R9 cells exit $rc1"
      python -m relayout.grasps --models $N_ --tasks O1,O2,N1,N2,N3 --perturbs none,swap 2>/dev/null | sed 's/^/- /'
    } >> $RL/PROGRESS.md
  )
done
echo "$(ts) done"
