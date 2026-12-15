#!/bin/bash
# R9 (novel objects) cells of an intermediate checkpoint: wait for MODEL/run/STEP, evaluate the given libero_novel cells
# (50 trials, outputs/eval_novel), append the per-cell first grasps to PROGRESS.md.
# usage: mid_r9.sh MODEL STEP "GPUS" "CELLS" TITLE
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; STEP=$2; GPUS_=$3; CELLS_=$4; TITLE=$5
CK=$RL/outputs/checkpoints/$M/run/$STEP
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for $CK"
while [ ! -d $CK/params ]; do sleep 120; done
sleep 150
CELLS="$CELLS_" GPUS="$GPUS_" PER_GPU=${PER_GPU:-1} N=50 OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
rc=$?
EXTRA=$(for c in $CELLS_; do echo ${c%%:*}; done | sort -u | paste -sd, -)
source $RL/env.sh
cd $RL/code
{
  echo
  echo "## $(ts) $TITLE (auto: logs/mid_r9.sh, $(hostname))"
  echo "- checkpoint $CK; $(echo $CELLS_ | wc -w) R9 cells, run_cells exit $rc"
  python -m relayout.grasps --models $EXTRA --tasks N1,N2,N3 --perturbs none,shift10,swap 2>/dev/null | sed 's/^/- /'
} >> $RL/PROGRESS.md
echo "$(ts) done"
