#!/bin/bash
# GPUs 4-7, 2026-12-03 12:58 (PROGRESS.md 12:58): after the early CF* R8 cells (run_cells.sh pid given as $1) finish, run
# CF*'s R9 cells after the 10 cm shift and the swap (with and without instruction, 50 trials, one process per GPU next
# to the rl_mate_held training) so that the never-seen objects of N1-N3 can be compared between CF* (replay) and
# rl_mate_held_shf; these cells were otherwise scheduled in logs/after_shape_next.sh (they are skipped there once done).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
while kill -0 $1 2>/dev/null; do sleep 60; done
C=""
for P in shift10 swap; do for M in cf_a2_np cf_a2; do for T in 1 2 3; do C="$C $M:$P:libero_novel:$T"; done; done; done
echo "$(ts) CF* R9 cells: $C"
CELLS="$C" GPUS="4 5 6 7" PER_GPU=1 N=50 OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
rc=$?
source $RL/env.sh
cd $RL/code
{
  echo
  echo "## $(ts) CF* R8 (none / shift10 / swap) and R9 (shift10 / swap) cells evaluated early (auto: logs/r9_cf_after_r8.sh, $(hostname))"
  python -m relayout.grasps --models cf_a2_np,cf_a2 --tasks N1,N2,N3 --perturbs none,shift10,swap 2>/dev/null | grep -v '^\[' | sed 's/^/- /'
  python -m relayout.grasps --models cf_a2_np,cf_a2 --tasks L46,L47,L48,L49,L50,L52,L53,L54 --perturbs none 2>/dev/null | grep -v '^\[' | sed 's/^/- /'
  echo "- run_cells exit $rc"
} >> $RL/PROGRESS.md
echo "$(ts) done"
