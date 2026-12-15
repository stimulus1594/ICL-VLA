#!/bin/bash
# GPUs 4-7 after rl_app8: wait for the end of its final evaluation (logs/after_rl_app8.log), run the empty-instruction
# controls of the earlier models on the layout cells (cf_a2_np, rl_dec_np; held-out and training tasks, 50 trials), the
# R9 novel-object cells of rl_app8 (50 trials) and its R8 cells (20 trials), update the reports, then launch the next run.
# usage: [NP_MODELS="..."] chain_gpu4567.sh NEXT_LAUNCH_SCRIPT
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
NEXT=$1
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for the rl_app8 final evaluation"
while ! grep -q "done (run_cells exit" $RL/logs/after_rl_app8.log 2>/dev/null; do sleep 120; done
MODELS=${NP_MODELS:-"cf_a2_np rl_dec_np"}
CELLS=""
for M in $MODELS; do
  for P in none shift10 swap shift5; do
    for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5 libero_object:9 libero_object:4; do
      [ $P = swap ] && [ ${T%%:*} = libero_spatial ] && continue
      CELLS="$CELLS $M:$P:$T"
    done
  done
done
echo "$(ts) empty-instruction cells: $(echo $CELLS | wc -w)"
CELLS="$CELLS" GPUS="4 5 6 7" PER_GPU=4 bash $RL/scripts/run_cells.sh
rc=$?
CELLS="$(bash $RL/scripts/novel_cells.sh rl_app8 rl_app8_np)" GPUS="4 5 6 7" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel \
  LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
rc1=$?
CELLS="$(bash $RL/scripts/l90_cells.sh rl_app8_np)" GPUS="4 5 6 7" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 \
  LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
rc2=$?
bash $RL/scripts/reports_r8r9.sh "empty-instruction controls $MODELS (exit $rc), rl_app8 on R9 (exit $rc1) and R8 (exit $rc2) evaluated (auto: scripts/chain_gpu4567.sh, $(hostname))"
echo "$(ts) controls done (exit $rc / $rc1 / $rc2)"
if [ -n "$NEXT" ]; then echo "$(ts) $(hostname) starting $NEXT"; bash $NEXT; fi
