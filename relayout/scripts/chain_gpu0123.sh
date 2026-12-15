#!/bin/bash
# GPUs 0-3 after rl_app: wait for the end of its final evaluation (logs/after_rl_app.log), run the R9 novel-object cells
# (50 trials, outputs/eval_novel) and the R8 LIBERO-90 cells (20 trials, outputs/eval_l90) of the models available then,
# write both reports, then launch the next training run.
# usage: [NOVEL_MODELS="..."] [L90_MODELS="..."] chain_gpu0123.sh NEXT_LAUNCH_SCRIPT
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
NEXT=$1
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for the rl_app final evaluation"
while ! grep -q "done (run_cells exit" $RL/logs/after_rl_app.log 2>/dev/null; do sleep 120; done
NM=${NOVEL_MODELS:-"b0 cf_a2 cf_a2_np rl_dec rl_dec_np rl_app rl_app_np"}
LM=${L90_MODELS:-"b0 cf_a2 cf_a2_np rl_cpl rl_dec rl_app_np"}
C1="$(bash $RL/scripts/novel_cells.sh $NM)"
C2="$(bash $RL/scripts/l90_cells.sh $LM)"
echo "$(ts) R9 cells: $(echo $C1 | wc -w), R8 cells: $(echo $C2 | wc -w)"
CELLS="$C1" GPUS="0 1 2 3" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
rc1=$?
CELLS="$C2" GPUS="0 1 2 3" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
rc2=$?
bash $RL/scripts/reports_r8r9.sh "R8 (exit $rc2) and R9 (exit $rc1) evaluated (auto: scripts/chain_gpu0123.sh, $(hostname))"
echo "$(ts) R8/R9 done (exit $rc2 / $rc1)"
if [ -n "$NEXT" ]; then echo "$(ts) $(hostname) starting $NEXT"; bash $NEXT; fi
