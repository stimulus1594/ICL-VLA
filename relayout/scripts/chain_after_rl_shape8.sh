#!/bin/bash
# GPUs 4-7 after the rl_shape8 training: its layout cells with and without instruction (22 + 22, 50 trials), R9 cells
# (rl_shape8, rl_shape8_np; 50 trials), R8 cells (rl_shape8_np; 20 trials), the reports, then the next launch script.
# usage: chain_after_rl_shape8.sh NEXT_LAUNCH_SCRIPT
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
NEXT=$1
CK=$RL/outputs/checkpoints/rl_shape8/run/19999
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for $CK"
while [ ! -d $CK/params ]; do sleep 120; done
pid=$(cat $RL/logs/train_rl_shape8.pid)
while kill -0 $pid 2>/dev/null; do sleep 60; done
sleep 60
cells22() { M=$1; C=""; for P in none shift10 shift5; do for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C $M:$P:$T"; done; [ $P = shift10 ] && C="$C $M:swap:libero_object:7 $M:swap:libero_object:5"; done; for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C $M:$P:$T"; done; done; echo $C; }
CELLS="$(cells22 rl_shape8_np) $(cells22 rl_shape8)" GPUS="4 5 6 7" PER_GPU=4 bash $RL/scripts/run_cells.sh
CELLS="$(bash $RL/scripts/novel_cells.sh rl_shape8_np rl_shape8)" GPUS="4 5 6 7" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel \
  LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
CELLS="$(bash $RL/scripts/l90_cells.sh rl_shape8_np)" GPUS="4 5 6 7" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 \
  LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
bash $RL/scripts/reports_r8r9.sh "rl_shape8 evaluated: layout cells with and without instruction, R9, R8 (auto: scripts/chain_after_rl_shape8.sh, $(hostname))"
echo "$(ts) rl_shape8 evaluated"
if [ -n "$NEXT" ]; then echo "$(ts) $(hostname) starting $NEXT"; bash $NEXT; fi
