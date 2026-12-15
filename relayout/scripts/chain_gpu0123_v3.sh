#!/bin/bash
# GPUs 0-3 (replaces chain_gpu0123_v2.sh / chain_after_rl_shape.sh, 2026-12-03 01:00): rl_shape did not transfer at its
# 10k check (O1 1-2/50, O2 0/50, first grasps butter / cream cheese), and in the two-dimensional model groups that share
# the task's own target shape transfer only in some seeds; so the spot-mate groups (rl_mate, relayout v5) train right
# after rl_shape, with a 10k check, and rl_shape's evaluation and the earlier models' R9 / R8 cells follow
# (logs/rl_shape_eval_later.sh -> logs/after_shape_next.sh -> rl_dec seed 43).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
CK=$RL/outputs/checkpoints/rl_shape/run/19999
echo "$(ts) $(hostname) waiting for $CK and the exit of the rl_shape training"
while [ ! -d $CK/params ]; do sleep 120; done
pid=$(cat $RL/logs/train_rl_shape.pid)
while kill -0 $pid 2>/dev/null; do sleep 60; done
for t in 120 121 122 123 124 126 127 129; do
  while [ ! -f $RL/data/relayout_mate_v1/task_$t/summary.json ]; do sleep 60; done
done
sleep 60
C="rl_mate_np_10000:none:libero_object:7 rl_mate_np_10000:none:libero_object:5 rl_mate_10000:none:libero_object:7 rl_mate_10000:none:libero_object:5 rl_mate_np_10000:swap:libero_object:7 rl_mate_np_10000:swap:libero_object:5"
PER_GPU=2 setsid nohup bash $RL/scripts/mid_check.sh rl_mate 10000 "0 1 2 3" "$C" "rl_mate (spot-mate groups) 10k check: O1/O2 with and without instruction, swap without" >> $RL/logs/mid_rl_mate_10000.log 2>&1 < /dev/null &
echo "$(ts) starting rl_mate on GPUs 0-3"
bash $RL/scripts/train_eval.sh rl_mate run - "0 1 2 3" $RL/logs/rl_shape_eval_later.sh >> $RL/logs/train_eval_rl_mate.log 2>&1
