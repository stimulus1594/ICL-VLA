#!/bin/bash
# GPUs 0-3 (replaces chain_gpu0123_v3.sh, 2026-12-03 05:00, PROGRESS.md 04:20 / 04:50): on the held-out Object tasks every
# decoupled variant does the task of the most similar training scene (O1 -> cream cheese, O2 -> butter), whatever the
# identity randomisation; so the run right after rl_shape is rl_mate_shf (spot-mate groups 0.4 + shuffled-scene groups for
# every other Object-task target), with a 10k check (O1/O2 with and without instruction, R9 without), then rl_shape's
# evaluation and the earlier models' R9 / R8 cells (logs/rl_shape_eval_later.sh -> logs/after_shape_next.sh).
# rl_mate (spot-mate groups without shuffled scenes) moves to a later slot.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
CK=$RL/outputs/checkpoints/rl_shape/run/19999
echo "$(ts) $(hostname) waiting for $CK and the exit of the rl_shape training"
while [ ! -d $CK/params ]; do sleep 120; done
pid=$(cat $RL/logs/train_rl_shape.pid)
while kill -0 $pid 2>/dev/null; do sleep 60; done
for t in 120 121 122 123 124 126 127 129; do
  while [ ! -f $RL/data/relayout_shuffle_v1/task_$t/summary.json ]; do sleep 60; done
done
sleep 60
C="rl_mate_shf_np_10000:none:libero_object:7 rl_mate_shf_np_10000:none:libero_object:5 rl_mate_shf_10000:none:libero_object:7 rl_mate_shf_10000:none:libero_object:5"
PER_GPU=1 setsid nohup bash $RL/scripts/mid_check.sh rl_mate_shf 10000 "0 1 2 3" "$C" "rl_mate_shf (spot-mate groups + shuffled scenes) 10k check: O1/O2 with and without instruction" >> $RL/logs/mid_rl_mate_shf_10000.log 2>&1 < /dev/null &
C9="rl_mate_shf_np_10000:none:libero_novel:1 rl_mate_shf_np_10000:none:libero_novel:2 rl_mate_shf_np_10000:none:libero_novel:3"
PER_GPU=1 setsid nohup bash $RL/logs/mid_r9.sh rl_mate_shf 10000 "0 1 2 3" "$C9" "rl_mate_shf 10k check on R9 (novel objects), without instruction" >> $RL/logs/mid_rl_mate_shf_r9_10000.log 2>&1 < /dev/null &
echo "$(ts) starting rl_mate_shf on GPUs 0-3"
bash $RL/scripts/train_eval.sh rl_mate_shf run - "0 1 2 3" $RL/logs/rl_shape_eval_later.sh >> $RL/logs/train_eval_rl_mate_shf.log 2>&1
