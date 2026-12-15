#!/bin/bash
# GPUs 0-3 (replaces chain_gpu0123_v4.sh, 2026-12-03 06:20, PROGRESS.md 06:20): in the two-dimensional model a look that
# is never a target in training is avoided (bank looks without held-out looks on targets, toy/runs/bankpool_*: 0% on the
# unseen tasks), and the v5 spot-mate groups never dress a target in milk's or tomato sauce's texture; so the run on
# GPUs 0-3 is rl_mate_held_shf (lenient spot-mate groups 0.4 + shuffled-scene groups), started right away (rl_mate_shf
# had trained 280 steps and moves to GPUs 4-7). 10k checks: O1/O2 with and without instruction, R9 without, the
# scene-versus-demonstration probe; after training: the evaluation of scripts/train_eval.sh and the probe, then
# rl_shape's evaluation and the earlier models' R9 / R8 cells (logs/rl_shape_eval_later.sh -> logs/after_shape_next.sh).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
M=rl_mate_held_shf
C="${M}_np_10000:none:libero_object:7 ${M}_np_10000:none:libero_object:5 ${M}_10000:none:libero_object:7 ${M}_10000:none:libero_object:5"
PER_GPU=1 setsid nohup bash $RL/scripts/mid_check.sh $M 10000 "0 1 2 3" "$C" "$M (lenient spot-mate groups + shuffled scenes) 10k check: O1/O2 with and without instruction" >> $RL/logs/mid_${M}_10000.log 2>&1 < /dev/null &
C9="${M}_np_10000:none:libero_novel:1 ${M}_np_10000:none:libero_novel:2 ${M}_np_10000:none:libero_novel:3"
PER_GPU=1 setsid nohup bash $RL/logs/mid_r9.sh $M 10000 "0 1 2 3" "$C9" "$M 10k check on R9 (novel objects), without instruction" >> $RL/logs/mid_${M}_r9_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/mid_${M}_r9_10000.log PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np_10000" "0 1 2 3" \
  $RL/outputs/checkpoints/$M/run/10000 "probe: $M 10k (scene-versus-demonstration)" >> $RL/logs/probe_${M}_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/train_eval_$M.log AFTER_PAT="$M evaluated" PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np" "0 1 2 3" \
  $RL/outputs/checkpoints/$M/run/19999 "probe: $M final (scene-versus-demonstration)" >> $RL/logs/probe_$M.log 2>&1 < /dev/null &
echo "$(ts) $(hostname) starting $M on GPUs 0-3"
bash $RL/scripts/train_eval.sh $M run - "0 1 2 3" $RL/logs/rl_shape_eval_later.sh >> $RL/logs/train_eval_$M.log 2>&1
