#!/bin/bash
# GPUs 4-7 from 2026-12-03 14:40 (PROGRESS.md 14:40), replacing the end of the old chain (chain_gpu4567.sh ->
# launch_rl_cpl_s43.sh -> chain_after_rl_same.sh -> after_rl_same_next.sh -> train_eval.sh rl_mate_held, stopped at
# rl_mate_held's checkpoint 2000): rl_mate_held_shf_sw (v7: half of the identity and shuffled-scene groups swap-only),
# with 10k checks (O1 / O2 with and without instruction; without instruction: R9 N1-N3, O2 / N2 / N3 shift10 and swap,
# O1 shift10, D1 / D2, the probe), its evaluation (train_eval.sh) and the final probe; then rl_mate_held resumes from
# its checkpoint 2000 (the shuffled-scene ablation), then rl_cpl seed 43 (logs/launch_rl_cpl_s43_train.sh).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
M=rl_mate_held_shf_sw
G="4 5 6 7"
C="${M}_np_10000:none:libero_object:7 ${M}_np_10000:none:libero_object:5 ${M}_10000:none:libero_object:7 ${M}_10000:none:libero_object:5"
PER_GPU=1 setsid nohup bash $RL/scripts/mid_check.sh $M 10000 "$G" "$C" "$M (v7: half of the groups swap-only) 10k check: O1/O2 with and without instruction" >> $RL/logs/mid_${M}_10000.log 2>&1 < /dev/null &
C9="${M}_np_10000:none:libero_novel:1 ${M}_np_10000:none:libero_novel:2 ${M}_np_10000:none:libero_novel:3"
PER_GPU=1 setsid nohup bash $RL/logs/mid_r9.sh $M 10000 "$G" "$C9" "$M 10k check on R9 (novel objects), without instruction" >> $RL/logs/mid_${M}_r9_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/mid_${M}_r9_10000.log PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np_10000" "$G" \
  $RL/outputs/checkpoints/$M/run/10000 "probe: $M 10k (scene-versus-demonstration)" >> $RL/logs/probe_${M}_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/train_eval_$M.log AFTER_PAT="$M evaluated" PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np" "$G" \
  $RL/outputs/checkpoints/$M/run/19999 "probe: $M final (scene-versus-demonstration)" >> $RL/logs/probe_$M.log 2>&1 < /dev/null &
setsid nohup bash $RL/logs/v7_shift_checks.sh $M 10000 "$G" >> $RL/logs/v7_shift_${M}_10000.log 2>&1 < /dev/null &
echo "$(ts) $(hostname) starting $M on GPUs $G"
bash $RL/scripts/train_eval.sh $M run - "$G" >> $RL/logs/train_eval_$M.log 2>&1
echo "$(ts) $M done; resuming rl_mate_held"
bash $RL/scripts/train_eval.sh rl_mate_held run - "$G" $RL/logs/launch_rl_cpl_s43_train.sh >> $RL/logs/train_eval_rl_mate_held.log 2>&1
echo "$(ts) chain done"
