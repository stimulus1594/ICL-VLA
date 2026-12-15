#!/bin/bash
# One v7 run (PROGRESS.md 2026-12-04 10:50): train CONFIG (exp run) on GPUS with scripts/train_eval.sh (training, then the
# 22 layout cells with and without instruction, R9 with and without, R8 without), with these checks of checkpoint 10000
# on the same GPUs while the training goes on (one process per GPU each):
#   layout (scripts/mid_check.sh): O1 / O2 none and swap with and without instruction, shift10 without;
#   R9 (logs/mid_r9.sh): N1-N3 none and swap without instruction;
#   probe (scripts/probe_cells.sh) after the R9 check; the final probe after the evaluation;
# then NEXT (optional) is run.
# usage: chain_v7.sh CONFIG "GPUS" DESCRIPTION [NEXT]
# start: setsid nohup bash $RL/scripts/chain_v7.sh rl_mate_held_shf_sw "0 1 2 3" "v7: half of the groups swap-only" \
#          >> $RL/logs/chain_v7_rl_mate_held_shf_sw.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; G=$2; DESC=$3; NEXT=$4
ts() { date -u '+%F %T'; }
C=""
for P in none swap; do for T in 7 5; do C="$C ${M}_np_10000:$P:libero_object:$T ${M}_10000:$P:libero_object:$T"; done; done
for T in 7 5; do C="$C ${M}_np_10000:shift10:libero_object:$T"; done
PER_GPU=1 setsid nohup bash $RL/scripts/mid_check.sh $M 10000 "$G" "$C" \
  "$M ($DESC) 10k check: O1/O2 none and swap with and without instruction, shift10 without" \
  >> $RL/logs/mid_${M}_10000.log 2>&1 < /dev/null &
C9=""
for P in none swap; do for T in 1 2 3; do C9="$C9 ${M}_np_10000:$P:libero_novel:$T"; done; done
PER_GPU=1 setsid nohup bash $RL/logs/mid_r9.sh $M 10000 "$G" "$C9" \
  "$M ($DESC) 10k check on R9 (novel objects): none and swap without instruction" \
  >> $RL/logs/mid_${M}_r9_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/mid_${M}_r9_10000.log PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np_10000" "$G" \
  $RL/outputs/checkpoints/$M/run/10000 "probe: $M 10k (scene-versus-demonstration)" \
  >> $RL/logs/probe_${M}_10000.log 2>&1 < /dev/null &
AFTER_LOG=$RL/logs/train_eval_$M.log AFTER_PAT="$M evaluated" PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh \
  "${M}_np" "$G" $RL/outputs/checkpoints/$M/run/19999 "probe: $M final (scene-versus-demonstration)" \
  >> $RL/logs/probe_$M.log 2>&1 < /dev/null &
echo "$(ts) $(hostname) starting $M on GPUs $G"
bash $RL/scripts/train_eval.sh $M run - "$G" >> $RL/logs/train_eval_$M.log 2>&1
echo "$(ts) $M trained and evaluated"
if [ -n "$NEXT" ]; then echo "$(ts) starting $NEXT"; bash $NEXT; fi
echo "$(ts) chain done"
