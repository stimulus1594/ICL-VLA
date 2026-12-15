#!/bin/bash
# GPUs 0-3 after rl_mate_held_shf has been trained and evaluated (scripts/train_eval.sh NEXT). Revised 2026-12-03 09:45
# (the 01:00 version is .v1): if rl_mate_held_shf transfers (held-out Object tasks O1+O2 unperturbed >= 25/100, or the
# novel-object tasks N1-N3 unperturbed >= 60/150, with or without instruction), its second training seed (43) comes
# first (train_eval.sh rl_mate_held_shf s43 43, with the probe afterwards); then rl_shape's final evaluation and
# logs/after_shape_next.sh (the R9 / R8 cells of the earlier models, B1, re-test, rl_dec seed 43) as before.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
source $RL/env.sh
cd $RL/code
DEC=$(python - <<'PY'
import sys
sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/relayout/code")
from relayout import grasps
o = max(sum((grasps.cell(m, "none", k) or {"success": 0})["success"] for k in ("O1", "O2")) for m in ("rl_mate_held_shf", "rl_mate_held_shf_np"))
n = max(sum((grasps.cell(m, "none", k) or {"success": 0})["success"] for k in ("N1", "N2", "N3")) for m in ("rl_mate_held_shf", "rl_mate_held_shf_np"))
print(1 if (o >= 25 or n >= 60) else 0, o, n)
PY
)
echo "$(ts) rl_mate_held_shf: O1+O2 best ${DEC#* } -> seed 43 first = ${DEC%% *}"
echo "- $(ts) decision on GPUs 0-3 (logs/rl_shape_eval_later.sh): rl_mate_held_shf O1+O2 / N1-N3 unperturbed best $(echo ${DEC#* } | tr ' ' '/') -> $([ "${DEC%% *}" = 1 ] && echo 'its seed 43 next' || echo 'rl_shape evaluation next')" >> $RL/PROGRESS.md
if [ "${DEC%% *}" = 1 ]; then
  M=rl_mate_held_shf_s43
  AFTER_LOG=$RL/logs/train_eval_$M.log AFTER_PAT="$M evaluated" PER_GPU=1 setsid nohup bash $RL/scripts/probe_cells.sh "${M}_np" "0 1 2 3" \
    $RL/outputs/checkpoints/rl_mate_held_shf/s43/19999 "probe: rl_mate_held_shf seed 43 (scene-versus-demonstration)" >> $RL/logs/probe_$M.log 2>&1 < /dev/null &
  bash $RL/scripts/train_eval.sh rl_mate_held_shf s43 43 "0 1 2 3" >> $RL/logs/train_eval_$M.log 2>&1
fi
cells22() { M=$1; C=""; for P in none shift10 shift5; do for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C $M:$P:$T"; done; [ $P = shift10 ] && C="$C $M:swap:libero_object:7 $M:swap:libero_object:5"; done; for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C $M:$P:$T"; done; done; echo $C; }
echo "$(ts) $(hostname) rl_shape evaluation"
CELLS="$(cells22 rl_shape_np) $(cells22 rl_shape)" GPUS="0 1 2 3" PER_GPU=4 bash $RL/scripts/run_cells.sh
CELLS="$(bash $RL/scripts/novel_cells.sh rl_shape_np rl_shape)" GPUS="0 1 2 3" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel \
  LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
CELLS="$(bash $RL/scripts/l90_cells.sh rl_shape_np)" GPUS="0 1 2 3" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 \
  LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
bash $RL/scripts/reports_r8r9.sh "rl_shape evaluated: layout cells with and without instruction, R9, R8 (auto: logs/rl_shape_eval_later.sh, $(hostname))"
echo "$(ts) rl_shape evaluated"
bash $RL/logs/after_shape_next.sh
