#!/bin/bash
# One closed-loop evaluation cell of pi0_check B (GOAL.md 4.5 / 5): the b0h line of relayout/scripts/eval_cell.sh with
# the model, checkpoint and instruction condition as arguments. python -m layout_eval --perturb none (layout_lib =
# layout_test at tag layout_m1, texture colour fix inside), 50 trials, init states 0-49, seed 7, replan 5, --exclude "",
# 0.18 of the GPU memory, MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES; --instruction true|butter|empty (pi0_check/B/code).
# Models (code: pi0_check/B/code, branch pi0_check):
#   b0           --config b0     --checkpoint contextflow_pi05/outputs/checkpoints/b0/run/<STEP>   (read only)
#   b0h_recheck  the same as b0 (protocol re-check of relayout's b0h cells, GOAL.md 4.5; STEP 29999)
#   b36 / b32    --config pc_b36 / pc_b32 --checkpoint pi0_check/B/outputs/checkpoints/<config>/run/<STEP>
#   b36_speed    --config pc_b36 --checkpoint pi0_check/B/outputs/checkpoints/pc_b36/speed/<STEP> (smoke test only)
# Result: OUT_ROOT/<model>/<STEP>/<INSTR>/<SUITE>/task_XX.json and task_XX.layout.json (OUT_ROOT default
# pi0_check/B/outputs/eval); log LOG_DIR/<model>_<STEP>_<INSTR>_<SUITE>_XX.log (LOG_DIR default pi0_check/B/logs/eval).
# usage: eval_cell.sh MODEL STEP INSTR SUITE TASK_ID GPU [NUM_TRIALS] [OUT_ROOT] [LOG_DIR]
M=$1; STEP=$2; INSTR=$3; SUITE=$4; TID=$5; G=$6; N=${7:-50}
PB=/high_perf_store3/users/fuhu/zero-wam/pi0_check/B
OUT=${8:-$PB/outputs/eval}; LD=${9:-$PB/logs/eval}
source $PB/env.sh
case $M in
  b0|b0h_recheck) A=(--policy contextflow --config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b0/run/$STEP) ;;
  b36|b32) A=(--policy contextflow --config pc_$M --checkpoint $PB/outputs/checkpoints/pc_$M/run/$STEP) ;;
  b36_speed|b32_speed) C=pc_${M%_speed}; A=(--policy contextflow --config $C --checkpoint $PB/outputs/checkpoints/$C/speed/$STEP) ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
case $INSTR in true|butter|empty) ;; *) echo "unknown instruction condition $INSTR" >&2; exit 2 ;; esac
O=$OUT/$M/$STEP/$INSTR/$SUITE
LOG=$LD/${M}_${STEP}_${INSTR}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $PB/code
echo "$(date -u '+%F %T') $(hostname) start $M $STEP $INSTR $SUITE $TID on GPU $G, layout_eval $(git -C $PB/layout_lib describe --tags --always --dirty), code $(git -C $PB/code describe --tags --always --dirty), checkpoint ${A[5]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m layout_eval --perturb none \
  "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --instruction $INSTR --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
