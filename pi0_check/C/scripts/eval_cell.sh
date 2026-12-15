#!/bin/bash
# One closed-loop evaluation cell of pi0_check C (GOAL_C.md 1.4 / 3.5); copied from pi0_check/B/scripts/eval_cell.sh
# (f091566) with the pi0_check/C paths and models. python -m layout_eval --perturb none (layout_lib = layout_test at tag
# layout_m1, texture colour fix inside), 50 trials, init states 0-49, seed 7, replan 5, --exclude "", 0.18 of the GPU
# memory, MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES; --instruction true|butter|empty.
# Models (code: pi0_check/C/code, branch pi0_check_c):
#   b0_32        --config pc_b0_32 --checkpoint pi0_check/C/outputs/checkpoints/pc_b0_32/run/<STEP>
#   b0h_recheck  --config b0 --checkpoint contextflow_pi05/outputs/checkpoints/b0/run/<STEP> (read only; protocol re-check
#                of relayout's b0h cells, GOAL_C.md 3.5; STEP 29999)
#   b0_32_speed  --config pc_b0_32 --checkpoint pi0_check/C/outputs/checkpoints/pc_b0_32/speed/<STEP> (smoke test only)
# Result: OUT_ROOT/<model>/<STEP>/<INSTR>/<SUITE>/task_XX.json and task_XX.layout.json (OUT_ROOT default
# pi0_check/C/outputs/eval); log LOG_DIR/<model>_<STEP>_<INSTR>_<SUITE>_XX.log (LOG_DIR default pi0_check/C/logs/eval).
# usage: eval_cell.sh MODEL STEP INSTR SUITE TASK_ID GPU [NUM_TRIALS] [OUT_ROOT] [LOG_DIR]
M=$1; STEP=$2; INSTR=$3; SUITE=$4; TID=$5; G=$6; N=${7:-50}
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
OUT=${8:-$PCC/outputs/eval}; LD=${9:-$PCC/logs/eval}
source $PCC/env.sh
case $M in
  b0h_recheck) A=(--policy contextflow --config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b0/run/$STEP) ;;
  b0_32) A=(--policy contextflow --config pc_b0_32 --checkpoint $PCC/outputs/checkpoints/pc_b0_32/run/$STEP) ;;
  b0_32_speed) A=(--policy contextflow --config pc_b0_32 --checkpoint $PCC/outputs/checkpoints/pc_b0_32/speed/$STEP) ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
case $INSTR in true|butter|empty) ;; *) echo "unknown instruction condition $INSTR" >&2; exit 2 ;; esac
O=$OUT/$M/$STEP/$INSTR/$SUITE
LOG=$LD/${M}_${STEP}_${INSTR}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $PCC/code
echo "$(date -u '+%F %T') $(hostname) start $M $STEP $INSTR $SUITE $TID on GPU $G, layout_eval $(git -C $PCC/layout_lib describe --tags --always --dirty), code $(git -C $PCC/code describe --tags --always --dirty), checkpoint ${A[5]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m layout_eval --perturb none \
  "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --instruction $INSTR --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
