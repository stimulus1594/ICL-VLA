#!/bin/bash
# One recorded closed-loop evaluation cell of vlm_critic A (GOAL.md 3.2). Copied from pi0_check/B/scripts/eval_cell.sh
# (not called, not sourced); changes: vlm_critic/A/env.sh, python -m vcrec.record_eval (layout_eval --perturb none plus
# the per-frame recorder), --video 0, results / logs / records under vlm_critic/A, the model code is the clone
# vlm_critic/A/clones/pb_code (pi0_check/B/code at tag pc_b_m1). Same protocol: --perturb none (texture colour fix of
# layout_m1), 50 trials, init states 0-49, seed 7, replan 5, --exclude "", 0.18 of the GPU memory,
# MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES, --instruction true|butter|empty.
# Models (checkpoints read only):
#   b0           --config b0     --checkpoint contextflow_pi05/outputs/checkpoints/b0/run/<STEP>
#   b36 / b32    --config pc_b36 / pc_b32 --checkpoint pi0_check/B/outputs/checkpoints/<config>/run/<STEP>
# Result: OUT_ROOT/<model>/<STEP>/<INSTR>/<SUITE>/task_XX.json, task_XX.layout.json, task_XX.rec.json and the trial
# records task_XX/init_YY.npz (OUT_ROOT default vlm_critic/A/data/rollouts); log LOG_DIR/<model>_<STEP>_<INSTR>_<SUITE>_XX.log
# usage: eval_cell.sh MODEL STEP INSTR SUITE TASK_ID GPU [NUM_TRIALS] [OUT_ROOT] [LOG_DIR]
M=$1; STEP=$2; INSTR=$3; SUITE=$4; TID=$5; G=$6; N=${7:-50}
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
# the code of this script's repository (a frozen clone at a tag while the rollouts run), not the working tree
export VC_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${8:-$VA/data/rollouts}; LD=${9:-$VA/logs/rollouts}
source $VC_CODE/env.sh
case $M in
  b0) A=(--policy contextflow --config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b0/run/$STEP) ;;
  b36|b32) A=(--policy contextflow --config pc_$M --checkpoint $PB_RO/outputs/checkpoints/pc_$M/run/$STEP) ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
case $INSTR in true|butter|empty) ;; *) echo "unknown instruction condition $INSTR" >&2; exit 2 ;; esac
O=$OUT/$M/$STEP/$INSTR/$SUITE
LOG=$LD/${M}_${STEP}_${INSTR}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $VA/clones/pb_code
echo "$(date -u '+%F %T') $(hostname) start $M $STEP $INSTR $SUITE $TID on GPU $G, layout_eval $(git -C $VA/clones/layout_lib describe --tags --always --dirty), code $(git -C $VA/clones/pb_code describe --tags --always --dirty), vc $(git -C $VC_CODE describe --tags --always --dirty) ($VC_CODE), checkpoint ${A[5]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m vcrec.record_eval \
  --rec_model $M --rec_step $STEP --perturb none "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N \
  --init_offset 0 --seed 7 --replan_steps 5 --instruction $INSTR --video 0 --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
