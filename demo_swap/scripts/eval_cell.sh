#!/bin/bash
# One closed-loop evaluation cell of demo_swap (GOAL.md section 5): same arguments as contextflow_pi05/logs/eval_cf.sh
# (50 trials, init states 0-49, seed 7, replan 5, instruction given, Spatial with the original rendering through
# libero_icl.eval_libero, Object with the texture colour fix through eicl.cf_colorspace_eval, 0.18 of the GPU memory)
# plus MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES and the three demo-part flags of the condition.
# usage: eval_cell.sh MODEL COND SUITE TASK_ID GPU NUM_TRIALS OUT_ROOT LOG_DIR
#   result OUT_ROOT/MODEL/COND/SUITE/task_XX.json, log LOG_DIR/MODEL_COND_SUITE_ID.log (appended)
source /high_perf_store3/users/fuhu/zero-wam/demo_swap/env.sh
export PYTHONDONTWRITEBYTECODE=1
M=$1; C=$2; SUITE=$3; TID=$4; G=$5; N=$6; OUT=$7; LD=$8
case $C in
  all_task) P="task task task" ;;
  img_mm) P="mismatch task task" ;;
  state_mm) P="task mismatch task" ;;
  act_mm) P="task task mismatch" ;;
  state_act_mm) P="task mismatch mismatch" ;;
  all_mm) P="mismatch mismatch mismatch" ;;
  *) echo "unknown condition $C" >&2; exit 2 ;;
esac
read -r PI PS PA <<< "$P"
case $SUITE in
  libero_spatial) MOD=libero_icl.eval_libero ;;
  libero_object) MOD=eicl.cf_colorspace_eval ;;
  *) echo "unknown suite $SUITE" >&2; exit 2 ;;
esac
CK=$CF_ROOT/outputs/checkpoints/$M/run/19999
mkdir -p $LD $OUT/$M/$C/$SUITE
cd $SW_ROOT/code
echo "$(date -u '+%F %T') $(hostname) start $M $C $SUITE $TID on GPU $G, code $(git -C $SW_ROOT/code describe --tags --always --dirty)" \
  >> $LD/${M}_${C}_${SUITE}_$TID.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m $MOD --policy contextflow \
  --config $M --checkpoint $CK --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --demo task --no_prompt 0 --demo_images $PI --demo_state $PS --demo_actions $PA \
  --out_dir $OUT/$M/$C/$SUITE >> $LD/${M}_${C}_${SUITE}_$TID.log 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LD/${M}_${C}_${SUITE}_$TID.log
exit $rc
