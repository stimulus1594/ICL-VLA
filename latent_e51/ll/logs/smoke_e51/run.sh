#!/bin/bash
# One-off GPU smoke test before tag e51_m1 (not a cell): 3 runs of 2 init states with the e51 settings into
# outputs/smoke_e51/{A,B,C}: A = l1_bowl_plate K 2 (GPU 0), B = TS2 theta 24 B0 K 3 (GPU 1), C = TO2 theta 24
# compensated K 2 (GPU 2).
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
S=$LL_ROOT/outputs/smoke_e51
CK=$CF_ROOT/outputs/checkpoints/b0/run/29999
COMMON=(--save_states 1 --policy contextflow --config b0 --checkpoint $CK --exclude "" --num_trials 2 --init_offset 0 --seed 7 --replan_steps 5)
cd $LL_ROOT/code_cf
run() { g=$1; name=$2; shift 2; echo "$(date -u '+%F %T') start $name GPU $g: $*"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g python -m multi_attempt "$@" --out_dir $S/$name > $LL_ROOT/logs/smoke_e51/$name.log 2>&1
  echo "$(date -u '+%F %T') end $name exit $?"; }
run 0 A --l1_group bowl --l1_instruction plate --l1_judge instructed --attempts 2 "${COMMON[@]}" --suite libero_goal --task_ids 1 &
run 1 B --theta 24 --attempts 3 "${COMMON[@]}" --suite libero_spatial --task_ids 4 &
run 2 C --theta 24 --compensate 1 --attempts 2 "${COMMON[@]}" --suite libero_object --task_ids 4 &
wait
echo "$(date -u '+%F %T') all done"
