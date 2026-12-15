#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
export PYTHONPATH=$PYTHONPATH:$ZW_ROOT/embodied_icl
cd $CF_ROOT/code
CK=$CF_ROOT/outputs/checkpoints/cf_a2_full/run/${STEP:-10000}; O=$CF_ROOT/outputs/eval/cf_a2_full_${STEP:-10000}/c1
run() { gpu=$1; mod=$2; suite=$3; tid=$4
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$gpu python -m $mod --policy contextflow --config cf_a2_full --checkpoint $CK --suite $suite --task_ids $tid \
    --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --demo task --no_prompt 0 --out_dir $O/$suite > $CF_ROOT/logs/eval_a2full_${STEP:-10000}_${suite}_$tid.log 2>&1; }
run 0 libero_icl.eval_libero libero_spatial 3 &
run 1 libero_icl.eval_libero libero_spatial 8 &
run 2 eicl.cf_colorspace_eval libero_object 7 &
run 7 eicl.cf_colorspace_eval libero_object 5 &
wait
