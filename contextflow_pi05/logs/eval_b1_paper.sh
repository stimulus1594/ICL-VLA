#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
export PYTHONPATH=$PYTHONPATH:$ZW_ROOT/embodied_icl
CK=$CF_ROOT/outputs/checkpoints/b1_paper; O=$CF_ROOT/outputs/eval/b1_paper
cd $CF_ROOT/code
run() { gpu=$1; mod=$2; n=$3; suite=$4; tid=$5
  CUDA_VISIBLE_DEVICES=$gpu python -m $mod --policy contextflow --config b0 --checkpoint $CK/$n/99 --suite $suite --task_ids $tid \
    --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --out_dir $O/$suite > $CF_ROOT/logs/eval_b1_paper_$n.log 2>&1; }
run 0 libero_icl.eval_libero S1 libero_spatial 3 &
run 1 libero_icl.eval_libero S2 libero_spatial 8 &
run 7 eicl.cf_colorspace_eval O1 libero_object 7 &
wait
