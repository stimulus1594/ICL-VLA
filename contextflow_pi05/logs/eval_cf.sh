#!/bin/bash
# usage: eval_cf.sh CONFIG STEP DEMO(task|none) GPU_S1 GPU_S2 GPU_O1 GPU_O2
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
export PYTHONPATH=$PYTHONPATH:$ZW_ROOT/embodied_icl
cd $CF_ROOT/code
C=$1; S=$2; D=$3
CK=$CF_ROOT/outputs/checkpoints/$C/run/$S; O=$CF_ROOT/outputs/eval/${C}_$S/$D
run() { gpu=$1; mod=$2; suite=$3; tid=$4
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$gpu python -m $mod --policy contextflow --config $C --checkpoint $CK --suite $suite --task_ids $tid \
    --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --demo $D --no_prompt 0 --out_dir $O/$suite > $CF_ROOT/logs/eval_${C}_${S}_${D}_${suite}_$tid.log 2>&1; }
run $4 libero_icl.eval_libero libero_spatial 3 &
run $5 libero_icl.eval_libero libero_spatial 8 &
run $6 eicl.cf_colorspace_eval libero_object 7 &
run $7 eicl.cf_colorspace_eval libero_object 5 &
wait
