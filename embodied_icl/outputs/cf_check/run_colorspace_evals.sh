#!/bin/bash
# Colour-fixed LIBERO-Object evaluations (see eicl/cf_colorspace_eval.py). Same protocol as contextflow_pi05's M6.
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh >/dev/null 2>&1
export PYTHONPATH=$PYTHONPATH:$ZW_ROOT/embodied_icl
CK=$CF_ROOT/outputs/checkpoints; O=$ZW_ROOT/embodied_icl/outputs/cf_colorspace; L=$ZW_ROOT/embodied_icl/logs
run() { name=$1; cfg=$2; ck=$3; tasks=$4; shift 4
  python -m eicl.cf_colorspace_eval --policy contextflow --config $cfg --checkpoint $ck --suite libero_object \
    --task_ids $tasks --exclude "" --num_trials 50 --init_offset 0 --seed 7 --replan_steps 5 --out_dir $O/$name/libero_object "$@"; }
mkdir -p $O $L
(run b0 b0 $CK/b0/run/29999 5,7,9) > $L/cf_colorspace_b0.log 2>&1 &
(run cf_a_c1 cf_a $CK/cf_a/run/19999 5,7 --demo task) > $L/cf_colorspace_cf_a.log 2>&1 &
(run cf_b_c1 cf_b $CK/cf_b/run/19999 5,7 --demo task) > $L/cf_colorspace_cf_b.log 2>&1 &
(run b1 b0 $CK/b1/O1/99 7; run b1 b0 $CK/b1/O2/99 5) > $L/cf_colorspace_b1.log 2>&1 &
wait
