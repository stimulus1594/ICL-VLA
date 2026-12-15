#!/bin/bash
# Launch the M1 render-pair workers in the background, one texture mode per process.
# GPU 2 of d5f44 renders black EGL frames, so it is skipped.
source /high_perf_store3/users/fuhu/zero-wam/critic/env.sh
export LIBERO_ROOT=$SHARED_ROOT/libero/LIBERO
GPUS=(${GPUS:-0 1 3 4 5 6 7})
N=${N:-14}
for mode in default linear; do
  for i in $(seq 0 $((N-1))); do
    g=${GPUS[$((i % ${#GPUS[@]}))]}
    CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g setsid nohup python $CR_ROOT/scripts/m1_render_pairs.py --mode $mode \
      --worker $i --num_workers $N >> $CR_ROOT/logs/m1/render_pairs_${mode}_$i.log 2>&1 < /dev/null &
  done
done
