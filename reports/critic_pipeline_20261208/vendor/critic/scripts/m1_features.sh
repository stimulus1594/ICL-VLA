#!/bin/bash
# Launch the M1 feature workers in the background: W workers per GPU over the GPUs in $GPUS.
source /high_perf_store3/users/fuhu/zero-wam/critic/env.sh
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
W=${W:-2}
N=$(( ${#GPUS[@]} * W ))
for i in $(seq 0 $((N-1))); do
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 setsid nohup python $CR_ROOT/scripts/m1_features.py \
    --worker $i --num_workers $N >> $CR_ROOT/logs/m1/features_$i.log 2>&1 < /dev/null &
done
echo "launched $N workers"
