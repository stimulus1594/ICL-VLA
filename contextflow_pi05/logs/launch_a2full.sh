#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
cd $CF_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
CUDA_VISIBLE_DEVICES=4,5,6,7 setsid nohup python -m contextflow.train --config cf_a2_full --exp_name run --fsdp_devices 4 > ../logs/train_cf_a2_full.log 2>&1 &
echo $! > ../logs/train_cf_a2_full.pid
