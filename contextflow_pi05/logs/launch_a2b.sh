#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
cd $CF_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup python -m contextflow.train --config cf_a2 --exp_name run --fsdp_devices 4 > ../logs/train_cf_a2.log 2>&1 &
echo $! > ../logs/train_cf_a2.pid
