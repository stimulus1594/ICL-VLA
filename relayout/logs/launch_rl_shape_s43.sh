#!/bin/bash
# rl_shape, second training seed (43): same config and data as the seed-42 run; checkpoints outputs/checkpoints/rl_shape/s43; GPUS (default 0,1,2,3); rerun to resume.
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} setsid nohup python -m contextflow.train --config rl_shape --exp_name s43 --seed 43 --fsdp_devices 4 --resume >> /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_shape_s43.log 2>&1 < /dev/null &
echo $! > /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_shape_s43.pid
