#!/bin/bash
# rl_shape8: second-round variant of rl_app (PLAN.md section 8), cf_a2 recipe, 20k steps, 4 GPUs (GPUS, default 0,1,2,3); rerun to resume.
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6,7} setsid nohup python -m contextflow.train --config rl_shape8 --exp_name run --fsdp_devices 4 --resume >> /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_shape8.log 2>&1 < /dev/null &
echo $! > /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_shape8.pid
