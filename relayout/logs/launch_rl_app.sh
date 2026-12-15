#!/bin/bash
# rl_app: rl_dec + appearance groups (relayout_app_v1), cf_a2 recipe, 20k steps, 4 GPUs; rerun to resume.
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} setsid nohup python -m contextflow.train --config rl_app --exp_name run --fsdp_devices 4 --resume >> /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_app.log 2>&1 < /dev/null &
echo $! > /high_perf_store3/users/fuhu/zero-wam/relayout/logs/train_rl_app.pid
