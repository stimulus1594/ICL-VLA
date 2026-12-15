#!/bin/bash
# rl_same: rl_app's recipe with same-shape groups (relayout v4, data/relayout_same_v1; PLAN.md section 8.1), cf_a2 recipe,
# 20k steps, 4 GPUs (GPUS, default 4,5,6,7); rerun to resume. Waits for the v4 data (all 8 Object summaries).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
for t in 120 121 122 123 124 126 127 129; do
  while [ ! -f $RL/data/relayout_same_v1/task_$t/summary.json ]; do sleep 60; done
done
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6,7} setsid nohup python -m contextflow.train --config rl_same --exp_name run --fsdp_devices 4 --resume >> $RL/logs/train_rl_same.log 2>&1 < /dev/null &
echo $! > $RL/logs/train_rl_same.pid
