#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
cd $CF_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup python -m contextflow.train --config cf_a2 --exp_name run --fsdp_devices 4 --resume > ../logs/train_cf_a2.log 2>&1 &
echo $! > ../logs/train_cf_a2.pid
i=4
for n in S1 S2 O1 O2; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup python -m contextflow.train --config b1_paper --exp_name $n --b1_task $n --init_params $CF_ROOT/outputs/checkpoints/b0/run/29999/params --fsdp_devices 1 --resume > ../logs/train_b1_paper_$n.log 2>&1 &
  i=$((i+1))
done
