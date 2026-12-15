#!/bin/bash
# cf_a2_demo_siglip (CF-A' with a separate demo SigLIP), 20k steps, batch 32, all 8 GPUs; rerun to resume.
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
cd $CF_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 setsid nohup python -m contextflow.train --config cf_a2_demo_siglip --exp_name run --fsdp_devices 8 --resume >> ../logs/train_cf_a2_demo_siglip.log 2>&1 &
echo $! > ../logs/train_cf_a2_demo_siglip.pid
