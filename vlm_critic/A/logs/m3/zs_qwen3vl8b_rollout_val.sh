#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
cd $VA_ROOT/code
python scripts/run_vlm.py --method zs_qwen3vl8b --queries rollout_val_done rollout_val_sub --gpus 0,1,2,3,4,5,6,7 --gpu_mem 0.8
echo "exit $?"
