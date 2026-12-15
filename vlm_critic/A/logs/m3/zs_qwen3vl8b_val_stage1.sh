#!/bin/bash
# zs_qwen3vl8b (answer mode) on the stage-1 val query files, GPU 7 (the rollouts use GPUs 0-6)
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
cd $VA_ROOT/code
python scripts/run_vlm.py --method zs_qwen3vl8b --queries demo_gx_val_done demo_gx_val_sub branch_val_done --gpus 7
echo "exit $?"
