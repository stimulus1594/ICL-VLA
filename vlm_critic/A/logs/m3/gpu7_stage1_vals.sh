#!/bin/bash
# stage-1 val runs on GPU 7 while the rollouts use GPUs 0-6: RoboReward-8B, then Qwen3-VL-8B reasoning mode
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
cd $VA_ROOT/code
python scripts/run_vlm.py --method zs_roboreward --queries demo_gx_val_done branch_val_done --gpus 7
echo "exit roboreward $?"
python scripts/run_vlm.py --method zs_qwen3vl8b_cot --queries demo_gx_val_done demo_gx_val_sub branch_val_done --gpus 7 --fraction 0.5
echo "exit cot $?"
