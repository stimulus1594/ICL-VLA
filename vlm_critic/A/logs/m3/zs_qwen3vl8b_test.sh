#!/bin/bash
# zs_qwen3vl8b (answer mode, f = 1): every test query file, once
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
cd $VA_ROOT/code
python scripts/run_vlm.py --method zs_qwen3vl8b --queries demo_gx_test_unseen_done demo_gx_test_unseen_sub rollout_test_unseen_done rollout_test_unseen_sub branch_test_unseen_done demo_gx_test_seen_done demo_gx_test_seen_sub rollout_test_seen_done rollout_test_seen_sub branch_test_seen_done --gpus 0,1,2,3,4,5,6,7 --gpu_mem 0.8
echo "exit $?"
