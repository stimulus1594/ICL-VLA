#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/env.sh
cd $VA_ROOT/code
CUDA_VISIBLE_DEVICES=0 python scripts/critic_rollout.py score
echo "exit score $?"
CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 python scripts/critic_rollout.py render_check
echo "exit render_check $?"
