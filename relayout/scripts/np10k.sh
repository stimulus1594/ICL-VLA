#!/bin/bash
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
while [ ! -d $RL/outputs/checkpoints/rl_app/run/10000/params ]; do sleep 60; done
sleep 120
echo "$(date -u '+%F %T') 10000 checkpoint present; running np cells"
CELLS="rl_app_np_10000:none:libero_object:7 rl_app_np_10000:none:libero_object:5 rl_app_np_10000:none:libero_spatial:3 rl_app_np_10000:none:libero_spatial:8 rl_app_np_10000:swap:libero_object:7 rl_app_np_10000:swap:libero_object:5" GPUS="0 1 2 3" PER_GPU=1 bash $RL/scripts/run_cells.sh
echo "$(date -u '+%F %T') np cells done"
