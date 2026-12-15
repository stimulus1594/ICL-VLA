#!/bin/bash
# M3 speed test, second pair: R / K (200 steps, 4 GPUs each) after B / G released their GPUs.
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
while kill -0 $(cat $PSR/logs/train/psr_b_speed200.pid) 2>/dev/null || kill -0 $(cat $PSR/logs/train/psr_g_speed200.pid) 2>/dev/null; do sleep 10; done
echo "$(date -u '+%F %T') B / G done, starting R / K"
bash $PSR/scripts/train.sh psr_r speed200 42 "0 1 2 3" --num_train_steps 200 --save_interval 1000 --overwrite &
bash $PSR/scripts/train.sh psr_k speed200 42 "4 5 6 7" --num_train_steps 200 --save_interval 1000 --overwrite &
wait
echo "$(date -u '+%F %T') R / K done"
