#!/usr/bin/env bash
# after the M3 training chain (pid $1): chosen checkpoints -> models/, throughput, fraction, val runs of both RL models
while kill -0 $1 2>/dev/null; do sleep 30; done
cd /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B
bash code/scripts/finalize_rl.sh rl_base >> logs/m3/finalize_rl_base.log 2>&1
bash code/scripts/finalize_rl.sh rl_sft >> logs/m3/finalize_rl_sft.log 2>&1
echo "$(date -u '+%F %T') finalize done"
