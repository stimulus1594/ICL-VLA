#!/usr/bin/env bash
# M3: after the M2 evals (pid $1): rl_base from the base model, then rl_sft from the merged sft_s
while kill -0 $1 2>/dev/null; do sleep 30; done
cd /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B
bash code/scripts/run_rl.sh rl_base >> logs/m3/rl_base.log 2>&1
test -f models/sft_s/SHA256SUMS && bash code/scripts/run_rl.sh rl_sft /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/models/sft_s >> logs/m3/rl_sft.log 2>&1
echo "$(date -u '+%F %T') M3 training done"
