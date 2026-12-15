#!/usr/bin/env bash
# M4: every model once on every test query file
cd /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B
M=models
for spec in "sft_demo answer" "sft_x answer" "sft_s answer" "rl_base reason" "rl_sft reason"; do
  set -- $spec
  bash code/scripts/run_tests.sh $1 $M/$1 $2 >> logs/m4/tests_$1.log 2>&1
done
echo "$(date -u '+%F %T') all tests done"
