#!/usr/bin/env bash
# Train one GRPO model on 8 GPUs (GOAL.md 5.4): run_grpo.sh <name> <prompt file> [extra grpo.py args]
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
name=$1; data=$2; shift 2
export OMP_NUM_THREADS=8
echo "$(date -u '+%F %T') start $name $data $*"
torchrun --nproc_per_node 8 --master_port ${MASTER_PORT:-29540} $VB_ROOT/code/scripts/grpo.py --name "$name" --data "$data" "$@"
echo "$(date -u '+%F %T') exit $? $name"
