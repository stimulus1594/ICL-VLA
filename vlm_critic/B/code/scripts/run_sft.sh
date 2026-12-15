#!/usr/bin/env bash
# Train one SFT model on 8 GPUs (GOAL.md 5.4): run_sft.sh <name> <train query file> [extra sft.py args]
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
name=$1; data=$2; shift 2
export OMP_NUM_THREADS=8
echo "$(date -u '+%F %T') start $name $data $*"
torchrun --nproc_per_node 8 --master_port ${MASTER_PORT:-29520} $VB_ROOT/code/scripts/sft.py --name "$name" --data "$data" "$@"
echo "$(date -u '+%F %T') exit $? $name"
