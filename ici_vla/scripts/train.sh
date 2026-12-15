#!/usr/bin/env bash
# Train one policy on 8 GPUs (GOAL.md 4.2, 4.4): scripts/train.sh <r1|r2|r3> <steps> <run name> [extra args of iv.train_policy]
# e.g. the speed test: scripts/train.sh r3 1000 speed --stop_after 50
# Output: outputs/policy/<run name>/ (HF checkpoints step_<n>, train_log.jsonl); log: logs/m3/train_<run name>.log
set -uo pipefail
IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla
kind=$1; steps=$2; run=$3; shift 3
source $IV/env.sh
export PATH=$IV/envs/vlm/bin:$PATH
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
mkdir -p $IV/logs/m3
cd $IV
echo "[train.sh] $(date -u) kind=$kind steps=$steps run=$run extra=$* iv=$(git -C $IV describe --tags --always --dirty)" \
  >> $IV/logs/m3/train_$run.log
exec torchrun --nproc_per_node 8 --master_port 29520 -m iv.train_policy --kind $kind --steps $steps \
  --out $IV/outputs/policy/$run "$@" >> $IV/logs/m3/train_$run.log 2>&1
