#!/bin/bash
# Training entry (pi0_check GOAL.md 3.5): lib/pc_train.py (official scripts/train.py main(config) with the derived
# config) in env_train.sh. pc_a32 on GPUs 0-3, pc_a40 on GPUs 4-7 (GPUS=... overrides), XLA_PYTHON_CLIENT_MEM_FRACTION=0.9.
# usage: train.sh <pc_a32|pc_a40> [--exp_name speed --num_train_steps 200] [--resume]
# start: setsid nohup bash $PA/scripts/train.sh pc_a32 >> $PA/logs/train/pc_a32_run.log 2>&1 < /dev/null &
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
CFG=$1; shift
case $CFG in
  pc_a32) G=${GPUS:-0,1,2,3} ;;
  pc_a40) G=${GPUS:-4,5,6,7} ;;
  *) echo "unknown config $CFG" >&2; exit 2 ;;
esac
source $PA/env_train.sh
mkdir -p $PA/.cache/tmp/train_$CFG
cd $PA/.cache/tmp/train_$CFG
export CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
echo "$(date -u '+%F %T') $(hostname) train $CFG on GPUs $G, PA $(git -C $PA describe --tags --always --dirty), args: $*"
exec $SERVER_PY -m pc_train $CFG "$@"
