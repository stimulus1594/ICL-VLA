#!/bin/bash
# A-M4: train vid_a with one seed on 4 GPUs (GOAL.md 6.3). Rerun to resume (--resume). The lock
# state/locks/vid_a_s<seed>.lock is written and refreshed by contextflow.train itself.
# usage: bash train.sh SEED GPUS   e.g. bash train.sh 42 0,1,2,3
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
S=$1; G=$2
L=$VID_ROOT/logs/vid_a/s$S; mkdir -p $L
cd $VID_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "$(date -u '+%F %T') $(hostname) start vid_a s$S on GPUs $G, code $(git rev-parse --short HEAD)" >> $L/train.log
CUDA_VISIBLE_DEVICES=$G setsid nohup python -m contextflow.train --config vid_a --exp_name s$S --seed $S --fsdp_devices 4 --resume \
  >> $L/train.log 2>&1 < /dev/null &
echo $! > $L/train.pid
echo "pid $(cat $L/train.pid), log $L/train.log"
