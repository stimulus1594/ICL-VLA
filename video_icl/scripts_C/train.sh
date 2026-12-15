#!/bin/bash
# C-M4: train one robot-video diagnostic model, seed 42, 4 GPUs (GOAL.md 6.3). Rerun to resume.
# usage: bash train.sh CONFIG GPUS   e.g. bash train.sh vid_a_robot 0,1,2,3
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
C=$1; G=$2
L=$VID_ROOT/logs/$C/s42; mkdir -p $L
cd $VID_ROOT/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "$(date -u '+%F %T') $(hostname) start $C s42 on GPUs $G, code $(git rev-parse --short HEAD)" >> $L/train.log
CUDA_VISIBLE_DEVICES=$G setsid nohup python -m contextflow.train --config $C --exp_name s42 --seed 42 --fsdp_devices 4 --resume \
  >> $L/train.log 2>&1 < /dev/null &
echo $! > $L/train.pid
echo "pid $(cat $L/train.pid), log $L/train.log"
