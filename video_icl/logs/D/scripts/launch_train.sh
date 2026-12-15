#!/bin/bash
# Machine D (GOAL_D.md 6): start or resume one 20k-step training in the background.
#   bash $VID/logs/D/scripts/launch_train.sh vid_a_ds 0,1,2,3
#   bash $VID/logs/D/scripts/launch_train.sh vid_b_ds 4,5,6,7
# Settings of state/M3_SETTINGS (16 demo frames, demo path with gradient, 4 GPUs, batch 32); --resume continues from the
# last checkpoint. The lock state/locks/<model>_s42.lock is written and refreshed by contextflow.train.
set -e
MODEL=$1
GPUS=$2
NDEV=$(echo "$GPUS" | tr ',' '\n' | wc -l)
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env_D.sh
cd "$VID_ROOT/code_D"
LOG=$VID_ROOT/logs/D/train_${MODEL}_s42.log
echo "$(date -u '+%F %T') $(hostname) launch $MODEL on GPUs $GPUS (fsdp $NDEV), code $(git rev-parse --short HEAD) $(git describe --tags --always)" >> "$LOG"
CUDA_VISIBLE_DEVICES=$GPUS XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 setsid nohup \
  python -m contextflow.train --config "$MODEL" --exp_name s42 --seed 42 --fsdp_devices "$NDEV" --resume \
  >> "$LOG" 2>&1 < /dev/null &
echo "$MODEL pid $!"
