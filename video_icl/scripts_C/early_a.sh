#!/bin/bash
# vid_a_robot finished training early: run its probe, training-task gate evaluation and held-out evaluation on GPUs 0-3
# while vid_b_robot still trains. driver.sh finds the finished result files and skips them (vid_eval skips done cells).
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V=$VID_ROOT; c=vid_a_robot; CK=$V/outputs/checkpoints/$c/s42/19999; E=$V/outputs/eval/$c/s42; P=$V/logs/$c/s42
cd $V/code
[ -f $E/probe.json ] || CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
  python -m contextflow.vid_probe --config $c --checkpoint $CK --out $E/probe.json > $P/probe.log 2>&1
python -m contextflow.vid_eval run --config $c --checkpoint $CK --out_root $E/train --log_dir $P/eval_train \
  --conds r1,r4,r6 --tasks train --gpus 0,1,2,3 --per_gpu 3 > $P/eval_train.log 2>&1
python -m contextflow.vid_eval table --out_root $E/train --conds r1,r4,r6 --tasks train > $E/train/table.md
python -m contextflow.vid_eval run --config $c --checkpoint $CK --out_root $E/held --log_dir $P/eval_held \
  --conds r1,r2,r3,r4,r5,r6 --tasks held --gpus 0,1,2,3 --per_gpu 4 > $P/eval_held.log 2>&1
echo "$(date -u) early_a done" >> $V/logs/C/early_a.done
