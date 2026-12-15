#!/bin/bash
# C-M3 smoke: vid_a_robot (GPUs 0-3) and vid_b_robot (GPUs 4-7), 300 steps on 2 training tasks, then r1/r4 closed-loop episode on S1.
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
cd $VID_ROOT/code
L=$VID_ROOT/logs/C/smoke; mkdir -p $L
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "$(date -u '+%F %T') $(hostname) smoke start, code $(git rev-parse --short HEAD)"
run() {  # cfg gpus
  CUDA_VISIBLE_DEVICES=$2 python -m contextflow.train --config $1 --exp_name smoke --seed 42 --fsdp_devices 4 --task_limit 2 \
    --num_train_steps 300 --warmup_steps 30 --peak_lr 2.5e-5 --save_interval 300 --overwrite > $L/train_$1.log 2>&1
}
run vid_a_robot 0,1,2,3 &
run vid_b_robot 4,5,6,7 &
wait
echo "$(date -u '+%F %T') trainings finished"
sleep 30
for cfg in vid_a_robot vid_b_robot; do
  CK=$VID_ROOT/outputs/checkpoints/$cfg/smoke/299
  [ -d $CK/params ] || { echo "no checkpoint $CK"; continue; }
  g=$([ $cfg = vid_a_robot ] && echo 0 || echo 4)
  for c in r1 r4; do
    python -m contextflow.vid_eval run --config $cfg --checkpoint $CK --out_root $VID_ROOT/outputs/eval/$cfg/smoke \
      --log_dir $L/eval_$cfg --conds $c --tasks S1 --num_trials 1 --gpus $g --per_gpu 1 &
    g=$((g+1))
  done
done
wait
for cfg in vid_a_robot vid_b_robot; do
  python -m contextflow.vid_eval table --out_root $VID_ROOT/outputs/eval/$cfg/smoke --conds r1,r4 --tasks S1 --num_trials 1
done
echo "$(date -u '+%F %T') smoke done"
