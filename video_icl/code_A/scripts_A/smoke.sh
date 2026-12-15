#!/bin/bash
# A-M3 smoke test (GOAL.md 11): vid_a at real size on the first 2 training tasks, 300 steps, batch 32, 4 GPUs each.
# Two runs in parallel (GPUs 0-3 and 4-7, seeds 42 / 43) so that the step time is measured as in the real setting
# (two trainings at once). Then one closed-loop S1 episode with h1 and one with h4 on the step-299 checkpoint.
# Start: setsid nohup bash $VID_ROOT/scripts_A/smoke.sh >> $VID_ROOT/logs/vid_a/smoke/driver.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
cd $VID_ROOT/code
L=$VID_ROOT/logs/vid_a/smoke; mkdir -p $L
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "$(date -u '+%F %T') $(hostname) smoke start, code $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
run() {  # exp seed gpus
  CUDA_VISIBLE_DEVICES=$3 python -m contextflow.train --config vid_a --exp_name $1 --seed $2 --fsdp_devices 4 --task_limit 2 \
    --num_train_steps 300 --warmup_steps 30 --peak_lr 2.5e-5 --save_interval 300 --overwrite > $L/train_$1.log 2>&1
}
run smoke 42 0,1,2,3 &
run smoke_s43 43 4,5,6,7 &
wait
echo "$(date -u '+%F %T') trainings finished"
CK=$VID_ROOT/outputs/checkpoints/vid_a/smoke/299
[ -d $CK/params ] || { echo "no checkpoint $CK"; exit 1; }
sleep 30
for c in h1 h4; do
  python -m contextflow.vid_eval run --config vid_a --checkpoint $CK --out_root $VID_ROOT/outputs/eval/vid_a/smoke \
    --log_dir $L/eval --conds $c --tasks S1 --num_trials 1 --gpus $([ $c = h1 ] && echo 0 || echo 4) --per_gpu 1 &
done
wait
python -m contextflow.vid_eval table --out_root $VID_ROOT/outputs/eval/vid_a/smoke --conds h1,h4 --tasks S1 --num_trials 1
echo "$(date -u '+%F %T') smoke done"
