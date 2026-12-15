#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V=$VID_ROOT; c=vid_a_robot; CK=$V/outputs/checkpoints/$c/s42/19999; E=$V/outputs/eval/$c/s42; P=$V/logs/$c/s42
cd $V/code
for t in 1 2 3; do
python -m contextflow.vid_eval run --config $c --checkpoint $CK --out_root $E/train --log_dir $P/eval_train --conds r1,r4,r6 --tasks train --gpus 0,1,3 --per_gpu 3 >> $P/eval_train.log 2>&1
python -m contextflow.vid_eval run --config $c --checkpoint $CK --out_root $E/held --log_dir $P/eval_held --conds r1,r2,r3,r4,r5,r6 --tasks held --gpus 0,1,3 --per_gpu 3 >> $P/eval_held.log 2>&1
done
echo "$(date -u) retry_a done" >> $V/logs/C/early_a.done
