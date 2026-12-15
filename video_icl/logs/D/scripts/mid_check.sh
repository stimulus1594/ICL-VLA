#!/bin/bash
# Machine D mid-training check (GOAL.md 8.7, GOAL_D.md 7): once <ckpt>/10000 exists, h4 and h6 on TS1, TO1, S1, O1,
# 10 trials each, on the given GPUs (shared with a running training; few processes, stops when done).
#   setsid nohup bash $VID/logs/D/scripts/mid_check.sh vid_a_ds 3 3 >> $VID/logs/D/mid_check_vid_a_ds.log 2>&1 < /dev/null &
set -u
MODEL=$1
GPUS=$2
PER_GPU=${3:-2}
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env_D.sh
cd "$VID_ROOT/code_D"
CK=$VID_ROOT/outputs/checkpoints/$MODEL/s42/10000
OUT=$VID_ROOT/outputs/eval/$MODEL/s42/mid_10000
ARGS=(--config "$MODEL" --checkpoint "$CK" --out_root "$OUT" --conds h4,h6 --tasks TS1,TO1,S1,O1 --num_trials 10)
echo "$(date -u '+%F %T') $(hostname) waiting for $CK"
while [ ! -f "$CK/_CHECKPOINT_METADATA" ]; do sleep 120; done
sleep 120  # let the checkpoint manager finish
echo "$(date -u '+%F %T') $CK found; running the mid check on GPUs $GPUS ($PER_GPU per GPU)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
python -m contextflow.vid_eval run "${ARGS[@]}" --gpus "$GPUS" --per_gpu "$PER_GPU" --log_dir "$VID_ROOT/logs/D/eval_$MODEL/mid_10000"
python -m contextflow.vid_eval check "${ARGS[@]}" --out "$OUT/check.json"
python -m contextflow.vid_eval table "${ARGS[@]}" | tee "$OUT/table.md"
echo "$(date -u '+%F %T') mid check of $MODEL done"
