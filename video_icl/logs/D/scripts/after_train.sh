#!/bin/bash
# Machine D after a 20k-step training (GOAL_D.md 7): wait for <ckpt>/19999 and the end of the training process, then
# run at the same time on the free GPUs: the training-task gate (h1, h4, h6 on TS1 TS2 TO1 TO2), the offline probe
# (GOAL.md 8.6) and the held-out conditions h1-h7 (S1 S2 O1 O2), 50 trials each; then check the protocol, print the
# tables and compare demo_img of the final checkpoint with pi05_base's SigLIP.
#   setsid nohup bash $VID/logs/D/scripts/after_train.sh vid_a_ds 0,1,2,3 >> $VID/logs/D/after_train_vid_a_ds.log 2>&1 < /dev/null &
# GPUS=auto: every GPU with less than 2 GB in use when the training has ended.
set -u
MODEL=$1
GPUS=$2
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env_D.sh
cd "$VID_ROOT/code_D"
CK=$VID_ROOT/outputs/checkpoints/$MODEL/s42/19999
OUT=$VID_ROOT/outputs/eval/$MODEL/s42
L=$VID_ROOT/logs/D
echo "$(date -u '+%F %T') $(hostname) waiting for $CK and the end of the training"
while [ ! -f "$CK/_CHECKPOINT_METADATA" ] || pgrep -f "contextflow.train --config $MODEL --exp_name s42" > /dev/null; do
  sleep 120
done
sleep 30
if [ "$GPUS" = auto ]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2000 {print $1}' | paste -sd,)
fi
G0=${GPUS%%,*}
echo "$(date -u '+%F %T') training of $MODEL ended; evaluating on GPUs $GPUS (probe on GPU $G0)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$G0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 python -m contextflow.vid_probe --config "$MODEL" \
  --checkpoint "$CK" --out "$OUT/probe.json" > "$L/probe_${MODEL}_s42.log" 2>&1 &
P_PROBE=$!
TRAIN=(--config "$MODEL" --checkpoint "$CK" --out_root "$OUT/train" --conds h1,h4,h6 --tasks train)
HELD=(--config "$MODEL" --checkpoint "$CK" --out_root "$OUT/held" --conds h1,h2,h3,h4,h5,h6,h7_d1,h7_d2 --tasks held)
python -m contextflow.vid_eval run "${TRAIN[@]}" --gpus "$GPUS" --per_gpu 1 --log_dir "$L/eval_$MODEL/train" > "$L/eval_${MODEL}_train.log" 2>&1 &
P_TRAIN=$!
python -m contextflow.vid_eval run "${HELD[@]}" --gpus "$GPUS" --per_gpu 3 --log_dir "$L/eval_$MODEL/held" > "$L/eval_${MODEL}_held.log" 2>&1 &
P_HELD=$!
JAX_PLATFORMS=cpu python "$L/scripts/demo_img_check.py" --checkpoint "$CK" \
  --out "$VID_ROOT/outputs/report/demo_img_check_${MODEL}_s42_D.json" > "$L/demo_img_check_${MODEL}_s42.log" 2>&1 &
P_DIMG=$!
wait $P_PROBE; echo "$(date -u '+%F %T') probe exit $?"
wait $P_DIMG; echo "$(date -u '+%F %T') demo_img check exit $?"
wait $P_TRAIN; echo "$(date -u '+%F %T') training-task gate runs exit $?"
wait $P_HELD; echo "$(date -u '+%F %T') held-out runs exit $?"
for S in train held; do
  if [ $S = train ]; then A=("${TRAIN[@]}"); else A=("${HELD[@]}"); fi
  python -m contextflow.vid_eval check "${A[@]}" --out "$OUT/check_$S.json"
  python -m contextflow.vid_eval table "${A[@]}" | tee "$OUT/table_$S.md"
done
echo "$(date -u '+%F %T') after_train of $MODEL done"
