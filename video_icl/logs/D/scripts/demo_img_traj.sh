#!/bin/bash
# Machine D: run demo_img_check.py (CPU) on every saved checkpoint 2000, 4000, ..., 18000 of a D training as soon as it
# appears (the checkpoint manager deletes it when the next one is saved, except 10000), so that the drift of demo_img
# and PaliGemma/img from pi05_base's SigLIP can be followed during training.
#   setsid nohup bash $VID/logs/D/scripts/demo_img_traj.sh vid_a_ds >> $VID/logs/D/demo_img_traj_vid_a_ds.log 2>&1 < /dev/null &
MODEL=$1
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env_D.sh
cd "$VID_ROOT/code_D"
CK=$VID_ROOT/outputs/checkpoints/$MODEL/s42
for STEP in 2000 4000 6000 8000 10000 12000 14000 16000 18000; do
  OUT=$VID_ROOT/outputs/report/demo_img_check_${MODEL}_s42_${STEP}_D.json
  [ -f "$OUT" ] && continue
  while [ ! -f "$CK/$STEP/_CHECKPOINT_METADATA" ]; do sleep 120; done
  sleep 60
  echo "$(date -u '+%F %T') $MODEL step $STEP"
  JAX_PLATFORMS=cpu python "$VID_ROOT/logs/D/scripts/demo_img_check.py" --checkpoint "$CK/$STEP" --out "$OUT" 2>&1 | grep -v -i warn
done
echo "$(date -u '+%F %T') done"
