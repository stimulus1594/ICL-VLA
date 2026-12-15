#!/bin/bash
# Machine D one-screen status: last step of each training, background jobs alive, settings alerts, state markers.
V=/high_perf_store3/users/fuhu/zero-wam/video_icl
date -u '+%F %T'
for m in vid_a_ds vid_b_ds; do
  echo "$m: $(tr '\r' '\n' < $V/logs/D/train_${m}_s42.log | grep -E '^Step [0-9]+:' | tail -1 | cut -c1-110) | ckpts: $(ls $V/outputs/checkpoints/$m/s42 | grep -v json | tr '\n' ' ')"
done
echo "jobs: $(ps -eo cmd | grep -E 'contextflow.train --config vid_._ds|mid_check.sh|after_train.sh|monitor.sh|demo_img_traj.sh|vid_eval|vid_probe' | grep -v grep | sed -E 's#.*/(scripts/)?##' | cut -c1-40 | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
echo "alerts: $(grep -c ALERT $V/logs/D/monitor.log)  state: $(ls $V/state | tr '\n' ' ')"
grep -h "Traceback\|Error" $V/logs/D/train_vid_a_ds_s42.log $V/logs/D/train_vid_b_ds_s42.log | grep -v slow_operation | tail -2
