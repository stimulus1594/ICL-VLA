#!/bin/bash
# Machine D monitor: every 10 minutes append to logs/D/monitor.log the per-GPU memory / utilisation, the last logged
# step of each D training, the age of the D training locks, and an ALERT line when a state/M3_SETTINGS* file appears or
# changes (GOAL_D.md 6: the demo frames of the control models).
#   setsid nohup bash $VID/logs/D/scripts/monitor.sh >> $VID/logs/D/monitor.log 2>&1 < /dev/null &
V=/high_perf_store3/users/fuhu/zero-wam/video_icl
declare -A SEEN
for f in "$V"/state/M3_SETTINGS*; do [ -f "$f" ] && SEEN[$f]=$(md5sum < "$f"); done
while true; do
  echo "== $(date -u '+%F %T') $(hostname)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd'|'
  for m in vid_a_ds vid_b_ds; do
    last=$(tr '\r' '\n' < "$V/logs/D/train_${m}_s42.log" 2>/dev/null | grep -E '^Step [0-9]+:' | tail -1)
    lock=$(cat "$V/state/locks/${m}_s42.lock" 2>/dev/null)
    echo "$m: ${last:-no step yet} | lock: ${lock:-none}"
  done
  for f in "$V"/state/M3_SETTINGS*; do
    [ -f "$f" ] || continue
    h=$(md5sum < "$f")
    if [ "${SEEN[$f]:-}" != "$h" ]; then echo "ALERT $f new or changed: $(tr '\n' ' ' < "$f" | cut -c1-600)"; SEEN[$f]=$h; fi
  done
  for f in A_DONE B_DONE C_DONE; do [ -f "$V/state/$f" ] && echo "state/$f present"; done
  sleep 600
done
