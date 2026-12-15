#!/bin/bash
# One-screen status of the video_icl runs (read-only).
V=/high_perf_store3/users/fuhu/zero-wam/video_icl
echo "$(date -u '+%F %T') $(hostname)"
echo "-- state: $(ls $V/state | tr '\n' ' ')"
echo "-- locks:"; for f in $V/state/locks/*.lock; do [ -f "$f" ] && echo "   $(basename $f): $(cat $f | cut -c1-80) (age $(( ($(date +%s) - $(stat -c %Y $f)) / 60 )) min)"; done
echo "-- driver A: $(tail -1 $V/logs/vid_a/driver.log)"
grep -n "driver stopped" $V/PROGRESS_A.md | tail -2
echo "-- other session: training $(grep -aoE 'Step [0-9]+:' /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/logs/train_cf_a2_demo_siglip.log | tail -1), pids alive: $(for p in 1433904 1434787; do [ -d /proc/$p ] && echo -n "$p "; done)"
echo "-- GPUs (MiB used / util):"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
echo "-- training logs (last step line):"
for f in $(grep -l -a -s "Running on: .*config \(vid_\|debug\)" $(find $V/logs -name "*.log" -newer $V/state/M2_DONE 2>/dev/null) 2>/dev/null); do
  l=$(grep -a "Step [0-9]*:" $f | tail -1 | sed 's/.*\(Step [0-9]*:.*\)/\1/' | cut -c1-120)
  [ -n "$l" ] && echo "   ${f#$V/}: $l"
done
for m in B C D; do echo "-- PROGRESS_$m last heading: $(grep '^## ' $V/PROGRESS_$m.md 2>/dev/null | tail -1)"; done
