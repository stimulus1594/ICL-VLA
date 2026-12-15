#!/bin/bash
# After scripts/m2_m3.sh (M2 training + M3 cells) exits: M3 checks (scripts/check_cells.py m3), REPORT_B.md
# (scripts/make_report_b.py), then M5: every 30 minutes look for pi0_check/A/outputs/DONE_A.json and, once it is there
# and has not changed for one interval, write the merged report (scripts/make_report.py). Nothing here starts GPU work.
# Start: setsid nohup bash $PB/scripts/after_m2.sh <pid of m2_m3.sh> >> $PB/logs/after_m2.log 2>&1 < /dev/null &
PB=/high_perf_store3/users/fuhu/zero-wam/pi0_check/B
DONE=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A/outputs/DONE_A.json
ts() { date -u '+%F %T'; }
source $PB/env.sh
export JAX_PLATFORMS=cpu  # the report scripts import the configs; no GPU
W=$1
echo "$(ts) $(hostname) after_m2: waiting for m2_m3.sh (pid $W)"
while kill -0 $W 2>/dev/null; do sleep 120; done
echo "$(ts) m2_m3.sh exited; last lines of logs/m2_m3.log:"; tail -n 3 $PB/logs/m2_m3.log
python3 $PB/scripts/check_cells.py m3 | tail -n 1
python3 $PB/scripts/make_report_b.py
last=""
while true; do
  if [ -f $DONE ]; then
    cur=$(stat -c %Y.%s $DONE)
    if [ "$cur" = "$last" ]; then
      echo "$(ts) DONE_A.json present and unchanged ($cur); merged report"
      python3 $PB/scripts/make_report_b.py && python3 $PB/scripts/make_report.py && { echo "$(ts) merged report written"; exit 0; }
      echo "$(ts) make_report.py failed; retry in 30 minutes"
    else
      echo "$(ts) DONE_A.json seen ($cur); waiting one interval for it to settle"
    fi
    last=$cur
  else
    echo "$(ts) no DONE_A.json yet"
  fi
  sleep 1800
done
