#!/bin/bash
# After scripts/m2_m3.sh (M2 training + M3 cells + check_cells.py m3) exits: the M2 loss table in PROGRESS.md
# (scripts/train_monitor.py once, scripts/progress_loss.py) and the M4 report (scripts/make_report_c.py: REPORT_C.md,
# REPORT_C_inline.md, numbers_c.json, figures; DONE_C.json only when B0-32 passes the training gate and the M3 checks
# pass). Copied in spirit from pi0_check/B/scripts/after_m2.sh (f091566). Nothing here starts GPU work.
# Start: setsid nohup bash $PCC/scripts/after_m2.sh <pid of m2_m3.sh> >> $PCC/logs/after_m2.log 2>&1 < /dev/null &
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
ts() { date -u '+%F %T'; }
source $PCC/env.sh
export JAX_PLATFORMS=cpu  # the report script imports the configs; no GPU
W=$1
echo "$(ts) $(hostname) after_m2: waiting for m2_m3.sh (pid $W)"
while kill -0 $W 2>/dev/null; do sleep 120; done
echo "$(ts) m2_m3.sh exited; last lines of logs/m2_m3.log:"; tail -n 4 $PCC/logs/m2_m3.log
python3 $PCC/scripts/train_monitor.py > /dev/null && python3 $PCC/scripts/progress_loss.py > /dev/null && echo "$(ts) loss table updated"
python3 $PCC/scripts/check_cells.py m3 | tail -n 1
python3 $PCC/scripts/make_report_c.py
echo "$(ts) after_m2 done"
