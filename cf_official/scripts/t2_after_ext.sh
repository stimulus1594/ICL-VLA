#!/bin/bash
# T2 (GOAL.md 4.3) after the extension's X2 queue has placed all its 30 cells (its log has 30 launch lines), so the
# extension driver starts nothing more; run_cells.sh's busy_on guard then keeps every GPU at <= 3 server/client pairs.
# Start: setsid nohup bash $CO/scripts/t2_after_ext.sh >> $CO/logs/run_cells_t2.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
until [ "$(grep -c ' -> GPU ' $CO/logs/ext/run_cells_rest.log)" -ge 30 ]; do sleep 30; done
echo "$(date -u '+%F %T') extension queue has placed all 30 cells; starting T2"
exec env SET=t2 TAG=T2 bash $CO/scripts/run_cells.sh
