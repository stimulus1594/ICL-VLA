#!/bin/bash
# X1 GPU smoke test (GOAL_EXT.md section 5): run1, all at once on GPU 0 (3 pairs) and GPU 1 (1 pair):
#   rt_shift10 O2 2 trials, no_prompt O2 1 trial, no_demo O2 1 trial, demo_ep2 O2 1 trial.
# Results $CO/outputs/eval/ext/smoke/, logs $CO/logs/ext/smoke/.
# Start: setsid nohup bash $EXT/scripts/x1_smoke.sh >> $CO/logs/ext/smoke.log 2>&1 < /dev/null &
EXT=/high_perf_store3/users/fuhu/zero-wam/cf_official/ext
CO=$(dirname $EXT)
L=$CO/logs/ext/smoke
O=$CO/outputs/eval/ext/smoke
mkdir -p $L $O
echo "$(date -u '+%F %T') $(hostname) X1 smoke start, EXT $(git -C $EXT describe --tags --always --dirty)"
bash $EXT/scripts/eval_cell.sh rt_shift10 libero_object 5 0 0 2 $O $L & P0=$!
bash $EXT/scripts/eval_cell.sh no_prompt libero_object 5 0 1 1 $O $L & P1=$!
bash $EXT/scripts/eval_cell.sh no_demo libero_object 5 0 2 1 $O $L & P2=$!
bash $EXT/scripts/eval_cell.sh demo_ep2 libero_object 5 1 0 1 $O $L & P3=$!
for p in $P0 $P1 $P2 $P3; do wait $p; echo "$(date -u '+%F %T') job pid $p exit $?"; done
echo "$(date -u '+%F %T') X1 smoke done"
