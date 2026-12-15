#!/bin/bash
# M1 GPU smoke test (GOAL.md section 5), all jobs at once, run1:
#   GPU 0 slot 0  official server + official client (m2a_job.sh), O2 (libero_object unseen 0), 2 trials, colour fix
#   GPU 0 slot 1  our client, O2 none, 2 trials          GPU 0 slot 2  our client, S1 none, 2 trials
#   GPU 1 slot 0  O2 shift10, 1 trial                    GPU 1 slot 1  O2 swap, 1 trial
#   GPU 1 slot 2  O2 parts_actions (demo actions of O1), 1 trial
# GPU 0 carries 3 server / client pairs (the planned load per GPU). nvidia-smi samples the memory of every compute
# process every 10 s (logs/m1/smoke/gpu_mem.csv). Results under outputs/smoke/, logs under logs/m1/smoke/.
# Start: setsid nohup bash $CO/scripts/m1_smoke.sh >> $CO/logs/m1/smoke.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
L=$CO/logs/m1/smoke
O=$CO/outputs/smoke
mkdir -p $L $O
echo "$(date -u '+%F %T') $(hostname) smoke start, CO $(git -C $CO describe --tags --always --dirty)"
( while true; do nvidia-smi --query-compute-apps=timestamp,gpu_bus_id,pid,used_memory --format=csv,noheader >> $L/gpu_mem.csv; sleep 10; done ) &
MON=$!
bash $CO/scripts/m2a_job.sh run1_colorspace_linear libero_object 0 0 0 2 $O/m2a $L & P0=$!
bash $CO/scripts/eval_cell.sh run1 none libero_object 5 0 1 2 $O/official $L & P1=$!
bash $CO/scripts/eval_cell.sh run1 none libero_spatial 3 0 2 2 $O/official $L & P2=$!
bash $CO/scripts/eval_cell.sh run1 shift10 libero_object 5 1 0 1 $O/official $L & P3=$!
bash $CO/scripts/eval_cell.sh run1 swap libero_object 5 1 1 1 $O/official $L & P4=$!
bash $CO/scripts/eval_cell.sh run1 parts_actions libero_object 5 1 2 1 $O/official $L & P5=$!
for p in $P0 $P1 $P2 $P3 $P4 $P5; do wait $p; echo "$(date -u '+%F %T') job pid $p exit $?"; done
kill $MON
nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader > $L/gpu_bus.csv
echo "$(date -u '+%F %T') smoke done"
