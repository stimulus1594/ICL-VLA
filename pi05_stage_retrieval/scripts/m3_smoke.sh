#!/bin/bash
# M3 closed-loop smoke (GOAL.md M3; engineering only): the 200-step speed-test checkpoints of B / G / R / K on two
# training tasks (TS1 = libero_spatial 6, TO1 = libero_object 9), 2 trials each, original layout, training library.
# Phase 1: one client per GPU (PER_GPU=1). Phase 2 (latency under concurrency): K only, 3 clients per GPU on GPU 0.
# Memory of the JAX and torch processes sharing a GPU is sampled every 5 s (logs/m3/smoke_nvidia.csv).
# Start: setsid nohup bash $PSR/scripts/m3_smoke.sh >> $PSR/logs/m3/smoke.log 2>&1 < /dev/null &
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
mkdir -p $PSR/logs/m3
echo "$(date -u '+%F %T') $(hostname) smoke start"
bash $PSR/scripts/rd_servers.sh start "0 1 2 3 4 5 7"
( while true; do nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | sed "s/^/$(date -u '+%T'),/" >> $PSR/logs/m3/smoke_nvidia.csv; sleep 5; done ) &
MON=$!
CELLS="$(python3 $PSR/scripts/cells.py smoke)" OUT=$PSR/outputs/m3/smoke LD=$PSR/logs/m3/smoke_cells PER_GPU=1 ATTEMPTS=1 \
  bash $PSR/scripts/run_cells.sh
echo "$(date -u '+%F %T') phase 1 exit $?"
# three K clients on GPU 0 at once (different init states, separate output roots so they do not collide)
pids=()
for k in 0 1 2; do
  bash $PSR/scripts/eval_cell.sh psr_k_s42_train@199 none libero_object 9 0 2 $((10 * k)) $PSR/outputs/m3/smoke_conc$k $PSR/logs/m3/smoke_conc &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "$(date -u '+%F %T') phase 2 done"
kill $MON
echo "$(date -u '+%F %T') smoke done"
