#!/bin/bash
# M1 smoke test (pi0_check GOAL.md 3.6): the step-199 checkpoints of the 200-step speed runs (EXP=speed), O2,
# 2 trials per cell, results under outputs/smoke, logs under logs/m1/smoke. At the same time:
#   GPU 0: three pairs (a32 O2 true / butter / empty)      -> trial time and memory with 3 pairs on one GPU
#   GPU 1: one pair (a40 O2 true)                          -> the same with 1 pair
#   GPU 2: the official client (main.py) for libero_object with a32, 1 trial per task (10 episodes)
# nvidia-smi is sampled every 5 s into logs/m1/smoke/nvidia_smi.csv (per-process memory).
# start: setsid nohup bash $PA/scripts/m1_smoke.sh >> $PA/logs/m1/smoke/m1_smoke.log 2>&1 < /dev/null &
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
LD=$PA/logs/m1/smoke; mkdir -p $LD
echo "$(date -u '+%F %T') $(hostname) M1 smoke test, PA $(git -C $PA describe --tags --always --dirty)"
( while true; do nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv,noheader >> $LD/nvidia_smi.csv
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader >> $LD/nvidia_smi_gpu.csv
    sleep 5; done ) &
SAMPLER=$!
export EXP=speed N=2 OUT=$PA/outputs/smoke LD
CELLS="a32:199:true:libero_object:5 a32:199:butter:libero_object:5 a32:199:empty:libero_object:5" GPUS="0" PER_GPU=3 \
  bash $PA/scripts/run_cells.sh > $LD/run_cells_gpu0.log 2>&1 &
P0=$!
CELLS="a40:199:true:libero_object:5" GPUS="1" PER_GPU=3 bash $PA/scripts/run_cells.sh > $LD/run_cells_gpu1.log 2>&1 &
P1=$!
N=1 OC_OUT=$PA/outputs/smoke/official_client CELLS="oc:a32:199:libero_object" GPUS="2" PER_GPU=3 \
  bash $PA/scripts/run_cells.sh > $LD/run_cells_gpu2.log 2>&1 &
P2=$!
wait $P0; r0=$?; wait $P1; r1=$?; wait $P2; r2=$?
kill $SAMPLER 2>/dev/null
echo "$(date -u '+%F %T') smoke done: exit codes $r0 $r1 $r2"
