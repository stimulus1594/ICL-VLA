#!/bin/bash
# M4 follow-up (PROGRESS.md 12-12 18:59): the training spot-check cells (scripts/cells.py train, 32 cells x 50) after
# pipeline.sh finished, because the engineering val's results (same cell names) had made run_cells.sh skip them.
# The val results now live in outputs/val. Same frozen code, STEP, GPUs and 3 processes per GPU.
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
D=$PSR/outputs/pipeline
ts() { date -u '+%F %T'; }
while kill -0 1954026 2>/dev/null; do sleep 30; done
echo "$(ts) pipeline.sh (pid 1954026) finished; follow-up start"
grep -q "pipeline done" $PSR/logs/pipeline.log || { echo "$(ts) pipeline did not finish cleanly"; exit 1; }
python3 $PSR/scripts/verify_frozen.py >> $PSR/logs/verify_frozen.log 2>&1 || { echo "$(ts) frozen check failed"; exit 1; }
bash $PSR/scripts/rd_servers.sh start "0 1 2 3 4 5 7" >> $PSR/logs/rd/servers.log 2>&1
( while true; do t=$(date -u '+%F %T')
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed "s/^/$t,gpu,/" >> $PSR/logs/eval_gpu.csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | sed "s/^/$t,app,/" >> $PSR/logs/eval_gpu.csv
    sleep 30; done ) &
MON=$!
CELLS="$(python3 $PSR/scripts/cells.py train)" STEP=19999 OUT=$PSR/outputs/eval LD=$PSR/logs/eval PER_GPU=3 \
  bash $PSR/scripts/run_cells.sh >> $PSR/logs/cells_m4_train.log 2>&1
rc=$?
[ $rc -eq 0 ] && touch $D/m4_train.done
bash $PSR/scripts/rd_servers.sh stop >> $PSR/logs/rd/servers.log 2>&1
kill $MON 2>/dev/null
echo "$(ts) follow-up done rc=$rc"
