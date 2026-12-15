#!/bin/bash
# Run evaluation cells (scripts/eval_cell.sh) from one queue, at most PER_GPU processes per GPU (relayout/scripts/
# run_cells.sh, adapted to the cells of pi0_check: model:step:instruction:suite:id; copied from pi0_check/B/scripts/
# run_cells.sh (f091566) with the pi0_check/C paths). A cell is done when task_XX.json and
# task_XX.layout.json exist; done cells are skipped; a cell without results after its process exited is run again, at
# most twice (ATTEMPTS 3 = first run + 2 reruns, GOAL_C.md 3.5).
# Cells: CELLS="b0_32:10000:true:libero_object:7 ..." (see scripts/cells.py for the lists of GOAL_C.md 3.5)
# Settings: N (trials, 50), OUT (pi0_check/C/outputs/eval), LD (pi0_check/C/logs/eval), GPUS ("0 1 ... 7"), PER_GPU (3),
# ATTEMPTS (3).
# Start: setsid nohup env CELLS="..." bash $PCC/scripts/run_cells.sh >> $PCC/logs/<name>.log 2>&1 < /dev/null &
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
N=${N:-50}; OUT=${OUT:-$PCC/outputs/eval}; LD=${LD:-$PCC/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
read -r -a ALL <<< "${CELLS:?set CELLS}"
result() { echo $OUT/$1/$2/$3/$4/task_$(printf %02d $5).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start on $(hostname): ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, layout_eval $(git -C $PCC/layout_lib describe --tags --always --dirty), code $(git -C $PCC/code describe --tags --always --dirty)"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r M ST I S ID <<< "$c"; done_cell $M $ST $I $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r M ST I S ID <<< "$c"
    f=$(result $M $ST $I $S $ID); rm -f "${f%.json}.claim"
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $PCC/scripts/eval_cell.sh $M $ST $I $S $ID $g $N $OUT $LD &
          SLOT[$g:$s]=$!
          log "$M $ST $I $S $ID -> GPU $g slot $s (pid $!)"
          sleep 2
          continue 4
        fi
      done; done
      sleep 15
    done
  done
  wait
done
missing=()
for c in "${ALL[@]}"; do IFS=: read -r M ST I S ID <<< "$c"; done_cell $M $ST $I $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then log "${#missing[@]} cells still without results: ${missing[*]}"; exit 1; fi
log "all ${#ALL[@]} cells done"
