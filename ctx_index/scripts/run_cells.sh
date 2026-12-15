#!/bin/bash
# Run evaluation cells (scripts/eval_cell.sh) from one queue, at most PER_GPU processes per GPU (copied from
# relayout/scripts/run_cells.sh, roots changed to ctx_index). A cell is done when task_XX.json and task_XX.layout.json
# exist; done cells are skipped; a cell without results after its process exited is retried, up to ATTEMPTS times.
# Cells: CELLS="model:perturb:suite:id ..." (scripts/cells.py prints the lists of GOAL.md section 5.2).
# Settings: N (trials, 50), OUT, LD, GPUS ("0 1 ... 7"), PER_GPU (3), ATTEMPTS (3).
# Start: setsid nohup env CELLS="..." bash $CI/scripts/run_cells.sh >> $CI/logs/<name>.log 2>&1 < /dev/null &
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
N=${N:-50}; OUT=${OUT:-$CI/outputs/eval}; LD=${LD:-$CI/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
read -r -a ALL <<< "${CELLS:?set CELLS}"
result() { echo $OUT/$1/$2/$3/task_$(printf %02d $4).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, layout_eval $(git -C $CI/layout_lib describe --tags --always --dirty), code $(git -C $CI/code describe --tags --always --dirty)"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r M P S ID <<< "$c"; done_cell $M $P $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r M P S ID <<< "$c"
    f=$(result $M $P $S $ID); rm -f "${f%.json}.claim"
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $CI/scripts/eval_cell.sh $M $P $S $ID $g $N $OUT $LD &
          SLOT[$g:$s]=$!
          log "$M $P $S $ID -> GPU $g slot $s (pid $!)"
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
for c in "${ALL[@]}"; do IFS=: read -r M P S ID <<< "$c"; done_cell $M $P $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then log "${#missing[@]} cells still without results: ${missing[*]}"; exit 1; fi
log "all ${#ALL[@]} cells done"
