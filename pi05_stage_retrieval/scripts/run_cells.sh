#!/bin/bash
# Run evaluation cells (scripts/eval_cell.sh) from one queue, at most PER_GPU processes per GPU (copied from
# ctx_index/scripts/run_cells.sh, roots changed; cells carry their init offset and trial count). A cell is done when
# task_XX.json and task_XX.layout.json exist; done cells are skipped; a cell without results after its process exited
# is retried, up to ATTEMPTS times. GPU 6 is not used for rendering (M0: unstable EGL frames).
# Cells: CELLS="cell:perturb:suite:id:init:n ..." (scripts/cells.py prints the lists).
# Settings: OUT, LD, GPUS ("0 1 2 3 4 5 7"), PER_GPU (3), ATTEMPTS (3), STEP (checkpoint step of the real runs).
# Start: setsid nohup env CELLS="..." STEP=19999 bash $PSR/scripts/run_cells.sh >> $PSR/logs/<name>.log 2>&1 < /dev/null &
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
OUT=${OUT:-$PSR/outputs/eval}; LD=${LD:-$PSR/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 7}"
for d in "$OUT" "$LD"; do case $d in $PSR/*) ;; *) echo "output / log directory $d is not under $PSR" >&2; exit 2 ;; esac; done
export STEP
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
read -r -a ALL <<< "${CELLS:?set CELLS}"
result() { echo $OUT/$1/$2/$3/task_$(printf %02d $4).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start: ${#ALL[@]} cells, GPUs ${GPUS[*]}, $PER_GPU per GPU, STEP=$STEP, layout_eval $(git -C $PSR/layout_lib describe --tags --always --dirty), code $(git -C $PSR/code describe --tags --always --dirty)"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r M P S ID I N <<< "$c"; done_cell $M $P $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r M P S ID I N <<< "$c"
    f=$(result $M $P $S $ID); rm -f "${f%.json}.claim"
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $PSR/scripts/eval_cell.sh $M $P $S $ID $g $N $I $OUT $LD &
          SLOT[$g:$s]=$!
          log "$M $P $S $ID init $I+$N -> GPU $g slot $s (pid $!)"
          sleep 2
          continue 4
        fi
      done; done
      sleep 10
    done
  done
  wait
done
missing=()
for c in "${ALL[@]}"; do IFS=: read -r M P S ID I N <<< "$c"; done_cell $M $P $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then log "${#missing[@]} cells still without results: ${missing[*]}"; exit 1; fi
log "all ${#ALL[@]} cells done"
