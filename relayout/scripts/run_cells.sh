#!/bin/bash
# Run evaluation cells (scripts/eval_cell.sh) from one queue, at most PER_GPU processes per GPU (layout_test's
# run_cells.sh, adapted). A cell is done when task_XX.json and task_XX.layout.json exist; done cells are skipped; a cell
# without results after its process exited is retried, up to ATTEMPTS times.
# Cells: CELLS="model:perturb:suite:id ..." or MODELS="..." (per model: held-out S1 S2 O1 O2, then training TO1 TO2 unless
# HELD_ONLY=1; perturbations none shift5 shift10, plus swap on Object tasks; PERTURBS overrides the list).
# Settings: N (trials, 50), OUT, LD, GPUS ("0 1 ... 7"), PER_GPU (3), ATTEMPTS (3).
# Start: setsid nohup env MODELS=... bash $RL/scripts/run_cells.sh >> $RL/logs/<name>.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
N=${N:-50}; OUT=${OUT:-$RL/outputs/eval}; LD=${LD:-$RL/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
tasks_of() {
  local held="libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5" train="libero_object:9 libero_object:4"
  if [ "$HELD_ONLY" = 1 ]; then echo $held; else echo $held $train; fi
}
if [ -z "$CELLS" ]; then
  for M in ${MODELS:?set CELLS or MODELS}; do for T in $(tasks_of $M); do
    S=${T%%:*}
    if [ -n "$PERTURBS" ]; then PL="$PERTURBS"; else PL="none shift5 shift10 $([ $S = libero_object ] && echo swap)"; fi
    for P in $PL; do
      [ $P = swap ] && [ $S != libero_object ] && continue
      CELLS="$CELLS $M:$P:$T"
    done
  done; done
fi
read -r -a ALL <<< "$CELLS"
result() { echo $OUT/$1/$2/$3/task_$(printf %02d $4).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, layout_eval $(git -C $RL/layout_lib describe --tags --always --dirty), code $(git -C $RL/code describe --tags --always --dirty)"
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
          bash $RL/scripts/eval_cell.sh $M $P $S $ID $g $N $OUT $LD &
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
