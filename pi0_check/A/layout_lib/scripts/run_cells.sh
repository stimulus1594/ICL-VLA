#!/bin/bash
# Run layout_test evaluation cells (scripts/eval_cell.sh) from one queue, in the order given, at most PER_GPU processes
# per GPU, only the GPUs that passed the M0 render check (logs/m0/egl_good_gpus.txt). A cell is done when both
# task_XX.json and task_XX.layout.json exist; done cells are skipped. A cell without its results after its process
# exited gets its stale claim removed and is run again, up to ATTEMPTS times in all.
# Cells: CELLS="model:perturb:suite:id ..." or, if CELLS is empty, every cell of GOAL.md section 6 for the models in
# MODELS (in that order; per model the held-out tasks S1 S2 O1 O2 then the training tasks TO1 TO2; perturbations none
# shift5 shift10, plus swap on the Object tasks).
# Settings (environment): CELLS or MODELS, N (trials), OUT, LD (log dir), PER_GPU, ATTEMPTS, TAG (PROGRESS.md entries
# only if TAG is set).
# Start: setsid nohup env MODELS=... bash $LT/scripts/run_cells.sh >> $LT/logs/<name>.log 2>&1 < /dev/null &
LT=/high_perf_store3/users/fuhu/zero-wam/layout_test
N=${N:-50}; OUT=${OUT:-$LT/outputs/eval}; LD=${LD:-$LT/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS < $LT/logs/m0/egl_good_gpus.txt
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {  # title, then one bullet per argument
  [ -n "$TAG" ] || return 0
  { echo; echo "## $(ts) $1 (auto: scripts/run_cells.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $LT/PROGRESS.md
}
tasks_of() {  # model -> suite:id list
  local held="libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5" train="libero_object:9 libero_object:4"
  case $1 in
    b1) echo $held ;;
    b0) echo $train ;;
    *) echo $held $train ;;
  esac
}
if [ -z "$CELLS" ]; then
  for M in ${MODELS:?set CELLS or MODELS}; do for T in $(tasks_of $M); do
    S=${T%%:*}
    for P in none shift5 shift10 $([ $S = libero_object ] && echo swap); do CELLS="$CELLS $M:$P:$T"; done
  done; done
fi
read -r -a ALL <<< "$CELLS"
result() { echo $OUT/$1/$2/$3/task_$(printf %02d $4).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, layout_eval $(git -C $LT describe --tags --always --dirty)"
progress "$TAG started" "${#ALL[@]} cells ($( [ -n "$MODELS" ] && echo "models $MODELS" || echo "CELLS list")), $N trials each; GPUs ${GPUS[*]}, at most $PER_GPU processes per GPU; layout_eval $(git -C $LT describe --tags --always --dirty); results ${OUT#$LT/}/, logs ${LD#$LT/}/"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r M P S ID <<< "$c"; done_cell $M $P $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r M P S ID <<< "$c"
    f=$(result $M $P $S $ID); rm -f "${f%.json}.claim"  # the cell's earlier process (if any) has exited
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $LT/scripts/eval_cell.sh $M $P $S $ID $g $N $OUT $LD &
          SLOT[$g:$s]=$!
          log "$M $P $S $ID -> GPU $g slot $s (pid $!)"
          sleep 2
          continue 4  # next cell (levels: for g, for s, while, for c)
        fi
      done; done
      sleep 15
    done
  done
  wait
done
missing=()
for c in "${ALL[@]}"; do IFS=: read -r M P S ID <<< "$c"; done_cell $M $P $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  log "${#missing[@]} cells still without results after $ATTEMPTS attempts: ${missing[*]}"
  progress "$TAG: cells without results" "after $ATTEMPTS attempts: ${missing[*]} (logs ${LD#$LT/}/)"
  exit 1
fi
log "all ${#ALL[@]} cells done"
progress "$TAG finished" "all ${#ALL[@]} cells have task_XX.json and task_XX.layout.json under ${OUT#$LT/}/"
