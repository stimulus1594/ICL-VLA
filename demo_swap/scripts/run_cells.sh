#!/bin/bash
# Run demo_swap evaluation cells (scripts/eval_cell.sh) model by model: every cell of a model has to finish before the
# next model starts. At most PER_GPU processes per GPU, only the GPUs that passed the M0 render check
# (logs/m0/egl_good_gpus.txt). Cells whose result file exists are skipped; a cell without a result after its process
# exited gets its stale claim removed and is run again, up to ATTEMPTS times in all.
# Settings (environment): MODELS, CONDS, TASKS (suite:id ...), N (trials), OUT, LD (log dir), PER_GPU, ATTEMPTS, TAG
# (name used in the log and PROGRESS.md entries; PROGRESS entries only if TAG is set).
# Start: setsid nohup env MODELS=... bash $SW/scripts/run_cells.sh >> $SW/logs/<name>.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/demo_swap/env.sh
SW=$SW_ROOT
MODELS=${MODELS:-"cf_a2_demo_siglip cf_a2"}
CONDS=${CONDS:-"all_task img_mm state_mm act_mm state_act_mm all_mm"}
TASKS=${TASKS:-"libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5"}
N=${N:-50}; OUT=${OUT:-$SW/outputs/eval}; LD=${LD:-$SW/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS < $SW/logs/m0/egl_good_gpus.txt
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {  # title, then one bullet per argument
  [ -n "$TAG" ] || return 0
  { echo; echo "## $(ts) $1 (auto: scripts/run_cells.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $SW/PROGRESS.md
}
result() { echo $OUT/$1/$2/$3/task_$(printf %02d $4).json; }
declare -A SLOT
log "start: models $MODELS, conds $CONDS, tasks $TASKS, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, code $(git -C $SW/code describe --tags --always --dirty)"
for M in $MODELS; do
  progress "$TAG $M started" "cells: conditions $CONDS x tasks $TASKS, $N trials each; GPUs ${GPUS[*]}, at most $PER_GPU processes per GPU; code $(git -C $SW/code describe --tags --always --dirty); results outputs/${OUT#$SW/outputs/}/$M/, logs logs/${LD#$SW/logs/}/"
  for attempt in $(seq 1 $ATTEMPTS); do
    todo=()
    for C in $CONDS; do for T in $TASKS; do
      S=${T%%:*}; ID=${T##*:}; [ -f "$(result $M $C $S $ID)" ] || todo+=("$C $S $ID")
    done; done
    [ ${#todo[@]} -eq 0 ] && break
    log "$M attempt $attempt: ${#todo[@]} cells to run"
    for cell in "${todo[@]}"; do
      read -r C S ID <<< "$cell"
      f=$(result $M $C $S $ID); rm -f "${f%.json}.claim"  # the cell's earlier process (if any) has exited
      while true; do
        for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
          pid=${SLOT[$g:$s]}
          if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
            bash $SW/scripts/eval_cell.sh $M $C $S $ID $g $N $OUT $LD &
            SLOT[$g:$s]=$!
            log "$M $C $S $ID -> GPU $g slot $s (pid $!)"
            sleep 2
            continue 4  # next cell (levels: for g, for s, while, for cell)
          fi
        done; done
        sleep 15
      done
    done
    wait
  done
  missing=()
  for C in $CONDS; do for T in $TASKS; do
    S=${T%%:*}; ID=${T##*:}; [ -f "$(result $M $C $S $ID)" ] || missing+=("$C/$S/$ID")
  done; done
  if [ ${#missing[@]} -gt 0 ]; then
    log "$M: ${#missing[@]} cells still without a result after $ATTEMPTS attempts: ${missing[*]}"
    progress "$TAG $M: cells without a result" "after $ATTEMPTS attempts: ${missing[*]} (logs logs/${LD#$SW/logs/}/)"
  else
    log "$M: all cells done"
    progress "$TAG $M finished" "every cell has its result file under outputs/${OUT#$SW/outputs/}/$M/"
  fi
done
log "done"
