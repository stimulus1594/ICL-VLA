#!/bin/bash
# Run recorded evaluation cells (scripts/eval_cell.sh) from one queue, at most PER_GPU processes per GPU. Copied from
# pi0_check/B/scripts/run_cells.sh (not called, not sourced); changes: vlm_critic/A paths, GPUs 0-6 by default (GPU 7 is
# kept for the zero-shot environment during M1, GOAL.md 4.2), a cell is done when task_XX.json, task_XX.layout.json and
# task_XX.rec.json exist. Done cells are skipped; a cell without results after its process exited is run again, at most
# twice (ATTEMPTS 3 = first run + 2 reruns).
# Cells: CELLS="b0:10000:true:libero_object:7 ..." (python scripts/cells.py <list>)
# Settings: N (trials, 50), OUT (vlm_critic/A/data/rollouts), LD (vlm_critic/A/logs/rollouts), GPUS ("0 1 ... 6"),
# PER_GPU (3), ATTEMPTS (3).
# Start: setsid nohup env CELLS="..." bash $VA/clones/vc_rec/scripts/run_cells.sh >> $VA/logs/<name>.log 2>&1 < /dev/null &
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # eval_cell.sh of the same (frozen) clone
N=${N:-50}; OUT=${OUT:-$VA/data/rollouts}; LD=${LD:-$VA/logs/rollouts}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6}"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
read -r -a ALL <<< "${CELLS:?set CELLS}"
result() { echo $OUT/$1/$2/$3/$4/task_$(printf %02d $5).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ] && [ -f "${f%.json}.rec.json" ]; }
declare -A SLOT
log "start on $(hostname): ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, layout_eval $(git -C $VA/clones/layout_lib describe --tags --always --dirty), code $(git -C $VA/clones/pb_code describe --tags --always --dirty), vc $(git -C $HERE/.. describe --tags --always --dirty) ($HERE)"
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
          bash $HERE/eval_cell.sh $M $ST $I $S $ID $g $N $OUT $LD &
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
