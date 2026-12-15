#!/bin/bash
# Run evaluation cells (scripts/eval_cell.sh) from one queue, in the order given, at most PER_GPU processes per GPU,
# only on the GPUs that passed the M0 render check (logs/m0/egl_good_gpus.txt). A cell is done when its result file
# exists; done cells are skipped. A cell without a result after its process exited gets its stale claim removed and is
# run again, up to ATTEMPTS times in all. Same scheme as layout_test/scripts/run_cells.sh.
# Settings (environment): CELL_GROUPS (lib/cells.py groups, in order; not GROUPS, which bash reserves) or CELLS (cell ids), LD (log dir), PER_GPU, ATTEMPTS,
# GPUS (default: the good GPUs), TAG (PROGRESS.md entries only if TAG is set).
# Start: setsid nohup env CELL_GROUPS=... bash $LL/scripts/run_cells.sh >> $LL/logs/<name>.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
LL=$LL_ROOT
LD=${LD:-$LL/logs/eval}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
if [ -n "$GPUS" ]; then read -r -a G_LIST <<< "$GPUS"; else read -r -a G_LIST < $LL/logs/m0/egl_good_gpus.txt; fi
if [ -z "$CELLS" ]; then CELLS=$(cd $LL/lib && python -m cells list ${CELL_GROUPS:?set CELL_GROUPS or CELLS}); fi
read -r -a ALL <<< "$(echo $CELLS)"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {  # title, then one bullet per argument
  [ -n "$TAG" ] || return 0
  { echo; echo "## $(ts) $1 (auto: scripts/run_cells.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $LL/PROGRESS.md
}
result() { (cd $LL/lib && python -m cells result "$1"); }
declare -A RES
for c in "${ALL[@]}"; do RES[$c]=$(result $c); done
declare -A SLOT
log "start: ${#ALL[@]} cells (${CELL_GROUPS:-CELLS list}), GPUs ${G_LIST[*]}, $PER_GPU per GPU, libero_latent $(git -C $LL describe --tags --always --dirty)"
progress "$TAG started" "${#ALL[@]} cells (${CELL_GROUPS:-CELLS list}); GPUs ${G_LIST[*]}, at most $PER_GPU processes per GPU; libero_latent $(git -C $LL describe --tags --always --dirty); logs ${LD#$LL/}/"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do [ -f "${RES[$c]}" ] || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    f=${RES[$c]}; rm -f "${f%.json}.claim"  # the cell's earlier process (if any) has exited
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${G_LIST[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $LL/scripts/eval_cell.sh "$c" $g $LD &
          SLOT[$g:$s]=$!
          log "$c -> GPU $g slot $s (pid $!)"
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
for c in "${ALL[@]}"; do [ -f "${RES[$c]}" ] || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  log "${#missing[@]} cells still without results after $ATTEMPTS attempts: ${missing[*]}"
  progress "$TAG: cells without results" "after $ATTEMPTS attempts: ${missing[*]} (logs ${LD#$LL/}/)"
  exit 1
fi
log "all ${#ALL[@]} cells done"
progress "$TAG finished" "all ${#ALL[@]} cells have their result file under outputs/eval/"
