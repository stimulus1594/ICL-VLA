#!/bin/bash
# Run extension cells (scripts/eval_cell.sh) from one queue, at most PER_GPU per GPU (the main task's GPUs of
# $CO/logs/m0/egl_good_gpus.txt, or GPUS). Written after $CO/scripts/run_cells.sh (official_m1). A cell is done when
# task_XX.json and task_XX.layout.json exist; done cells are skipped; up to ATTEMPTS runs per cell.
# Cells: CELLS="cond:suite:id ..." or SET=identity (arrays_identity O2), SET=rest (the other 30 cells of GOAL_EXT.md
# section 4), SET=smoke (X1 smoke: rt_shift10 O2 2 trials, no_prompt / no_demo / demo_ep2 O2 1 trial; N per cell).
# Settings: CELLS or SET, N (50), PER_GPU (3), ATTEMPTS (3), GPUS, OUT ($CO/outputs/eval/ext), LD ($CO/logs/ext/cells).
# Start: setsid nohup env SET=rest bash $EXT/scripts/run_cells.sh >> $CO/logs/ext/run_cells_rest.log 2>&1 < /dev/null &
EXT=/high_perf_store3/users/fuhu/zero-wam/cf_official/ext
CO=$(dirname $EXT)
N=${N:-50}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
OUT=${OUT:-$CO/outputs/eval/ext}; LD=${LD:-$CO/logs/ext/cells}
if [ -n "$GPUS" ]; then read -r -a GPUS <<< "$GPUS"; else read -r -a GPUS < $CO/logs/m0/egl_good_gpus.txt; fi
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
HELD="libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5"
if [ -z "$CELLS" ]; then
  case $SET in
    identity) CELLS="arrays_identity:libero_object:5" ;;
    rest)
      for c in rt_none rt_shift5 rt_shift10; do for t in $HELD; do CELLS="$CELLS $c:$t"; done; done
      CELLS="$CELLS rt_swap:libero_object:7 rt_swap:libero_object:5"
      for c in no_prompt no_demo demo_ep2 demo_ep3; do for t in $HELD; do CELLS="$CELLS $c:$t"; done; done ;;
    *) echo "set CELLS or SET=identity|rest" >&2; exit 2 ;;
  esac
fi
read -r -a ALL <<< "$CELLS"
result() { echo $OUT/$1/$2/task_$(printf %02d $3).json; }
done_cell() { local f; f=$(result "$@"); [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; }
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, EXT $(git -C $EXT describe --tags --always --dirty), out $OUT"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r C S ID <<< "$c"; done_cell $C $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r C S ID <<< "$c"
    f=$(result $C $S $ID); rm -f "${f%.json}.claim"
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
          bash $EXT/scripts/eval_cell.sh $C $S $ID $g $s $N $OUT $LD &
          SLOT[$g:$s]=$!
          log "$C $S $ID -> GPU $g slot $s (pid $!)"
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
for c in "${ALL[@]}"; do IFS=: read -r C S ID <<< "$c"; done_cell $C $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then log "${#missing[@]} cells still without results: ${missing[*]}"; exit 1; fi
log "all ${#ALL[@]} cells done"
