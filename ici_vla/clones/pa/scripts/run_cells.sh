#!/bin/bash
# Run A evaluation cells from one queue (pi0_check GOAL.md 5), in the order given, at most PER_GPU cells per GPU
# (slot s of GPU g uses port 8600 + 10 g + s). Written after $PA/cfo/scripts/run_cells.sh (cf_official official_m1).
#   cell "MODEL:STEP:INSTR:SUITE:ID"        scripts/eval_cell.sh, done when OUT/MODEL/STEP/INSTR/SUITE/task_XX.json
#                                           and task_XX.layout.json exist
#   cell "oc:MODEL:STEP:SUITE"              scripts/official_client_job.sh (official main.py, whole suite), done when
#                                           OC_OUT/MODEL/SUITE.json and SUITE.episodes.json exist
# Done cells are skipped. A cell without results after its process exited gets its stale claim removed and is run
# again, up to ATTEMPTS times in all (1 run + 2 reruns).
# Cells: CELLS="..." or SET=m3 (GOAL.md 5, part A: the two official-client jobs first, then for a32 and a40 the 12
# cells of step 29999 and the 8 of steps 10000 / 20000) or SET=smoke (M1: O2, 2 trials, step-199 checkpoints of the
# speed runs, EXP=speed; results under outputs/smoke).
# Settings (environment): CELLS or SET, N (trials, 50), PER_GPU (3), ATTEMPTS (3), GPUS ("0 1 2 3 4 5 6 7"),
# OUT (outputs/eval), OC_OUT (outputs/eval/official_client), LD (log dir), TAG (if set, start / end entries go to
# PROGRESS.md).
# Start: setsid nohup env SET=m3 TAG=M3 bash $PA/scripts/run_cells.sh >> $PA/logs/m3/run_cells.log 2>&1 < /dev/null &
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
N=${N:-50}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
OUT=${OUT:-$PA/outputs/eval}; OC_OUT=${OC_OUT:-$PA/outputs/eval/official_client}; LD=${LD:-$PA/logs/m3/cells}
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {
  [ -n "$TAG" ] || return 0
  { echo; echo "## $(ts) $1 (auto: scripts/run_cells.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $PA/PROGRESS.md
}
HELD="libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5"   # S1 S2 O1 O2
TRAIN="libero_spatial:6 libero_spatial:4 libero_object:9 libero_object:4"  # TS1 TS2 TO1 TO2
OBJ="libero_object:7 libero_object:5"                                      # O1 O2
m3_cells() {
  local m t s
  echo -n " oc:a32:29999:libero_spatial oc:a32:29999:libero_object"
  for m in a32 a40; do
    for t in $HELD $TRAIN; do echo -n " $m:29999:true:$t"; done
    for t in $OBJ; do echo -n " $m:29999:butter:$t $m:29999:empty:$t"; done
  done
  for s in 20000 10000; do for m in a32 a40; do for t in $HELD; do echo -n " $m:$s:true:$t"; done; done; done
}
smoke_cells() {
  echo -n " a32:199:true:libero_object:5 a32:199:butter:libero_object:5 a32:199:empty:libero_object:5"
  echo -n " a40:199:true:libero_object:5"
}
if [ -z "$CELLS" ]; then
  case $SET in
    m3) CELLS="$(m3_cells)" ;;
    smoke) CELLS="$(smoke_cells)" ;;
    *) echo "set CELLS or SET=m3|smoke" >&2; exit 2 ;;
  esac
fi
read -r -a ALL <<< "$CELLS"
result() {  # oc: OC_OUT/MODEL/SUITE.json; else OUT/MODEL/STEP/INSTR/SUITE/task_XX.json
  if [ $1 = oc ]; then echo $OC_OUT/$2/$4.json
  else echo $OUT/$1/$2/$3/$4/task_$(printf %02d $5).json; fi
}
done_cell() {
  local f; f=$(result "$@")
  if [ $1 = oc ]; then [ -f "$f" ] && [ -f "${f%.json}.episodes.json" ]; else [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; fi
}
launch() {  # cell fields, gpu, slot
  if [ $1 = oc ]; then bash $PA/scripts/official_client_job.sh $2 $3 $4 $5 $6 $N $OC_OUT $LD
  else bash $PA/scripts/eval_cell.sh $1 $2 $3 $4 $5 $6 $7 $N $OUT $LD; fi
}
busy_on() {  # number of pc_serve servers on GPU g (any driver): ports 8600 + 10 g + 0..9
  local g=$1 n=0 p c
  for p in /proc/[0-9]*; do
    c=$( { tr '\0' ' ' < $p/cmdline; } 2>/dev/null ) || continue
    case "$c" in *"-m pc_serve "*"--port 86${g}"[0-9]*) n=$((n + 1)) ;; esac
  done
  echo $n
}
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, PA $(git -C $PA describe --tags --always --dirty)"
progress "${TAG:-run_cells} started" "${#ALL[@]} cells (${SET:-CELLS list}), $N trials each; GPUs ${GPUS[*]}, at most $PER_GPU cells per GPU; PA $(git -C $PA describe --tags --always --dirty)"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r A B C D E <<< "$c"; done_cell $A $B $C $D $E || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r A B C D E <<< "$c"
    f=$(result $A $B $C $D $E); [ $A = oc ] || rm -f "${f%.json}.claim"  # the cell's earlier process (if any) has exited
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if { [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; } && [ "$(busy_on $g)" -lt $PER_GPU ]; then
          if [ $A = oc ]; then launch $A $B $C $D $g $s & else launch $A $B $C $D $E $g $s & fi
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
for c in "${ALL[@]}"; do IFS=: read -r A B C D E <<< "$c"; done_cell $A $B $C $D $E || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  log "${#missing[@]} cells still without results after $ATTEMPTS attempts: ${missing[*]}"
  progress "${TAG:-run_cells}: cells without results" "after $ATTEMPTS attempts: ${missing[*]}"
  exit 1
fi
log "all ${#ALL[@]} cells done"
progress "${TAG:-run_cells} finished" "all ${#ALL[@]} cells have their result files"
