#!/bin/bash
# Run cells of our protocol (scripts/eval_cell.sh: one server + one client each) from one queue, in the order given, at
# most PER_GPU cells per GPU (slot s of GPU g uses port 8100 + 10 g + s), only the GPUs of logs/m0/egl_good_gpus.txt
# (or GPUS). Written after layout_test/scripts/run_cells.sh (read only). A cell is done when task_XX.json and
# task_XX.layout.json exist; done cells are skipped. A cell without results after its process exited gets its stale
# claim removed and is run again, up to ATTEMPTS times in all (1 run + 2 reruns).
# Cells: CELLS="run:cond:suite:id ..." or SET=m2a (GOAL.md 4.1: run1/2/3 with the colour fix and run1 without, both
# suites, then the repeat of run1 O2 with the fix), SET=m2b (4.2: 22 perturbation, 4 render, 20 demo-part cells, then
# the none_repeat cell of O2), SET=m2 (m2a then m2b) or SET=t2 (4.3: the 22 perturbation cells for run2 and run3).
# M2a jobs are cells "m2a:<run>_<render>[_repeat]:<suite>:<all|k>" (scripts/m2a_job.sh), done when
# outputs/eval/m2a/<name>/<suite>[_unseen<k>].json and its .episodes.json exist.
# Results: run1 -> outputs/eval/official/<cond>/<suite>/, run2 / run3 -> outputs/eval/official_<run>/...
# Settings (environment): CELLS or SET, N (trials, 50), PER_GPU (3), ATTEMPTS (3), GPUS, LD (log dir), TAG (if set,
# start / end entries go to PROGRESS.md). A slot is used only while the GPU has fewer than PER_GPU policy servers of any
# driver (busy_on counts serve_official / serve_ext processes by port), so it can share the GPUs with the extension's
# queue without exceeding PER_GPU pairs per GPU.
# Start: setsid nohup env SET=m2b bash $CO/scripts/run_cells.sh >> $CO/logs/run_cells_m2b.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
N=${N:-50}; PER_GPU=${PER_GPU:-3}; ATTEMPTS=${ATTEMPTS:-3}
if [ -n "$GPUS" ]; then read -r -a GPUS <<< "$GPUS"; else read -r -a GPUS < $CO/logs/m0/egl_good_gpus.txt; fi
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {
  [ -n "$TAG" ] || return 0
  { echo; echo "## $(ts) $1 (auto: scripts/run_cells.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $CO/PROGRESS.md
}
HELD="libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5"
ALL6="$HELD libero_object:9 libero_object:4"
perturb_cells() {  # run -> the 22 perturbation cells (none / shift5 / shift10 on 6 tasks, swap on the 4 Object tasks)
  local r=$1 t s
  for t in $ALL6; do s=${t%%:*}
    for p in none shift5 shift10 $([ $s = libero_object ] && echo swap); do echo -n " $r:$p:$t"; done
  done
}
m2a_cells() {
  local n s
  for n in run1_colorspace_linear run2_colorspace_linear run3_colorspace_linear run1_default; do
    for s in libero_spatial libero_object; do echo -n " m2a:$n:$s:all"; done
  done
  echo -n " m2a:run1_colorspace_linear_repeat:libero_object:0"
}
m2b_cells() {
  local t d
  perturb_cells run1
  for t in $HELD; do echo -n " run1:render_default:$t"; done
  for d in images states actions states_actions all; do for t in $HELD; do echo -n " run1:parts_$d:$t"; done; done
  echo -n " run1:none_repeat:libero_object:5"
}
if [ -z "$CELLS" ]; then
  case $SET in
    m2a) CELLS="$(m2a_cells)" ;;
    m2b) CELLS="$(m2b_cells)" ;;
    m2) CELLS="$(m2a_cells) $(m2b_cells)" ;;
    t2) CELLS="$(perturb_cells run2) $(perturb_cells run3)" ;;
    *) echo "set CELLS or SET=m2a|m2b|m2|t2" >&2; exit 2 ;;
  esac
fi
read -r -a ALL <<< "$CELLS"
out_root() { case $1 in run1) echo $CO/outputs/eval/official ;; m2a) echo $CO/outputs/eval/m2a ;; *) echo $CO/outputs/eval/official_$1 ;; esac; }
log_dir() { [ -n "$LD" ] && echo $LD || case $1 in run1) echo $CO/logs/m2b ;; m2a) echo $CO/logs/m2a ;; *) echo $CO/logs/t2 ;; esac; }
result() {  # m2a: outputs/eval/m2a/<name>/<suite>[_unseen<k>].json; else <out_root>/<cond>/<suite>/task_XX.json
  if [ $1 = m2a ]; then [ $4 = all ] && echo $CO/outputs/eval/m2a/$2/$3.json || echo $CO/outputs/eval/m2a/$2/${3}_unseen$4.json
  else echo $(out_root $1)/$2/$3/task_$(printf %02d $4).json; fi
}
done_cell() {
  local f; f=$(result "$@")
  if [ $1 = m2a ]; then [ -f "$f" ] && [ -f "${f%.json}.episodes.json" ]; else [ -f "$f" ] && [ -f "${f%.json}.layout.json" ]; fi
}
launch() {  # cell fields, gpu, slot
  if [ $1 = m2a ]; then bash $CO/scripts/m2a_job.sh $2 $3 $4 $5 $6 $N $(out_root m2a) $(log_dir m2a)
  else bash $CO/scripts/eval_cell.sh $1 $2 $3 $4 $5 $6 $N $(out_root $1) $(log_dir $1); fi
}
busy_on() {  # policy servers on GPU $1 from any driver (ports 8100 + 10 g + s here, 8300 + 10 g + s in the extension)
  pgrep -af "serve_(official|ext) --run" | grep -oE -- "--port [0-9]+" | awk -v g=$1 \
    '{p = $2; x = (p >= 8300) ? int((p - 8300) / 10) : int((p - 8100) / 10); if (x == g) n++} END {print n + 0}'
}
declare -A SLOT
log "start: ${#ALL[@]} cells, $N trials, GPUs ${GPUS[*]}, $PER_GPU per GPU, CO $(git -C $CO describe --tags --always --dirty)"
progress "${TAG:-run_cells} started" "${#ALL[@]} cells (${SET:-CELLS list}), $N trials each; GPUs ${GPUS[*]}, at most $PER_GPU cells per GPU; CO $(git -C $CO describe --tags --always --dirty)"
for attempt in $(seq 1 $ATTEMPTS); do
  todo=()
  for c in "${ALL[@]}"; do IFS=: read -r R C S ID <<< "$c"; done_cell $R $C $S $ID || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && break
  log "attempt $attempt: ${#todo[@]} cells to run"
  for c in "${todo[@]}"; do
    IFS=: read -r R C S ID <<< "$c"
    f=$(result $R $C $S $ID); [ $R = m2a ] || rm -f "${f%.json}.claim"  # the cell's earlier process (if any) has exited
    while true; do
      for s in $(seq 0 $((PER_GPU - 1))); do for g in "${GPUS[@]}"; do
        pid=${SLOT[$g:$s]}
        if { [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; } && [ "$(busy_on $g)" -lt "$PER_GPU" ]; then
          launch $R $C $S $ID $g $s &
          SLOT[$g:$s]=$!
          log "$R $C $S $ID -> GPU $g slot $s (pid $!)"
          sleep 8  # the cell's server is a process (and counts in busy_on) within a few seconds
          continue 4  # next cell (levels: for g, for s, while, for c)
        fi
      done; done
      sleep 15
    done
  done
  wait
done
missing=()
for c in "${ALL[@]}"; do IFS=: read -r R C S ID <<< "$c"; done_cell $R $C $S $ID || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  log "${#missing[@]} cells still without results after $ATTEMPTS attempts: ${missing[*]}"
  progress "${TAG:-run_cells}: cells without results" "after $ATTEMPTS attempts: ${missing[*]}"
  exit 1
fi
log "all ${#ALL[@]} cells done"
progress "${TAG:-run_cells} finished" "all ${#ALL[@]} cells have task_XX.json and task_XX.layout.json"
