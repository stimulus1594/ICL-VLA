#!/bin/bash
# GOAL_offload.md 5-6, role B on p5wsv: finish stage train_nocap and run stage eval_nocap_t2 of r5hcz's driver, from
# $OF/code. The commands are those of contextflow/cappro_pipeline.py at cappro_m3:
#   train()      (lines 63-80): if the trainer stops before step 29999, resume it with the same command and --resume
#                (3 attempts in all, counting the first run started by hand); a non-finite loss (the trainer logs
#                "non-finite loss" and exits 3) is never retried;
#   eval_stage() (lines 83-117) with the eval_nocap_t2 jobs (lines 132-134): two `vid_eval run` jobs in parallel
#                (held h1,h2,h3 on GPUs 0-5, train h1 on GPUs 6-7, 3 processes per GPU), then `vid_eval check` for both.
# Differences from the driver:
#   - it waits for the trainer that was started by hand (setsid nohup, see PROGRESS_offload_p5wsv.md 3) instead of
#     starting it, and evaluates only if run/29999 has _CHECKPOINT_METADATA and params;
#   - the training log is $OF/logs/train_cappro_l36_nocap.log and the check logs are $OF/logs/check_* (the driver writes
#     $CP/logs/m4/ and $CP/logs/m5/check_*, which GOAL_offload.md 2 does not list);
#   - it never writes a stage marker (the claim markers already exist).
# Start: setsid nohup bash $OF/eval_nocap_t2.sh >> $OF/logs/eval_nocap_t2.log 2>&1 < /dev/null &
set -u
source /high_perf_store3/users/fuhu/zero-wam/cappro/offload/p5wsv/env.sh
cd "$OF_ROOT/code" || exit 1
PY=$ICL_ENV/bin/python
CONFIG=cappro_l36_nocap
STEP=29999
CK=$CP_ROOT/checkpoints/$CONFIG/run/$STEP
TRAIN_LOG=$OF_ROOT/logs/train_$CONFIG.log

log() { echo "$(date -u '+%F %T') [$(hostname)] $*"; }

procs() {  # pids whose command line contains $1
  for d in /proc/[0-9]*; do
    c=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
    case "$c" in *"$1"*) echo "${d#/proc/}" ;; esac
  done
}
trainers() { procs "-m contextflow.cappro_train --config $CONFIG --exp_name run "; }
finished() { [ -e "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ]; }

PIDFILE=$OF_ROOT/logs/eval_nocap_t2.pid
old=$(cat "$PIDFILE" 2>/dev/null)
if [ -n "$old" ] && [ "$old" != "$$" ] && tr '\0' ' ' 2>/dev/null < "/proc/$old/cmdline" | grep -q "eval_nocap_t2.sh"; then
  log "another eval_nocap_t2.sh is running (pid $old); exiting"
  exit 1
fi
echo $$ > "$PIDFILE"

log "eval_nocap_t2 waiter start, pid $$, code $(/usr/bin/git -C "$OF_ROOT/code" describe --tags --always) ($(/usr/bin/git -C "$OF_ROOT/code" rev-parse --short HEAD))"
attempts=1  # the run started by hand
while true; do
  t=$(trainers)
  if [ -n "$t" ]; then
    log "waiting for the $CONFIG trainer (pids $(echo $t))"
    while [ -n "$(trainers)" ]; do sleep 60; done
  fi
  log "no $CONFIG trainer running"
  if finished; then
    log "$CK complete"
    break
  fi
  log "trainer stopped before step $STEP (checkpoints: $(ls "$CP_ROOT/checkpoints/$CONFIG/run" | tr '\n' ' '))"
  if grep -q "non-finite loss" "$TRAIN_LOG"; then
    log "non-finite loss in $TRAIN_LOG: not retrying, not evaluating"
    exit 3
  fi
  if [ "$attempts" -ge 3 ]; then
    log "training failed $attempts times: not evaluating"
    exit 4
  fi
  attempts=$((attempts + 1))
  sleep 30
  log "attempt $attempts: resume >> $TRAIN_LOG"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    "$PY" -m contextflow.cappro_train --config $CONFIG --exp_name run --fsdp_devices 1 --resume \
    >> "$TRAIN_LOG" 2>&1 < /dev/null
  rc=$?
  log "trainer exit $rc"
  if [ "$rc" -eq 3 ]; then
    log "non-finite loss (exit 3): not retrying, not evaluating"
    exit 3
  fi
done

log "GPUs before evaluation: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')"
pids=()
for spec in "held h1,h2,h3 0,1,2,3,4,5" "train h1 6,7"; do
  set -- $spec
  TS=$1 CONDS=$2 GPUS=$3
  cmd=("$PY" -m contextflow.vid_eval run --policy cappro --config $CONFIG --checkpoint "$CK"
       --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --log_dir "$CP_ROOT/logs/m5/${CONFIG}_${STEP}_$TS"
       --conds $CONDS --tasks $TS --gpus $GPUS --per_gpu 3)
  log "start ${cmd[*]:3}"
  "${cmd[@]}" >> "$CP_ROOT/logs/m5/${CONFIG}_${STEP}_$TS.log" 2>&1 < /dev/null &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=1
done
log "vid_eval run finished (any failed: $rc)"

for spec in "held h1,h2,h3" "train h1"; do
  set -- $spec
  TS=$1 CONDS=$2
  out=$CP_ROOT/outputs/report/check_${CONFIG}_${STEP}_$TS.json
  cmd=("$PY" -m contextflow.vid_eval check --policy cappro --config $CONFIG --checkpoint "$CK"
       --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --conds $CONDS --tasks $TS --out "$out")
  log "run ${cmd[*]:3}"
  "${cmd[@]}" >> "$OF_ROOT/logs/check_${CONFIG}_${STEP}_$TS.log" 2>&1 < /dev/null
  log "check $CONFIG $STEP $TS $CONDS: $("$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['files'], 'files,', len(r['problems']), 'problems')" "$out")"
  "$PY" -m contextflow.vid_eval table --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --conds $CONDS --tasks $TS
done
log "eval_nocap_t2 waiter done"
