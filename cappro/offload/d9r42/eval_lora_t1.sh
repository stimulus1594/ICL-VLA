#!/bin/bash
# GOAL_offload.md 6, role A: stage eval_lora_t1 of r5hcz's driver, run from $OF/code on d9r42.
# The commands are those of contextflow/cappro_pipeline.py at cappro_m3 (evaluate(), eval_stage(), STAGES lines
# 83-126): two `vid_eval run` jobs in parallel (held p1 on GPUs 0-3, train p1 on GPUs 4-7, 3 processes per GPU),
# then `vid_eval check` for both. Differences from the driver:
#   - it first waits until no pi05lora_l36 trainer (exp run) is running, and only evaluates if checkpoint 29999 is
#     complete (_CHECKPOINT_METADATA and params exist), as the driver does after train();
#   - the check logs go to $OF/logs/ (the driver writes $CP/logs/m5/check_*, which GOAL_offload.md 2 does not list);
#   - it never writes a stage marker (the claim markers already exist).
# Start: setsid nohup bash $OF/eval_lora_t1.sh >> $OF/logs/eval_lora_t1.log 2>&1 < /dev/null &
set -u
source /high_perf_store3/users/fuhu/zero-wam/cappro/offload/d9r42/env.sh
cd "$OF/code" || exit 1
PY=$ICL_ENV/bin/python
CONFIG=pi05lora_l36
STEP=29999
CK=$CP_ROOT/checkpoints/$CONFIG/run/$STEP

log() { echo "$(date -u '+%F %T') [$(hostname)] $*"; }

trainers() {
  for d in /proc/[0-9]*; do
    c=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    case "$c" in *"-m contextflow.cappro_train --config $CONFIG --exp_name run "*) echo "${d#/proc/}" ;; esac
  done
}

log "eval_lora_t1 waiter start, pid $$"
while [ -n "$(trainers)" ]; do sleep 60; done
log "no $CONFIG trainer running"
if [ ! -e "$CK/_CHECKPOINT_METADATA" ] || [ ! -d "$CK/params" ]; then
  log "checkpoint $CK incomplete: training stopped before step $STEP; not evaluating"
  exit 2
fi

pids=()
for spec in "held 0,1,2,3" "train 4,5,6,7"; do
  set -- $spec
  TS=$1 GPUS=$2
  cmd=("$PY" -m contextflow.vid_eval run --policy cappro --config $CONFIG --checkpoint "$CK"
       --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --log_dir "$CP_ROOT/logs/m5/${CONFIG}_${STEP}_$TS"
       --conds p1 --tasks $TS --gpus $GPUS --per_gpu 3)
  log "start ${cmd[*]:3}"
  "${cmd[@]}" >> "$CP_ROOT/logs/m5/${CONFIG}_${STEP}_$TS.log" 2>&1 < /dev/null &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=1
done
log "vid_eval run finished (any failed: $rc)"

for TS in held train; do
  out=$CP_ROOT/outputs/report/check_${CONFIG}_${STEP}_$TS.json
  cmd=("$PY" -m contextflow.vid_eval check --policy cappro --config $CONFIG --checkpoint "$CK"
       --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --conds p1 --tasks $TS --out "$out")
  log "run ${cmd[*]:3}"
  "${cmd[@]}" >> "$OF/logs/check_${CONFIG}_${STEP}_$TS.log" 2>&1 < /dev/null
  log "check $CONFIG $STEP $TS p1: $("$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['files'], 'files,', len(r['problems']), 'problems')" "$out")"
  "$PY" -m contextflow.vid_eval table --out_root "$CP_ROOT/outputs/eval/$CONFIG/$STEP/$TS" --conds p1 --tasks $TS
done
log "eval_lora_t1 waiter done"
