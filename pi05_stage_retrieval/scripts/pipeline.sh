#!/bin/bash
# Fixed schedule (GOAL.md 8.2, 8.3, 9): four training rounds of two runs (4 GPUs each), then the engineering val,
# then the M4 matrix in section 9.3's order. Training and evaluation never overlap. Every stage writes
# outputs/pipeline/<stage>.done; rerunning the script skips finished stages and resumes unfinished runs (--resume:
# optimizer, step, data stream and random keys continue; finished checkpoints are never overwritten).
#   round 1 B42 / G42, round 2 R42 / K42, round 3 B43 / G43, round 4 R43 / K43
# S (steps) and everything else come from outputs/frozen_plan.json (written by scripts/freeze_plan.py before this).
# Start: setsid nohup bash $PSR/scripts/pipeline.sh >> $PSR/logs/pipeline.log 2>&1 < /dev/null &
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
D=$PSR/outputs/pipeline
mkdir -p $D
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
FP=$PSR/outputs/frozen_plan.json
[ -f $FP ] || { log "no frozen plan"; exit 1; }
S=$(python3 -c "import json; print(json.load(open('$FP'))['train']['steps'])")
export PSR_STEPS=$S
LAST=$((S - 1))
log "pipeline start on $(hostname), pid $$, pgid $(ps -o pgid= $$ | tr -d ' '), S=$S, code $(git -C $PSR/code describe --tags --always --dirty)"

exp_of() { [ $1 = 42 ] && echo run || echo s$1; }
ck_ok() { [ -d $PSR/outputs/checkpoints/$1/$(exp_of $2)/$LAST/params ] && [ -f $PSR/outputs/checkpoints/$1/$(exp_of $2)/$LAST/_CHECKPOINT_METADATA ]; }

train_round() {  # name cfgA seedA cfgB seedB
  local R=$1
  [ -f $D/$R.done ] && { log "$R done before"; return 0; }
  for attempt in 1 2; do
    local pids=()
    if ! ck_ok $2 $3; then bash $PSR/scripts/train.sh $2 $(exp_of $3) $3 "0 1 2 3" --num_train_steps $S --resume & pids+=($!); fi
    if ! ck_ok $4 $5; then bash $PSR/scripts/train.sh $4 $(exp_of $5) $5 "4 5 6 7" --num_train_steps $S --resume & pids+=($!); fi
    log "$R attempt $attempt: ${#pids[@]} runs (${pids[*]})"
    for p in "${pids[@]}"; do wait $p; done
    if ck_ok $2 $3 && ck_ok $4 $5; then touch $D/$R.done; log "$R done"; return 0; fi
    log "$R attempt $attempt: a run has no final checkpoint"
  done
  log "$R failed"; return 1
}

train_round r1_train psr_b 42 psr_g 42 || exit 1
train_round r2_train psr_r 42 psr_k 42 || exit 1
train_round r3_train psr_b 43 psr_g 43 || exit 1
train_round r4_train psr_r 43 psr_k 43 || exit 1
python3 $PSR/scripts/check_training.py --steps $S >> $PSR/logs/check_training.log 2>&1 || { log "training check failed"; exit 1; }
touch $D/train_checked.done

eval_stage() {  # name cell-list
  local N=$1
  [ -f $D/$N.done ] && { log "$N done before"; return 0; }
  log "$N start"
  CELLS="$(python3 $PSR/scripts/cells.py $2)" STEP=$LAST OUT=$PSR/outputs/eval LD=$PSR/logs/eval PER_GPU=${PER_GPU:-3} \
    bash $PSR/scripts/run_cells.sh >> $PSR/logs/cells_$N.log 2>&1
  local rc=$?
  [ $rc -eq 0 ] && touch $D/$N.done && log "$N done" || log "$N exit $rc"
  return $rc
}

mkdir -p $PSR/logs/rd
bash $PSR/scripts/rd_servers.sh start "0 1 2 3 4 5 7" >> $PSR/logs/rd/servers.log 2>&1
# GPU memory / utilisation and compute processes every 30 s during the evaluation (GOAL.md 10: memory, concurrency)
( while true; do t=$(date -u '+%F %T')
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed "s/^/$t,gpu,/" >> $PSR/logs/eval_gpu.csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | sed "s/^/$t,app,/" >> $PSR/logs/eval_gpu.csv
    sleep 30; done ) &
MON=$!
eval_stage val val || exit 1
python3 $PSR/scripts/verify_frozen.py >> $PSR/logs/verify_frozen.log 2>&1 || { log "frozen manifest check failed"; exit 1; }
for st in main train l0 l10 support nofilter nodemo; do eval_stage m4_$st $st || exit 1; done
bash $PSR/scripts/rd_servers.sh stop >> $PSR/logs/rd/servers.log 2>&1
kill $MON 2>/dev/null
log "pipeline done"
