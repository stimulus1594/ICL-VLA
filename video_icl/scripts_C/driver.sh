#!/bin/bash
# Machine C, C-M4 .. C-M6 without supervision (GOAL.md 11): vid_a_robot (GPUs 0-3) and vid_b_robot (GPUs 4-7), seed 42.
# Markers logs/C/m<N>.done make the driver restartable. Stops (exit 1) and writes PROGRESS_C.md when a check fails.
# Start: setsid nohup bash $VID_ROOT/scripts_C/driver.sh >> $VID_ROOT/logs/C/driver.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V=$VID_ROOT; LC=$V/logs/C; R=$V/outputs/report
mkdir -p $LC $R
cd $V/code
CFGS="vid_a_robot vid_b_robot"
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() { { echo; echo "## $(ts) $1 (auto: scripts_C/driver.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $V/PROGRESS_C.md; }
fail() { log "STOP: $*"; progress "driver stopped" "$*"; exit 1; }
alive() { [ -r /proc/$1/cmdline ] && tr '\0' ' ' < /proc/$1/cmdline | grep -q -- "$2"; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
running() { alive "$(cat $1 2>/dev/null)" "$2"; }
gpus_of() { [ $1 = vid_a_robot ] && echo 0,1,2,3 || echo 4,5,6,7; }
mid_gpu() { [ $1 = vid_a_robot ] && echo 3 || echo 7; }
CKd() { echo $V/outputs/checkpoints/$1/s42; }
EVd() { echo $V/outputs/eval/$1/s42; }
EVG=0,1,3,4,5,6,7   # GPU 2 gives blank EGL images when several evaluation processes start on it (PROGRESS_C.md)
runeval() {  # vid_eval run with the arguments given; up to 3 passes (finished cells are skipped, failed ones retried)
  local out="" prev=""
  for a in "$@"; do [ "$prev" = --out_root ] && out=$a; prev=$a; done
  for t in 1 2 3; do
    # claim files of crashed processes (no result json) would make the next pass skip those cells; nothing else runs here
    for f in $(find $out -name 'task_*.claim' 2>/dev/null); do [ -f ${f%.claim}.json ] || rm -f $f; done
    python -m contextflow.vid_eval run "$@"
    sleep 30
  done
}
final_ok() { [ -d $(CKd $1)/19999/params ]; }

# ---- M4 ----
if [ ! -f $LC/m4.done ]; then
  for c in $CFGS; do
    if ! final_ok $c && ! running $LC/../$c/s42/train.pid contextflow.train; then
      log "start training $c on GPUs $(gpus_of $c)"; bash $V/scripts_C/train.sh $c $(gpus_of $c)
    fi
  done
  progress "C-M4 trainings running" "vid_a_robot s42 on GPUs 0-3, vid_b_robot s42 on GPUs 4-7; logs logs/<cfg>/s42/train.log; checkpoints outputs/checkpoints/<cfg>/s42"
  restarts=0
  while true; do
    sleep 300
    for c in $CFGS; do
      P=$V/logs/$c/s42
      if ! final_ok $c && ! running $P/train.pid contextflow.train; then
        restarts=$((restarts + 1)); [ $restarts -gt 3 ] && fail "$c training died more than 3 times, see logs/$c/s42/train.log"
        log "$c not running and no step 19999; restart $restarts"; tail -5 $P/train.log
        progress "C-M4 $c restarted" "process exited before step 19999 (restart $restarts, --resume)"
        sleep 60; bash $V/scripts_C/train.sh $c $(gpus_of $c)
      fi
      g=$(mid_gpu $c); E=$(EVd $c)
      if [ -d $(CKd $c)/10000/params ] && [ ! -f $P/mid.started ] && [ "$(free_mb $g)" -gt 20000 ]; then
        touch $P/mid.started
        ( sleep 120
          python -m contextflow.vid_eval run --config $c --checkpoint $(CKd $c)/10000 --out_root $E/mid_10000 \
            --log_dir $P/eval_mid_10000 --conds r4,r6 --tasks TS1,TO1,S1,O1 --num_trials 10 --gpus $g --per_gpu 2 > $P/mid_10000.log 2>&1
          python -m contextflow.vid_eval table --out_root $E/mid_10000 --conds r4,r6 --tasks TS1,TO1,S1,O1 --num_trials 10 > $E/mid_10000/table.md 2>&1
          touch $E/mid_10000/done ) &
        log "8.7 check of $c started on GPU $g"
      fi
      if [ -f $E/mid_10000/done ] && [ ! -f $P/mid.reported ]; then
        touch $P/mid.reported
        progress "C-M4 8.7 check of $c at step 10000 (10 trials per cell, not a formal result)" "$(tr '\n' ' ' < $E/mid_10000/table.md)" "files outputs/eval/$c/s42/mid_10000/"
      fi
    done
    if final_ok vid_a_robot && final_ok vid_b_robot && ! running $V/logs/vid_a_robot/s42/train.pid contextflow.train \
       && ! running $V/logs/vid_b_robot/s42/train.pid contextflow.train \
       && [ -f $V/logs/vid_a_robot/s42/mid.reported ] && [ -f $V/logs/vid_b_robot/s42/mid.reported ]; then break; fi
  done
  progress "C-M4 trainings finished" "$(python $V/scripts_A/trainlog.py summary $V/logs/vid_a_robot/s42/train.log $V/logs/vid_b_robot/s42/train.log | python -c "
import json, sys
for s in json.load(sys.stdin):
    print(f\"{s['log'].split('/')[-3]}: loss {s['first']['loss']:.3f} (step {s['first']['step']}) -> {s['last']['loss']:.3f} (step {s['last']['step']}), median {s['median_step_time_s']:.2f} s/step, peak {s['peak_mem_gb']:.1f} GB;\", end=' ')
")"
  touch $LC/m4.done
fi

# ---- M5 ----
if [ ! -f $LC/m5.done ]; then
  for c in $CFGS; do
    g=$(echo $(gpus_of $c) | cut -d, -f1); E=$(EVd $c)
    [ -f $E/probe.json ] || CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
      python -m contextflow.vid_probe --config $c --checkpoint $(CKd $c)/19999 --out $E/probe.json > $V/logs/$c/s42/probe.log 2>&1 &
  done
  wait
  for c in $CFGS; do [ -f $(EVd $c)/probe.json ] || fail "probe of $c failed, see logs/$c/s42/probe.log"; done
  progress "C-M5 probe done" "outputs/eval/vid_a_robot/s42/probe.json, outputs/eval/vid_b_robot/s42/probe.json"
  for c in $CFGS; do
    runeval --config $c --checkpoint $(CKd $c)/19999 --out_root $(EVd $c)/train --log_dir $V/logs/$c/s42/eval_train \
      --conds r1,r4,r6 --tasks train --gpus $EVG --per_gpu 2 >> $V/logs/$c/s42/eval_train.log 2>&1
  done
  gate_line=""; bad=""
  for c in $CFGS; do
    E=$(EVd $c)
    python -m contextflow.vid_eval check --config $c --checkpoint $(CKd $c)/19999 --out_root $E/train --conds r1,r4,r6 \
      --tasks train --out $R/check_${c}_s42_train.json > $V/logs/$c/s42/check_train.txt 2>&1
    python -m contextflow.vid_eval table --out_root $E/train --conds r1,r4,r6 --tasks train > $E/train/table.md
    n=$(ls $E/train/r1/*/task_*.json 2>/dev/null | wc -l)
    k=$(python -c "
import glob, json
print(sum(json.load(open(f))['num_success'] for f in glob.glob('$E/train/r1/*/task_*.json')))")
    gate_line="$gate_line $c r1 $k/200;"
    [ "$n" = 4 ] || fail "gate $c: only $n of 4 r1 result files"
    [ "$k" -ge 140 ] || bad="$bad $c($k/200)"
  done
  [ -z "$bad" ] || fail "C-M5 gate failed (r1 on the training tasks < 140/200 = 70%):$bad. GOAL.md 12: investigate; if the cause is not found, ask the user. Gate line:$gate_line"
  progress "C-M5 training-task gate passed" "$gate_line tables outputs/eval/<cfg>/s42/train/table.md; checks outputs/report/check_<cfg>_s42_train.json"
  touch $LC/m5.done
fi

# ---- M6 ----
C6=r1,r2,r3,r4,r5,r6
if [ ! -f $LC/m6.done ]; then
  for c in $CFGS; do
    runeval --config $c --checkpoint $(CKd $c)/19999 --out_root $(EVd $c)/held --log_dir $V/logs/$c/s42/eval_held \
      --conds $C6 --tasks held --gpus $EVG --per_gpu 3 >> $V/logs/$c/s42/eval_held.log 2>&1
  done
  probs=0
  for c in $CFGS; do
    E=$(EVd $c)
    python -m contextflow.vid_eval check --config $c --checkpoint $(CKd $c)/19999 --out_root $E/held --conds $C6 --tasks held \
      --out $R/check_${c}_s42_held.json > $V/logs/$c/s42/check_held.txt 2>&1
    p=$(python -c "import json; print(len(json.load(open('$R/check_${c}_s42_held.json'))['problems']))")
    probs=$((probs + p))
    python -m contextflow.vid_eval table --out_root $E/held --conds $C6 --tasks held > $E/held/table.md
  done
  [ $probs = 0 ] || fail "C-M6 protocol check found $probs problems, see outputs/report/check_*_s42_held.json"
  progress "C-M6 evaluations done" "vid_a_robot: $(tr '\n' ' ' < $(EVd vid_a_robot)/held/table.md)" "vid_b_robot: $(tr '\n' ' ' < $(EVd vid_b_robot)/held/table.md)" "protocol checks 0 problems"
  touch $LC/m6.done
fi
log "C-M6 done"
