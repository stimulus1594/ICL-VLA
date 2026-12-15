#!/bin/bash
# Machine A, A-M4 (re-entry) .. A-M6. driver3.sh (11-30 18:34) = driver2.sh plus: before every pass of an evaluation run,
# task_XX.claim files without a task_XX.json (left by a crashed process) are removed from A's own result directory, so
# that eval_libero does not skip those cells for 6 hours. driver2.sh replaced driver.sh from 11-30 17:01 on, adding
#   - no second "A-M4 trainings running" entry when re-entering M4;
#   - before M5 an EGL check with 4 render processes started at once on every GPU (machine C saw blank frames on one GPU
#     only when several evaluation processes started together); the evaluations use only the GPUs that pass it, split
#     in two halves (s42 / s43);
#   - every vid_eval run gets up to 3 passes (vid_eval skips cells whose result file exists).
# Start: setsid nohup bash $VID_ROOT/scripts_A/driver3.sh >> $VID_ROOT/logs/vid_a/driver.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V=$VID_ROOT; L=$V/logs/vid_a; CK=$V/outputs/checkpoints/vid_a; EV=$V/outputs/eval/vid_a; R=$V/outputs/report
mkdir -p $L $R
cd $V/code
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {  # append a short entry to PROGRESS_A.md: title, then one bullet per argument
  { echo; echo "## $(ts) $1 (auto: scripts_A/driver3.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $V/PROGRESS_A.md
}
fail() { log "STOP: $*"; progress "driver stopped" "$*"; exit 1; }
alive() { [ -r /proc/$1/cmdline ] && tr '\0' ' ' < /proc/$1/cmdline | grep -q -- "$2"; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
running() { alive "$(cat $1 2>/dev/null)" "$2"; }
log "driver3 start"
[ -f $L/m3.done ] || fail "driver3 expects M3 done (logs/vid_a/m3.done)"

# ---- M4 (re-entry) ------------------------------------------------------------------------------------------------------
final_ok() { [ -d $CK/s$1/19999/params ]; }
gpus_of() { [ $1 = 42 ] && echo 0,1,2,3 || echo 4,5,6,7; }
mid_gpu() { [ $1 = 42 ] && echo 3 || echo 7; }
if [ ! -f $L/m4.done ]; then
  for s in 42 43; do
    if ! final_ok $s && ! running $L/s$s/train.pid contextflow.train; then
      log "start training s$s on GPUs $(gpus_of $s)"; bash $V/scripts_A/train.sh $s $(gpus_of $s)
    fi
  done
  grep -q "A-M4 trainings running" $V/PROGRESS_A.md || \
    progress "A-M4 trainings running" "vid_a s42 on GPUs 0-3 (pid $(cat $L/s42/train.pid)), s43 on GPUs 4-7 (pid $(cat $L/s43/train.pid))"
  restarts=0
  while true; do
    for s in 42 43; do
      if ! final_ok $s && ! running $L/s$s/train.pid contextflow.train; then
        restarts=$((restarts + 1)); [ $restarts -gt 3 ] && fail "vid_a training died more than 3 times, see logs/vid_a/s$s/train.log"
        log "training s$s is not running and has no step 19999; restart $restarts"; tail -5 $L/s$s/train.log
        progress "A-M4 vid_a s$s restarted" "the process had exited before step 19999 (restart $restarts, --resume); last lines in logs/vid_a/s$s/train.log"
        sleep 60; bash $V/scripts_A/train.sh $s $(gpus_of $s)
      fi
      g=$(mid_gpu $s)
      if [ -d $CK/s$s/10000/params ] && [ ! -f $L/s$s/mid.started ] && [ "$(free_mb $g)" -gt 20000 ]; then
        touch $L/s$s/mid.started
        ( sleep 120
          python -m contextflow.vid_eval run --config vid_a --checkpoint $CK/s$s/10000 --out_root $EV/s$s/mid_10000 \
            --log_dir $L/s$s/eval_mid_10000 --conds h4,h6 --tasks TS1,TO1,S1,O1 --num_trials 10 --gpus $g --per_gpu 2 \
            > $L/s$s/mid_10000.log 2>&1
          python -m contextflow.vid_eval table --out_root $EV/s$s/mid_10000 --conds h4,h6 --tasks TS1,TO1,S1,O1 --num_trials 10 \
            > $EV/s$s/mid_10000/table.md 2>&1
          touch $EV/s$s/mid_10000/done ) &
        log "8.7 check of s$s started on GPU $g"
      fi
      if [ -f $EV/s$s/mid_10000/done ] && [ ! -f $L/s$s/mid.reported ]; then
        touch $L/s$s/mid.reported
        progress "A-M4 8.7 check of vid_a s$s at step 10000 (10 trials per cell, not a formal result)" "$(tr '\n' ' ' < $EV/s$s/mid_10000/table.md)" "files outputs/eval/vid_a/s$s/mid_10000/"
      fi
    done
    if final_ok 42 && final_ok 43 && ! running $L/s42/train.pid contextflow.train && ! running $L/s43/train.pid contextflow.train \
       && [ -f $L/s42/mid.reported ] && [ -f $L/s43/mid.reported ]; then break; fi
    sleep 300
  done
  sleep 60
  progress "A-M4 trainings finished" "$(python $V/scripts_A/trainlog.py summary $L/s42/train.log $L/s43/train.log | python -c "
import json, sys
for s in json.load(sys.stdin):
    print(f\"{s['log'].split('/')[-2]}: loss {s['first']['loss']:.3f} (step {s['first']['step']}) -> {s['last']['loss']:.3f} (step {s['last']['step']}), median {s['median_step_time_s']:.2f} s/step, peak {s['peak_mem_gb']:.1f} GB;\", end=' ')
")"
  touch $L/m4.done
fi

# ---- EGL check with several processes per GPU, then the evaluation GPUs ---------------------------------------------------
if [ ! -f $L/egl_good_gpus.txt ]; then
  for k in 0 1 2 3 4 5 6 7; do for j in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$k MUJOCO_EGL_DEVICE_ID=$k python -m contextflow.render_check --child > $L/egl_multi_${k}_$j.txt 2>&1 &
  done; done
  wait
  good=""
  for k in 0 1 2 3 4 5 6 7; do
    python $V/scripts_A/egl_ok.py $L/egl_multi_${k}_1.txt $L/egl_multi_${k}_2.txt $L/egl_multi_${k}_3.txt $L/egl_multi_${k}_4.txt && good="$good $k"
  done
  echo $good > $L/egl_good_gpus.txt
  progress "EGL check before the evaluations" "4 render processes started at once on every GPU (CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k, libero_spatial task 0, init state 0); GPUs whose 4 frames all equal the M0 frame (pixel sums 17989059 / 18617173):$good; files logs/vid_a/egl_multi_*.txt"
fi
read -r -a GOOD < $L/egl_good_gpus.txt
[ ${#GOOD[@]} -ge 2 ] || fail "fewer than 2 GPUs render correctly with several processes (logs/vid_a/egl_multi_*.txt)"
half=$(( ${#GOOD[@]} / 2 ))
G42=$(IFS=,; echo "${GOOD[*]:0:$half}"); G43=$(IFS=,; echo "${GOOD[*]:$half}")
P42=${GOOD[0]}; P43=${GOOD[$half]}
gpus_eval() { [ $1 = 42 ] && echo $G42 || echo $G43; }
log "evaluation GPUs: s42 $G42, s43 $G43"
evalrun() {  # seed out_name conds tasks per_gpu: up to 3 passes, vid_eval skips finished cells
  local s=$1 o=$2 c=$3 t=$4 pg=$5
  for pass in 1 2 3; do
    for f in $(find $EV/s$s/$o -name "task_*.claim" 2>/dev/null); do
      [ -f "${f%.claim}.json" ] || { rm -f "$f"; log "removed stale claim ${f#$V/}"; }
    done
    python -m contextflow.vid_eval run --config vid_a --checkpoint $CK/s$s/19999 --out_root $EV/s$s/$o --log_dir $L/s$s/eval_$o \
      --conds $c --tasks $t --gpus $(gpus_eval $s) --per_gpu $pg >> $L/s$s/eval_$o.log 2>&1 && return 0
    log "s$s $o: pass $pass left failed cells"; sleep 30
  done
  return 1
}

# ---- M5 ---------------------------------------------------------------------------------------------------------------
if [ ! -f $L/m5.done ]; then
  for s in 42 43; do
    [ $s = 42 ] && g=$P42 || g=$P43
    [ -f $EV/s$s/probe.json ] || CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
      python -m contextflow.vid_probe --config vid_a --checkpoint $CK/s$s/19999 --out $EV/s$s/probe.json > $L/s$s/probe.log 2>&1 &
  done
  wait
  for s in 42 43; do [ -f $EV/s$s/probe.json ] || fail "probe of s$s failed, see logs/vid_a/s$s/probe.log"; done
  progress "A-M5 probe done" "outputs/eval/vid_a/s42/probe.json, outputs/eval/vid_a/s43/probe.json (logs/vid_a/s*/probe.log)"
  for s in 42 43; do evalrun $s train h1,h4,h6 train 3 & done
  wait
  gate_line=""
  for s in 42 43; do
    python -m contextflow.vid_eval check --config vid_a --checkpoint $CK/s$s/19999 --out_root $EV/s$s/train --conds h1,h4,h6 \
      --tasks train --out $R/check_vid_a_s${s}_train.json > $L/s$s/check_train.txt 2>&1
    python -m contextflow.vid_eval table --out_root $EV/s$s/train --conds h1,h4,h6 --tasks train > $EV/s$s/train/table.md
    n=$(ls $EV/s$s/train/h1/*/task_*.json 2>/dev/null | wc -l)
    k=$(python -c "
import glob, json
print(sum(json.load(open(f))['num_success'] for f in glob.glob('$EV/s$s/train/h1/*/task_*.json')))")
    gate_line="$gate_line s$s h1 $k/200;"
    [ "$n" = 4 ] || fail "gate s$s: only $n of 4 h1 result files"
    [ "$k" -ge 140 ] || fail "A-M5 gate failed: vid_a s$s h1 on the training tasks $k/200 < 140 (70%), see outputs/eval/vid_a/s$s/train/table.md"
  done
  progress "A-M5 training-task gate passed" "$gate_line tables outputs/eval/vid_a/s42/train/table.md, s43/train/table.md; protocol checks outputs/report/check_vid_a_s*_train.json"
  touch $L/m5.done
fi

# ---- M6 ---------------------------------------------------------------------------------------------------------------
C8=h1,h2,h3,h4,h5,h6,h7_d1,h7_d2
if [ ! -f $L/m6.done ]; then
  for s in 42 43; do evalrun $s held $C8 held 3 & done
  wait
  probs=0
  for s in 42 43; do
    python -m contextflow.vid_eval check --config vid_a --checkpoint $CK/s$s/19999 --out_root $EV/s$s/held --conds $C8 --tasks held \
      --out $R/check_vid_a_s${s}_held.json > $L/s$s/check_held.txt 2>&1
    p=$(python -c "import json; print(len(json.load(open('$R/check_vid_a_s${s}_held.json'))['problems']))")
    probs=$((probs + p))
    python -m contextflow.vid_eval table --out_root $EV/s$s/held --conds $C8 --tasks held > $EV/s$s/held/table.md
  done
  [ $probs = 0 ] || fail "A-M6 protocol check found $probs problems, see outputs/report/check_vid_a_s*_held.json"
  cat > $V/state/A_DONE <<EOF
time_utc: $(ts)
host: $(hostname)
code: $(git rev-parse --short HEAD) (tag video_icl_m2)
results: outputs/eval/vid_a/s42/{held,train,mid_10000,probe.json}, outputs/eval/vid_a/s43/{held,train,mid_10000,probe.json}
checks: outputs/report/check_vid_a_s{42,43}_{held,train}.json (0 problems)
checkpoints: outputs/checkpoints/vid_a/s42/19999, outputs/checkpoints/vid_a/s43/19999
EOF
  progress "A-M6 evaluations done, state/A_DONE written" "s42: $(tr '\n' ' ' < $EV/s42/held/table.md)" "s43: $(tr '\n' ' ' < $EV/s43/held/table.md)" "protocol checks outputs/report/check_vid_a_s{42,43}_held.json: 0 problems"
  touch $L/m6.done
fi
log "A-M6 done"
