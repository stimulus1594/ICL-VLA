#!/bin/bash
# Machine A, A-M3 .. A-M6 without supervision (GOAL.md 11). Each stage leaves a marker logs/vid_a/m<N>.done and is
# skipped when the marker exists, so the driver can be restarted. Stops (exit 1) and writes PROGRESS_A.md when a check
# fails; the agent takes over from there.
#   0  wait until the other session's cf_a2_demo_siglip training (pid 1433904) and its evaluation script (pid 1434787)
#      have exited and every GPU has less than 4 GB in use (the platform's keep-alive holds 2 GB and pauses itself)
#   M3 smoke test (scripts_A/smoke.sh): 2 x 300 steps in parallel, closed-loop S1 episode with h1 and h4; criteria in
#      scripts_A/trainlog.py smoke -> outputs/report/m3_smoke_vid_a.json
#   M4 vid_a s42 on GPUs 0-3 and s43 on GPUs 4-7 (scripts_A/train.sh); at step 10000 the 8.7 check (10 trials, h4 and
#      h6 on TS1 TO1 S1 O1) on one GPU of the same training, 2 processes
#   M5 probe (8.6) of both seeds, then the training-task gate (8.4: h1, h4, h6 on TS1 TS2 TO1 TO2); h1 must reach 140/200
#   M6 the 8.2 conditions on the held-out tasks for both seeds, protocol check, state/A_DONE
# Start: setsid nohup bash $VID_ROOT/scripts_A/driver.sh >> $VID_ROOT/logs/vid_a/driver.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V=$VID_ROOT; L=$V/logs/vid_a; CK=$V/outputs/checkpoints/vid_a; EV=$V/outputs/eval/vid_a; R=$V/outputs/report
mkdir -p $L $R
cd $V/code
ts() { date -u '+%F %T'; }
log() { echo "$(ts) $*"; }
progress() {  # append a short entry to PROGRESS_A.md: title, then one bullet per argument
  { echo; echo "## $(ts) $1 (auto: scripts_A/driver.sh, $(hostname))"; shift; for l in "$@"; do echo "- $l"; done; } >> $V/PROGRESS_A.md
}
fail() { log "STOP: $*"; progress "driver stopped" "$*"; exit 1; }
gpus_free() {  # every GPU below 4 GB used
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{ if ($1 > 4096) busy = 1 } END { exit busy }'
}
alive() {  # pid $1 still runs a command containing $2 (guards against pid reuse)
  [ -r /proc/$1/cmdline ] && tr '\0' ' ' < /proc/$1/cmdline | grep -q -- "$2"
}
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
running() { alive "$(cat $1 2>/dev/null)" "$2"; }

# ---- 0 + M3 -----------------------------------------------------------------------------------------------------------
if [ ! -f $L/m3.done ]; then
  log "waiting for pids 1433904 (cf_a2_demo_siglip training) and 1434787 (its evaluations) to exit"
  while alive 1433904 cf_a2_demo_siglip || alive 1434787 after_a2_demo_siglip; do sleep 300; done
  n=0
  while [ $n -lt 2 ]; do if gpus_free; then n=$((n + 1)); else n=0; fi; sleep 60; done
  log "GPUs free:"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee $L/gpus_free_at_start.txt
  progress "A-M0: GPUs are free now" "the other session's pids 1433904 and 1434787 have exited; every GPU below 4 GB in 2 checks one minute apart (logs/vid_a/gpus_free_at_start.txt)"
  log "M3 smoke test"
  mkdir -p $L/smoke
  bash $V/scripts_A/smoke.sh >> $L/smoke/driver.log 2>&1
  python $V/scripts_A/trainlog.py smoke > $L/smoke/criteria.txt 2>&1
  ok=$?
  cat $L/smoke/criteria.txt
  [ $ok -eq 0 ] || fail "A-M3 smoke test failed its criteria, see outputs/report/m3_smoke_vid_a.json and logs/vid_a/smoke/"
  progress "A-M3 smoke test passed" "$(python - <<EOF
import json
d = json.load(open("$R/m3_smoke_vid_a.json"))
parts = []
for k, s in d["runs"].items():
    parts.append(f"{k}: loss {s['loss_step0']:.3f} (step 0) -> {s['loss_last2_mean']:.3f} (mean of the last 2 log lines), median {s['median_step_time_s']:.2f} s/step, peak {s['peak_mem_gb']:.1f} GB per GPU")
e = d["closed_loop_S1_episode"]
parts.append("S1 episode: " + ", ".join(f"{c} {v['steps']} steps, success {v['success']}" for c, v in e.items()))
print("; ".join(parts) + "; details outputs/report/m3_smoke_vid_a.json")
EOF
)" "settings: GOAL.md 6 defaults (state/M3_SETTINGS unchanged)"
  touch $L/m3.done
fi

# ---- M4 ---------------------------------------------------------------------------------------------------------------
final_ok() { [ -d $CK/s$1/19999/params ]; }
gpus_of() { [ $1 = 42 ] && echo 0,1,2,3 || echo 4,5,6,7; }
mid_gpu() { [ $1 = 42 ] && echo 3 || echo 7; }
if [ ! -f $L/m4.done ]; then
  for s in 42 43; do
    if ! final_ok $s && ! running $L/s$s/train.pid contextflow.train; then
      log "start training s$s on GPUs $(gpus_of $s)"; bash $V/scripts_A/train.sh $s $(gpus_of $s)
    fi
  done
  progress "A-M4 trainings running" "vid_a s42 on GPUs 0-3 (pid $(cat $L/s42/train.pid)), s43 on GPUs 4-7 (pid $(cat $L/s43/train.pid)); logs logs/vid_a/s42/train.log, logs/vid_a/s43/train.log; checkpoints outputs/checkpoints/vid_a/s42, s43"
  restarts=0
  while true; do
    sleep 300
    for s in 42 43; do
      # restart a training that died before its last checkpoint (resume from the latest one), at most 3 times in total
      if ! final_ok $s && ! running $L/s$s/train.pid contextflow.train; then
        restarts=$((restarts + 1)); [ $restarts -gt 3 ] && fail "vid_a training died more than 3 times, see logs/vid_a/s$s/train.log"
        log "training s$s is not running and has no step 19999; restart $restarts"; tail -5 $L/s$s/train.log
        progress "A-M4 vid_a s$s restarted" "the process had exited before step 19999 (restart $restarts, --resume); last lines in logs/vid_a/s$s/train.log"
        sleep 60; bash $V/scripts_A/train.sh $s $(gpus_of $s)
      fi
      # 8.7 check at step 10000, once, on one GPU of the same training if it has 20 GB free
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
  done
  progress "A-M4 trainings finished" "$(python $V/scripts_A/trainlog.py summary $L/s42/train.log $L/s43/train.log | python -c "
import json, sys
for s in json.load(sys.stdin):
    print(f\"{s['log'].split('/')[-2]}: loss {s['first']['loss']:.3f} (step {s['first']['step']}) -> {s['last']['loss']:.3f} (step {s['last']['step']}), median {s['median_step_time_s']:.2f} s/step, peak {s['peak_mem_gb']:.1f} GB;\", end=' ')
")"
  touch $L/m4.done
fi

# ---- M5 ---------------------------------------------------------------------------------------------------------------
if [ ! -f $L/m5.done ]; then
  for s in 42 43; do
    [ $s = 42 ] && g=0 || g=4
    [ -f $EV/s$s/probe.json ] || CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
      python -m contextflow.vid_probe --config vid_a --checkpoint $CK/s$s/19999 --out $EV/s$s/probe.json > $L/s$s/probe.log 2>&1 &
  done
  wait
  for s in 42 43; do [ -f $EV/s$s/probe.json ] || fail "probe of s$s failed, see logs/vid_a/s$s/probe.log"; done
  progress "A-M5 probe done" "outputs/eval/vid_a/s42/probe.json, outputs/eval/vid_a/s43/probe.json (logs/vid_a/s*/probe.log)"
  for s in 42 43; do
    python -m contextflow.vid_eval run --config vid_a --checkpoint $CK/s$s/19999 --out_root $EV/s$s/train --log_dir $L/s$s/eval_train \
      --conds h1,h4,h6 --tasks train --gpus $(gpus_of $s) --per_gpu 3 > $L/s$s/eval_train.log 2>&1 &
  done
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
  for s in 42 43; do
    python -m contextflow.vid_eval run --config vid_a --checkpoint $CK/s$s/19999 --out_root $EV/s$s/held --log_dir $L/s$s/eval_held \
      --conds $C8 --tasks held --gpus $(gpus_of $s) --per_gpu 4 > $L/s$s/eval_held.log 2>&1 &
  done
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
