#!/bin/bash
# M1 GPU smoke (GOAL.md section 8): every new config trains 300 steps on 2 training tasks (cf_a2's recipe otherwise:
# batch 32, 4 GPUs FSDP, the first 300 steps of the cosine schedule), two configs at a time on GPUs 0-3 and 4-7, while
# scripts/proc_watch.py records the files the training processes open; then one closed loop per smoke checkpoint
# (scripts/eval_cell.sh smoke_<cfg>, TO1 unperturbed, 3 trials, one process per GPU) for the latency of static and
# dynamic indices. CFDataset configs train on tasks 101 (LIBERO-10, two transports) and 120 (TO1); the v9 configs on
# 120 and 121 (they have re-arranged, appearance and shuffled-scene episodes).
# Start: setsid nohup bash $CI/scripts/m1_smoke.sh >> $CI/logs/m1/smoke.log 2>&1 < /dev/null &
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
ts() { date -u '+%F %T'; }
pair() {  # pair CFG_A TASKS_A CFG_B TASKS_B
  echo "$(ts) smoke $1 ($2) on GPUs 0-3, $3 ($4) on GPUs 4-7"
  bash $CI/scripts/train.sh $1 smoke - "0 1 2 3" --task_ids $2 --num_train_steps 300 --overwrite &
  local a=$!
  if [ -n "$3" ]; then bash $CI/scripts/train.sh $3 smoke - "4 5 6 7" --task_ids $4 --num_train_steps 300 --overwrite & fi
  local b=$!
  wait $a; echo "$(ts) $1 exit $?"
  [ -n "$3" ] && { wait $b; echo "$(ts) $3 exit $?"; }
}
python $CI/scripts/proc_watch.py --pattern 'contextflow\.train' --out $CI/logs/m1/proc_train_smoke.json --interval 5 \
  --duration 30000 --until_gone --grace 900 >> $CI/logs/m1/proc_train_smoke.log 2>&1 &
W=$!
pair ci_l 101,120 ci_gl 101,120
pair ci_k 101,120 ci_u 101,120
pair ci_v9_l 120,121 ci_v9_gl 120,121
pair ci_v9_k 120,121
wait $W
echo "$(ts) trainings done; closed loops"
python $CI/scripts/proc_watch.py --pattern 'layout_eval' --out $CI/logs/m1/proc_eval_smoke.json --interval 2 \
  --until_gone --grace 120 >> $CI/logs/m1/proc_eval_smoke.log 2>&1 &
W=$!
CELLS="smoke_ci_l:none:libero_object:9 smoke_ci_gl:none:libero_object:9 smoke_ci_k:none:libero_object:9 \
smoke_ci_u:none:libero_object:9 smoke_ci_v9_l:none:libero_object:9 smoke_ci_v9_gl:none:libero_object:9 \
smoke_ci_v9_k:none:libero_object:9" N=3 OUT=$CI/outputs/smoke/eval LD=$CI/logs/smoke_eval PER_GPU=1 \
  bash $CI/scripts/run_cells.sh
wait $W
echo "$(ts) smoke done"
