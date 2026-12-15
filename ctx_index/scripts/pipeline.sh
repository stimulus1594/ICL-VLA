#!/bin/bash
# M2-M4 pipeline (GOAL.md sections 4.2, 4.3, 5.2): three training rounds, two runs per round on GPUs 0-3 and 4-7 at the
# same time; no evaluation while a round trains; after each round its cells (scripts/run_cells.sh, 8 GPUs, at most 3
# processes per GPU), then the next round.
#   round 1  ci_l, ci_gl (seed 42)                      -> G22 + R of both
#   round 2  ci_k (seed 42), ci_u (seed 43, exp s43)    -> G22 of ci_k, ci_u_s43; best (scripts/select_best.py); D of
#            cf_a2 and the best
#   round 3  ci_<best> (seed 43, exp s43), ci_v9_<best> -> G22 of both
# Cuts (section 4.3): more than 30 h since M0's start (08:43:27) when round 1's cells are done -> no ci_k (best among L,
# GL); more than 50 h when round 2's cells are done -> no ci_v9_<best>.
# Each stage writes outputs/pipeline/<stage>.done (rerunning this script skips done stages; trainings resume).
# Start: setsid nohup bash $CI/scripts/pipeline.sh >> $CI/logs/pipeline.log 2>&1 < /dev/null &
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
ST=$CI/outputs/pipeline
mkdir -p $ST
T0=$(date -u -d '2026-12-08 08:43:27' +%s)
ts() { date -u '+%F %T'; }
hours() { python3 -c "import time; print(round((time.time() - $T0) / 3600, 2))"; }
over() { python3 -c "import sys, time; sys.exit(0 if (time.time() - $T0) / 3600 > $1 else 1)"; }
ck() { echo $CI/outputs/checkpoints/$1/$2/19999; }   # CONFIG EXP
done_stage() { [ -f $ST/$1.done ]; }
mark() { echo "$(ts) $(hostname) $(hours) h since M0 start; $2" > $ST/$1.done; echo "$(ts) stage $1 done: $2"; }

train_one() {  # CONFIG EXP SEED "GPUS": up to 3 attempts (each resumes from the last checkpoint)
  local cfg=$1 exp=$2 seed=$3 gpus=$4 name=$1
  [ "$exp" = run ] || name=${cfg}_$exp
  for a in 1 2 3; do
    [ -f $(ck $cfg $exp)/_CHECKPOINT_METADATA ] && [ -d $(ck $cfg $exp)/params ] && return 0
    echo "$(ts) train $name attempt $a on GPUs $gpus"
    bash $CI/scripts/train.sh $cfg $exp $seed "$gpus" --resume
    echo "$(ts) train $name attempt $a exit $?"
  done
  [ -f $(ck $cfg $exp)/_CHECKPOINT_METADATA ] && [ -d $(ck $cfg $exp)/params ]
}

train_round() {  # STAGE CFG_A EXP_A SEED_A [CFG_B EXP_B SEED_B]
  local stage=$1
  done_stage $stage && return 0
  python3 $CI/scripts/proc_watch.py --pattern 'contextflow\.train' --children --out $CI/logs/proc_$stage.json --interval 60 \
    --duration 90000 --until_gone --grace 120 >> $CI/logs/proc_$stage.log 2>&1 &
  local w=$!
  train_one $2 $3 $4 "0 1 2 3" & local a=$!
  local b=
  if [ -n "$5" ]; then train_one $5 $6 $7 "4 5 6 7" & b=$!; fi
  wait $a; local ra=$?
  local rb=0; [ -n "$b" ] && { wait $b; rb=$?; }
  wait $w
  if [ $ra -ne 0 ] || [ $rb -ne 0 ]; then echo "$(ts) $stage: a training did not reach step 19999 (exit $ra / $rb)"; exit 1; fi
  mark $stage "trained $2/$3 ${5:+and $5/$6}"
}

eval_stage() {  # STAGE CELLS
  local stage=$1
  done_stage $stage && return 0
  python3 $CI/scripts/proc_watch.py --pattern 'layout_eval' --out $CI/logs/proc_$stage.json --interval 30 \
    --duration 30000 --until_gone --grace 60 >> $CI/logs/proc_$stage.log 2>&1 &
  local w=$!
  CELLS="$2" PER_GPU=3 bash $CI/scripts/run_cells.sh >> $CI/logs/cells_$stage.log 2>&1
  local rc=$?
  wait $w
  [ $rc -eq 0 ] || { echo "$(ts) $stage: cells missing (see logs/cells_$stage.log)"; exit 1; }
  mark $stage "$(echo $2 | wc -w) cells"
}

C="python3 $CI/scripts/cells.py"
echo "$(ts) $(hostname) pipeline start, code $(git -C $CI/code describe --tags --always --dirty), $(hours) h since M0 start"

# round 1 (M2)
train_round r1_train ci_l run - ci_gl run -
eval_stage r1_eval "$($C g22 ci_l ci_gl) $($C r ci_l ci_gl)"

# round 2 (M3)
if [ -f $ST/cut_ci_k.done ] || { ! done_stage r2_train && over 30; }; then
  [ -f $ST/cut_ci_k.done ] || mark cut_ci_k "more than 30 h at the end of M2: ci_k not trained (best among L, GL)"
  train_round r2_train ci_u s43 43
  eval_stage r2_eval "$($C g22 ci_u_s43)"
else
  train_round r2_train ci_k run - ci_u s43 43
  eval_stage r2_eval "$($C g22 ci_k ci_u_s43)"
fi
if ! done_stage r2_best; then
  python3 $CI/scripts/select_best.py --out $CI/outputs/report/best.json || exit 1
  mark r2_best "$(python3 -c "import json; b=json.load(open('$CI/outputs/report/best.json'))['best']; print(b)")"
fi
BEST=$(python3 -c "import json; print(json.load(open('$CI/outputs/report/best.json'))['best']['index'].lower())")
eval_stage r2_d "$($C d cf_a2 ci_$BEST)"

# round 3 (M4)
if [ -f $ST/cut_v9.done ] || { ! done_stage r3_train && over 50; }; then
  [ -f $ST/cut_v9.done ] || mark cut_v9 "more than 50 h at the end of M3: ci_v9_$BEST not trained"
  train_round r3_train ci_$BEST s43 43
  eval_stage r3_eval "$($C g22 ci_${BEST}_s43)"
else
  train_round r3_train ci_$BEST s43 43 ci_v9_$BEST run -
  eval_stage r3_eval "$($C g22 ci_${BEST}_s43 ci_v9_$BEST)"
fi
echo "$(ts) pipeline done, $(hours) h since M0 start"
