#!/bin/bash
# Train one run (the training part of relayout/scripts/train_eval.sh, copied, roots changed to ctx_index; GOAL.md 4.1):
#   python -m contextflow.train --config CONFIG --exp_name EXP [--seed SEED] --fsdp_devices 4 [extra args] on GPUS,
#   log logs/train_<NAME>.log, pid logs/train_<NAME>.pid (NAME = CONFIG for EXP run, CONFIG_EXP otherwise).
# Real runs add --resume (rerunning this script resumes the run); smoke runs pass their own flags (--task_ids,
# --num_train_steps 300, --overwrite). No evaluation is started here (GOAL.md 4.2: none while training).
# usage: train.sh CONFIG EXP SEED "GPUS" [extra args]      (SEED "-" = the config's seed; GPUS like "0 1 2 3")
# Start: setsid nohup bash $CI/scripts/train.sh ci_l run - "0 1 2 3" --resume >> $CI/logs/launch_ci_l.log 2>&1 < /dev/null &
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
CFG=$1; EXP=$2; SEED=$3; GPUS_=$4; shift 4
NAME=$CFG; [ "$EXP" = run ] || NAME=${CFG}_$EXP
SEEDARG=(); [ "$SEED" = - ] || SEEDARG=(--seed $SEED)
source $CI/env.sh
cd $CI/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
echo "$(date -u '+%F %T') $(hostname) start training $NAME (config $CFG, exp $EXP, seed $SEED) on GPUs $GPUS_, code $(git -C $CI/code describe --tags --always --dirty), extra args $*" >> $CI/logs/train_$NAME.log
CUDA_VISIBLE_DEVICES=$(echo $GPUS_ | tr ' ' ',') python -m contextflow.train --config $CFG --exp_name $EXP \
  "${SEEDARG[@]}" --fsdp_devices 4 "$@" >> $CI/logs/train_$NAME.log 2>&1 < /dev/null &
echo $! > $CI/logs/train_$NAME.pid
wait $!
rc=$?
echo "$(date -u '+%F %T') training $NAME exited $rc" >> $CI/logs/train_$NAME.log
exit $rc
