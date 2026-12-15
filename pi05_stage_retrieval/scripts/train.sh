#!/bin/bash
# Train one run (copied from ctx_index/scripts/train.sh, roots changed to pi05_stage_retrieval; GOAL.md 8):
#   python -m contextflow.train --config CONFIG --exp_name EXP [--seed SEED] --fsdp_devices 4 [extra args] on GPUS,
#   log logs/train/<NAME>.log, pid logs/train/<NAME>.pid (NAME = CONFIG_EXP). Real runs add --resume.
# usage: train.sh CONFIG EXP SEED "GPUS" [extra args]      (SEED "-" = the config's seed 42; GPUS like "0 1 2 3")
# Start: setsid nohup bash $PSR/scripts/train.sh psr_k run 42 "0 1 2 3" --resume >> $PSR/logs/train/launch.log 2>&1 < /dev/null &
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
CFG=$1; EXP=$2; SEED=$3; GPUS_=$4; shift 4
NAME=${CFG}_$EXP
SEEDARG=(); [ "$SEED" = - ] || SEEDARG=(--seed $SEED)
source $PSR/env.sh
mkdir -p $PSR/logs/train
cd $PSR/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
echo "$(date -u '+%F %T') $(hostname) start training $NAME (config $CFG, exp $EXP, seed $SEED) on GPUs $GPUS_, PSR_STEPS=${PSR_STEPS:-default}, code $(git -C $PSR/code describe --tags --always --dirty), extra args $*" >> $PSR/logs/train/$NAME.log
CUDA_VISIBLE_DEVICES=$(echo $GPUS_ | tr ' ' ',') python -m contextflow.train --config $CFG --exp_name $EXP \
  "${SEEDARG[@]}" --fsdp_devices 4 "$@" >> $PSR/logs/train/$NAME.log 2>&1 < /dev/null &
echo $! > $PSR/logs/train/$NAME.pid
echo "$(date -u '+%F %T') pid $! pgid $(ps -o pgid= $! | tr -d ' ') GPUs $GPUS_" >> $PSR/logs/train/$NAME.log
wait $!
rc=$?
echo "$(date -u '+%F %T') training $NAME exited $rc" >> $PSR/logs/train/$NAME.log
exit $rc
