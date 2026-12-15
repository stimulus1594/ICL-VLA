#!/bin/bash
# Training of pi0_check B (GOAL.md 4.4): python -m contextflow.train --config CONFIG --exp_name EXP on the given GPUs,
# FSDP over them (as B0-strict on 4 GPUs: --fsdp_devices 4), XLA_PYTHON_CLIENT_MEM_FRACTION=0.9, --resume (a restart
# continues from the last checkpoint; a fresh directory starts from pi0_base). Checkpoints:
# pi0_check/B/outputs/checkpoints/<CONFIG>/<EXP>/<step> (save_interval 2000, keep_period 10000, last step 29999).
# usage: train.sh CONFIG GPUS EXP [more arguments of contextflow.train, e.g. --num_train_steps 200]
#   setsid nohup bash $PB/scripts/train.sh pc_b36 0,1,2,3 run >> $PB/logs/train_pc_b36.log 2>&1 < /dev/null &
PB=/high_perf_store3/users/fuhu/zero-wam/pi0_check/B
source $PB/env.sh
CFG=$1; GPUS=$2; EXP=$3; shift 3
N=$(echo $GPUS | tr ',' '\n' | wc -l)
cd $PB/code
echo "$(date -u '+%F %T') $(hostname) start $CFG/$EXP on GPUs $GPUS (fsdp $N), code $(git -C $PB/code describe --tags --always --dirty), extra: $*"
CUDA_VISIBLE_DEVICES=$GPUS XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m contextflow.train --config $CFG --exp_name $EXP \
  --fsdp_devices $N --resume "$@"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
