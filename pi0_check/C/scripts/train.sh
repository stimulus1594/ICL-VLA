#!/bin/bash
# Training of pi0_check C (GOAL_C.md 3.4); copied from pi0_check/B/scripts/train.sh (f091566) with the pi0_check/C paths
# and B0's launch settings (contextflow_pi05/code/contextflow/pipeline.py lines 392-394): python -m contextflow.train
# --config CONFIG --exp_name EXP --fsdp_devices <number of GPUs> --resume on the given GPUs, XLA_PYTHON_CLIENT_PREALLOCATE=
# false, XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 (a restart continues from the last checkpoint; a fresh directory starts from
# pi05_base). Checkpoints: pi0_check/C/outputs/checkpoints/<CONFIG>/<EXP>/<step> (save_interval 2000, keep_period 10000,
# last step 29999).
# usage: train.sh CONFIG GPUS EXP [more arguments of contextflow.train, e.g. --num_train_steps 200]
#   setsid nohup bash $PCC/scripts/train.sh pc_b0_32 0,1,2,3,4,5,6,7 run >> $PCC/logs/train_pc_b0_32.log 2>&1 < /dev/null &
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
source $PCC/env.sh
CFG=$1; GPUS=$2; EXP=$3; shift 3
N=$(echo $GPUS | tr ',' '\n' | wc -l)
cd $PCC/code
echo "$(date -u '+%F %T') $(hostname) start $CFG/$EXP on GPUs $GPUS (fsdp $N), code $(git -C $PCC/code describe --tags --always --dirty), XLA_FLAGS=$XLA_FLAGS, extra: $*"
CUDA_VISIBLE_DEVICES=$GPUS XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python -m contextflow.train \
  --config $CFG --exp_name $EXP --fsdp_devices $N --resume "$@"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
