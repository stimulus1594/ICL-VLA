#!/bin/bash
# Train one run and evaluate it (generic version of logs/launch_<run>.sh + scripts/chain_after_<run>.sh):
#   1. python -m contextflow.train --config CONFIG --exp_name EXP [--seed SEED] on GPUS (setsid nohup, --resume, so
#      rerunning this script resumes the run), log logs/train_<NAME>.log, pid logs/train_<NAME>.pid
#   2. wait for checkpoint 19999 and the exit of the training process
#   3. evaluate (scripts/run_cells.sh, PER_GPU 4): the 22 layout cells with and without instruction, the R9 novel-object
#      cells with and without instruction (50 trials), the R8 cells without instruction (20 trials)
#   4. register the evaluated model names in outputs/report/extra_models.txt (read by scripts/reports_r8r9.sh), rewrite
#      the reports, append a summary to PROGRESS.md (reports_r8r9.sh), then run NEXT if given.
# NAME = CONFIG for EXP=run, CONFIG_EXP otherwise; evaluated as models NAME and NAME_np (scripts/eval_cell.sh: generic
# rl_* / rl_*_np names read outputs/checkpoints/CONFIG/run/19999, rl_*_s43[_np] read .../CONFIG/s43/19999).
# usage: train_eval.sh CONFIG EXP SEED "GPUS" [NEXT]     (SEED "-" = the config's seed; GPUS like "4 5 6 7")
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
CFG=$1; EXP=$2; SEED=$3; GPUS_=$4; NEXT=$5
NAME=$CFG; [ "$EXP" = run ] || NAME=${CFG}_$EXP
CK=$RL/outputs/checkpoints/$CFG/$EXP/19999
ts() { date -u '+%F %T'; }
SEEDARG=(); [ "$SEED" = - ] || SEEDARG=(--seed $SEED)
echo "$(ts) $(hostname) start training $NAME (config $CFG, exp $EXP, seed $SEED) on GPUs $GPUS_"
(
  source $RL/env.sh
  cd $RL/code
  export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
  CUDA_VISIBLE_DEVICES=$(echo $GPUS_ | tr ' ' ',') setsid nohup python -m contextflow.train --config $CFG --exp_name $EXP \
    "${SEEDARG[@]}" --fsdp_devices 4 --resume >> $RL/logs/train_$NAME.log 2>&1 < /dev/null &
  echo $! > $RL/logs/train_$NAME.pid
)
sleep 60
while [ ! -d $CK/params ]; do sleep 120; done
pid=$(cat $RL/logs/train_$NAME.pid)
while kill -0 $pid 2>/dev/null; do sleep 60; done
sleep 60
echo "$(ts) $NAME trained; evaluating"
cells22() { M=$1; C=""; for P in none shift10 shift5; do for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C $M:$P:$T"; done; [ $P = shift10 ] && C="$C $M:swap:libero_object:7 $M:swap:libero_object:5"; done; for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C $M:$P:$T"; done; done; echo $C; }
for m in $NAME ${NAME}_np; do grep -qx $m $RL/outputs/report/extra_models.txt 2>/dev/null || echo $m >> $RL/outputs/report/extra_models.txt; done
CELLS="$(cells22 ${NAME}_np) $(cells22 $NAME)" GPUS="$GPUS_" PER_GPU=4 bash $RL/scripts/run_cells.sh
rc=$?
CELLS="$(bash $RL/scripts/novel_cells.sh ${NAME}_np $NAME)" GPUS="$GPUS_" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel \
  LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
rc1=$?
CELLS="$(bash $RL/scripts/l90_cells.sh ${NAME}_np)" GPUS="$GPUS_" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 \
  LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
rc2=$?
bash $RL/scripts/reports_r8r9.sh "$NAME evaluated: layout cells with and without instruction (exit $rc), R9 (exit $rc1), R8 (exit $rc2) (auto: scripts/train_eval.sh, $(hostname))"
echo "$(ts) $NAME evaluated"
if [ -n "$NEXT" ]; then echo "$(ts) $(hostname) starting $NEXT"; bash $NEXT; fi
