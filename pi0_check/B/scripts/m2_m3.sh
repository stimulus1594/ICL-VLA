#!/bin/bash
# M2 and M3 of pi0_check B (GOAL.md 4.4, 5), unattended:
#   M2: pc_b36 on GPUs 0-3 and pc_b32 on GPUs 4-7 at the same time (scripts/train.sh, exp "run") to step 29999; a run that
#       exits before its final checkpoint is started again with --resume, at most twice; a run flagged by
#       scripts/train_monitor.py --stop_on_nan (logs/ALERT_<config>_nan) is not restarted.
#   M3: when both have their final checkpoint, the evaluation cells of GOAL.md 5 for B36 and B32 (scripts/cells.py m3:
#       1000 trials each) from one queue on the 8 GPUs, 3 processes per GPU (scripts/run_cells.sh).
# Start: setsid nohup bash $PB/scripts/m2_m3.sh >> $PB/logs/m2_m3.log 2>&1 < /dev/null &
PB=/high_perf_store3/users/fuhu/zero-wam/pi0_check/B
ts() { date -u '+%F %T'; }
final() { [ -d $PB/outputs/checkpoints/$1/run/29999/params ]; }
run_train() {  # config gpus
  local c=$1 g=$2 attempt
  for attempt in 1 2 3; do
    final $c && return 0
    [ -f $PB/logs/ALERT_${c}_nan ] && { echo "$(ts) $c: NaN alert (logs/ALERT_${c}_nan), not starting"; return 1; }
    echo "$(ts) $c: attempt $attempt on GPUs $g"
    bash $PB/scripts/train.sh $c $g run >> $PB/logs/train_$c.log 2>&1
    echo "$(ts) $c: train.sh exited $?"
  done
  final $c
}
echo "$(ts) $(hostname) m2_m3 start, code $(git -C $PB/code describe --tags --always --dirty)"
run_train pc_b36 0,1,2,3 &
P36=$!
sleep 30
run_train pc_b32 4,5,6,7 &
P32=$!
wait $P36; R36=$?
wait $P32; R32=$?
echo "$(ts) M2 done: pc_b36 rc $R36, pc_b32 rc $R32"
if [ $R36 -ne 0 ] || [ $R32 -ne 0 ]; then echo "$(ts) a training did not reach step 29999; M3 not started"; exit 1; fi
for c in pc_b36 pc_b32; do for s in 10000 20000 29999; do
  [ -d $PB/outputs/checkpoints/$c/run/$s/params ] || { echo "$(ts) missing $c step $s; M3 not started"; exit 1; }
done; done
CELLS=$(python3 $PB/scripts/cells.py m3)
echo "$(ts) M3 start: $(echo $CELLS | wc -w) cells"
env CELLS="$CELLS" GPUS="0 1 2 3 4 5 6 7" PER_GPU=3 bash $PB/scripts/run_cells.sh >> $PB/logs/run_m3.log 2>&1
echo "$(ts) M3 run_cells exited $?"
