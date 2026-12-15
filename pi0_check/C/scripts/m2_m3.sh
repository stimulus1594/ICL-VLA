#!/bin/bash
# M2 and M3 of pi0_check C (GOAL_C.md 3.4, 3.5), unattended; copied from pi0_check/B/scripts/m2_m3.sh (f091566) with the
# pi0_check/C paths and one 8-GPU run:
#   M2: pc_b0_32 on GPUs 0-7 (scripts/train.sh, exp "run", fsdp 8) to step 29999; a run that exits before its final
#       checkpoint is started again with --resume, at most twice; a run flagged by scripts/train_monitor.py --stop_on_nan
#       (logs/ALERT_pc_b0_32_nan) or as diverged (logs/ALERT_pc_b0_32_diverged) is not restarted (GOAL_C.md 7: stop and ask).
#   M3: when the checkpoints of steps 10000, 20000 and 29999 are there, the evaluation cells of GOAL_C.md 3.5 for B0-32
#       (scripts/cells.py m3: 20 cells, 1000 trials) from one queue on the 8 GPUs, 3 processes per GPU
#       (scripts/run_cells.sh), then the checks (scripts/check_cells.py m3).
# Start: setsid nohup bash $PCC/scripts/m2_m3.sh >> $PCC/logs/m2_m3.log 2>&1 < /dev/null &
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
CFG=pc_b0_32
ts() { date -u '+%F %T'; }
final() { [ -d $PCC/outputs/checkpoints/$CFG/run/29999/params ]; }
alert() { [ -f $PCC/logs/ALERT_${CFG}_nan ] || [ -f $PCC/logs/ALERT_${CFG}_diverged ]; }
echo "$(ts) $(hostname) m2_m3 start, code $(git -C $PCC/code describe --tags --always --dirty)"
for attempt in 1 2 3; do
  final && break
  alert && { echo "$(ts) $CFG: alert ($(ls $PCC/logs/ALERT_${CFG}_* 2>/dev/null)), not starting"; exit 1; }
  echo "$(ts) $CFG: attempt $attempt on GPUs 0-7"
  bash $PCC/scripts/train.sh $CFG 0,1,2,3,4,5,6,7 run >> $PCC/logs/train_$CFG.log 2>&1
  echo "$(ts) $CFG: train.sh exited $?"
done
final || { echo "$(ts) $CFG did not reach step 29999; M3 not started"; exit 1; }
alert && { echo "$(ts) $CFG: alert ($(ls $PCC/logs/ALERT_${CFG}_* 2>/dev/null)); M3 not started"; exit 1; }
for s in 10000 20000 29999; do
  [ -d $PCC/outputs/checkpoints/$CFG/run/$s/params ] || { echo "$(ts) missing $CFG step $s; M3 not started"; exit 1; }
done
echo "$(ts) M2 done: checkpoints $(ls $PCC/outputs/checkpoints/$CFG/run | tr '\n' ' ')"
CELLS=$(python3 $PCC/scripts/cells.py m3)
echo "$(ts) M3 start: $(echo $CELLS | wc -w) cells"
env CELLS="$CELLS" GPUS="0 1 2 3 4 5 6 7" PER_GPU=3 bash $PCC/scripts/run_cells.sh >> $PCC/logs/run_m3.log 2>&1
echo "$(ts) M3 run_cells exited $?"
python3 $PCC/scripts/check_cells.py m3 | tail -n 1
echo "$(ts) m2_m3 done"
