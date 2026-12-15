#!/bin/bash
# M2 (pi0_check GOAL.md 3.5): both trainings at once (pc_a32 on GPUs 0-3, pc_a40 on GPUs 4-7, exp "run", 30k steps,
# checkpoints 10000 / 20000 / 29999 kept), then the watch (lib/pc_monitor.py: loss every 1000 steps into PROGRESS.md,
# alerts, hourly LeRobot / disk checks).
# start: bash $PA/scripts/m2_start.sh   (each process is started with setsid nohup)
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
mkdir -p $PA/logs/train
for c in pc_a32 pc_a40; do
  [ -e $PA/checkpoints/$c/run ] && { echo "$PA/checkpoints/$c/run exists; use scripts/train.sh $c --resume" >&2; exit 2; }
done
for c in pc_a32 pc_a40; do
  setsid nohup bash $PA/scripts/train.sh $c >> $PA/logs/train/${c}_run.log 2>&1 < /dev/null &
  echo "$(date -u '+%F %T') started $c (pid $!)"
done
sleep 60
setsid nohup env PYTHONPATH=$PA/lib PYTHONDONTWRITEBYTECODE=1 /root/miniconda3/bin/python3 -m pc_monitor watch --exp run \
  --interval 300 >> $PA/logs/train/monitor.log 2>&1 < /dev/null &
echo "$(date -u '+%F %T') started the watch (pid $!)"
