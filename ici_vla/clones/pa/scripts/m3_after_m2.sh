#!/bin/bash
# Start M3 (pi0_check GOAL.md 5, part A) once M2 is over: waits until both trainings logged "[pc_train] done", their
# processes are gone and checkpoints 10000 / 20000 / 29999 (with assets/.../norm_stats.json) exist for pc_a32 and
# pc_a40, then checks the LeRobot dataset once more and starts scripts/run_cells.sh SET=m3 TAG=M3 (24 slots:
# 3 server / client pairs on each of GPUs 0-7). Does nothing if an alert of the training watch exists.
# start: setsid nohup bash $PA/scripts/m3_after_m2.sh >> $PA/logs/m3/m3_after_m2.log 2>&1 < /dev/null &
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
L=/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero
mkdir -p $PA/logs/m3
ts() { date -u '+%F %T'; }
ready() {
  local c s
  for c in pc_a32 pc_a40; do
    grep -q "\[pc_train\] done $c/run" $PA/logs/train/${c}_run.log 2>/dev/null || return 1
    for s in 10000 20000 29999; do
      [ -f $PA/checkpoints/$c/run/$s/assets/physical-intelligence/libero/norm_stats.json ] || return 1
      [ -d $PA/checkpoints/$c/run/$s/params ] || return 1
    done
  done
  for p in /proc/[0-9]*; do
    case "$( { tr '\0' ' ' < $p/cmdline; } 2>/dev/null )" in *"-m pc_train "*) return 1 ;; esac
  done
  return 0
}
echo "$(ts) $(hostname) waiting for M2 (PA $(git -C $PA describe --tags --always --dirty))"
until ready; do
  if [ -s $PA/outputs/train/ALERTS.md ]; then echo "$(ts) training alert present, not starting M3"; exit 1; fi
  sleep 300
done
n=$(find -L $L/meta $L/data -newermt "2026-12-04 16:00:00 UTC" | wc -l)
echo "$(ts) M2 over; LeRobot files newer than the reference: $n"
{ echo; echo "## $(ts) M2 over, M3 started (auto: scripts/m3_after_m2.sh, $(hostname))"
  for c in pc_a32 pc_a40; do echo "- $c checkpoints: $(ls $PA/checkpoints/$c/run | tr '\n' ' ')"; done
  echo "- LeRobot meta/ and data/ files newer than 2026-12-04 16:00:00 UTC: $n"; } >> $PA/PROGRESS.md
[ "$n" -eq 0 ] || { echo "$(ts) LeRobot dataset changed, not starting M3"; exit 1; }
sleep 30
cd $PA
exec env SET=m3 TAG=M3 LD=$PA/logs/m3/cells bash $PA/scripts/run_cells.sh >> $PA/logs/m3/run_cells.log 2>&1
