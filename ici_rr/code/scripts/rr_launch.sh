#!/usr/bin/env bash
# ici_rr: preflight (scripts/rr_preflight.py) and launch of one group's run_queue.py with setsid nohup, exactly the
# command of GOAL.md 3.3 (8 GPUs, --slots 1, --base_port 8400, the group's policy / encoder / --threshold from
# outputs/cells/groups.json). Prints the run_queue.py pid (= its session id).
#   bash scripts/rr_launch.sh <group> <tag> <milestone dir: m1|m2>
set -euo pipefail
export RC=/high_perf_store3/users/fuhu/zero-wam/ici_rr/code
export IV0=/high_perf_store3/users/fuhu/zero-wam/ici_vla
g=$1; tag=$2; m=$3
python3 $RC/scripts/rr_preflight.py --group $g --tag $tag --out $RC/outputs/$m/preflight_$tag.json > /dev/null || {
  echo "[rr_launch] preflight failed: $RC/outputs/$m/preflight_$tag.json"; exit 1; }
read -r thr pol enc < <(python3 -c "
import json; s = json.load(open('$RC/outputs/cells/groups.json'))['$g']
print(repr(float(s['threshold'])), s['policy'], s['encoder'] or '-')")
extra=""
[ "$enc" != "-" ] && extra="--encoder $enc"
cmd="python3 $RC/scripts/run_queue.py --cells $RC/outputs/cells/$g.json --gpus 0,1,2,3,4,5,6,7 --slots 1 --tag $tag --policy $pol $extra --threshold $thr --base_port 8400"
echo "[rr_launch] $(date -u '+%F %T') $cmd" | tee -a $RC/logs/$tag.log
env -u PYTHONPATH RR_CMD="$cmd" RR_LOG="$RC/logs/$tag.log" bash -c 'source $RC/env.sh; setsid nohup $RR_CMD >> $RR_LOG 2>&1 < /dev/null &'
for i in $(seq 1 30); do
  pid=$(python3 -c "
import os
for x in os.listdir('/proc'):
    if x.isdigit():
        try: c = open(f'/proc/{x}/cmdline', 'rb').read().split(b'\0')
        except OSError: continue
        if b'$RC/scripts/run_queue.py' in c and b'$tag' in c: print(x)")
  [ -n "$pid" ] && break
  sleep 1
done
echo "[rr_launch] run_queue.py pid $pid (sid $(awk '{print $6}' /proc/$pid/stat))" | tee -a $RC/logs/$tag.log
