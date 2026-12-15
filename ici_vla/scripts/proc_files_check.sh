#!/usr/bin/env bash
# GOAL.md 2: no process of this task opens anything under the old shared directory. Starts a server (fake replay
# server, the VLA-0 server, or iv.server as in M4: a policy (the untrained Qwen3-VL-4B-Instruct as r3, at least 684
# generated tokens), the RD-Encoder, the library and the VLM planner), runs one client (2 trials of libero_spatial 6;
# replan 8 for VLA-0's 8-step chunks, else 25) against it, and every second
# while the client runs collects the paths in /proc/<pid>/maps and /proc/<pid>/fd of the server, its process group
# and the client; then prints, per process, how many distinct paths it had open / mapped and how many of them are
# under the old /high_perf_store3/users/fuhu/shared or under /high_perf_store3/users/fuhu/.cache (which holds the
# old LeRobot symlink .../huggingface/lerobot/physical-intelligence/libero; /proc shows resolved paths, so a file
# read through the symlink appears under the old shared dir) -- expected: none of either -- plus the LIBERO / shared
# paths it used.
#   bash scripts/proc_files_check.sh <fake|vla0|ivserver> <gpu> <port> >> logs/m1/proc_files_check.txt
set -uo pipefail
IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla
kind=$1; gpu=$2; port=$3
OLD=/high_perf_store3/users/fuhu/shared
HOMECACHE=/high_perf_store3/users/fuhu/.cache
log=$IV/logs/m1/proc_${kind}_server.log
tmp=$IV/.cache/tmp/proc_check/$kind.$$
mkdir -p $tmp
case $kind in
  fake) cmd="source $IV/env_client.sh; cd $IV; exec python -m iv.fake_server --port $port";
        model=fake; lib=train; pl=none; extra=""; replan=25;;
  vla0) cmd="source $IV/env.sh; export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$IV/third_party/vla0:$IV/third_party/vla0/libs/RoboVerse:$IV; exec $IV/envs/vla0/bin/python -m iv.vla0_server --port $port";
        model=vla0; lib=none; pl=none; extra="--send_raw_256 1"; replan=8;;
  ivserver) cmd="source $IV/env.sh; export CUDA_VISIBLE_DEVICES=$gpu; cd $IV; exec $IV/envs/vlm/bin/python -m iv.server --port $port --policy r3=$IV/models/Qwen3-VL-4B-Instruct --encoder $IV/outputs/retriever/round_1 --min_new_tokens 684";
        model=r3; lib=train; pl=vlm; extra=""; replan=25;;
esac
setsid bash -c "$cmd" > $log 2>&1 < /dev/null &
spid=$!
for i in $(seq 1 180); do grep -q "serving on" $log && break; sleep 5; done
(
  source $IV/env_client.sh
  export CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu
  cd $IV
  exec python -m iv.eval_main --perturb none --instruction true --render colorspace_linear --port $port --model $model \
    --library $lib --planner $pl $extra --suite libero_spatial --task_ids 6 --exclude "" --num_trials 2 \
    --init_offset 0 --seed 7 --replan_steps $replan --out_dir $tmp/out --video 0
) > $IV/logs/m1/proc_${kind}_client.log 2>&1 &
cpid=$!
while kill -0 $cpid 2>/dev/null; do
  for p in $(pgrep -g $spid) $cpid $(pgrep -P $cpid); do
    [ -d /proc/$p ] || continue
    { awk '{print $6}' /proc/$p/maps 2>/dev/null; ls -l /proc/$p/fd 2>/dev/null | awk '{print $NF}'; } \
      | grep "^/" >> $tmp/paths_$p.txt
    [ -f $tmp/cmd_$p.txt ] || tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | head -c 100 > $tmp/cmd_$p.txt
  done
  sleep 1
done
echo "== $(date -u) $kind (server pid $spid, client pid $cpid; client exit $(tail -n 1 $IV/logs/m1/proc_${kind}_client.log | head -c 120))"
total=0; totalc=0
for f in $tmp/paths_*.txt; do
  p=${f##*paths_}; p=${p%.txt}
  sort -u $f -o $f
  o=$(grep -c "^$OLD/" $f || true)
  c=$(grep -c "^$HOMECACHE/" $f || true)
  total=$((total + o)); totalc=$((totalc + c))
  echo "  pid $p ($(cat $tmp/cmd_$p.txt)): $(wc -l < $f) distinct paths, under the old shared dir: $o, under $HOMECACHE: $c"
  grep -E "LIBERO|libero_config|/shared/|lerobot" $f | sed 's/^/      /' | head -6
done
echo "  TOTAL under $OLD: $total; under $HOMECACHE: $totalc"
kill -TERM -$spid 2>/dev/null; sleep 15; kill -KILL -$spid 2>/dev/null
rm -rf $tmp
