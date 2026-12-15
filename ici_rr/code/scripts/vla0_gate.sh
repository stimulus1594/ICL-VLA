#!/usr/bin/env bash
# VLA-0 official checkpoint on the 4 gate tasks (GOAL.md 4.4, 5): TS1 = libero_spatial 6, TS2 = libero_spatial 4,
# TO1 = libero_object 9, TO2 = libero_object 4, init states 0-9, seed 7, our evaluation loop + layout_eval
# (--perturb none, colour fix), replan_steps 8 (the checkpoint's horizon), no ensemble, the client sends the rotated
# 256x256 renders. One VLA-0 server (envs/vla0) and one client (conda_envs/openpi) per task, on GPUs 0-3.
#   bash scripts/vla0_gate.sh            (results: outputs/eval/vla0/none/none/<suite>/task_XX.json)
set -uo pipefail
IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla
LOG=$IV/logs/m1/vla0_gate
mkdir -p $LOG
cells=("libero_spatial 6 0" "libero_spatial 4 1" "libero_object 9 2" "libero_object 4 3")
pids=()
for c in "${cells[@]}"; do
  set -- $c
  suite=$1; tid=$2; gpu=$3; port=$((8200 + gpu))
  (
    source $IV/env.sh
    export CUDA_VISIBLE_DEVICES=$gpu
    export PYTHONPATH=$IV/third_party/vla0:$IV/third_party/vla0/libs/RoboVerse:$IV
    exec $IV/envs/vla0/bin/python -m iv.vla0_server --port $port >> $LOG/server_${suite}_${tid}.log 2>&1
  ) &
  spid=$!
  for i in $(seq 1 120); do grep -q "serving on" $LOG/server_${suite}_${tid}.log 2>/dev/null && break; sleep 5; done
  (
    source $IV/env_client.sh
    export CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu
    cd $IV
    python -m iv.eval_main --perturb none --instruction true --render colorspace_linear --port $port \
      --model vla0 --library none --planner none --send_raw_256 1 --suite $suite --task_ids $tid --exclude "" \
      --num_trials 10 --init_offset 0 --seed 7 --replan_steps 8 --out_dir $IV/outputs/eval/vla0/none/none/$suite \
      >> $LOG/client_${suite}_${tid}.log 2>&1
    echo "client exit $?" >> $LOG/client_${suite}_${tid}.log
    kill $spid
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "vla0 gate done $(date -u)"
