#!/bin/bash
# M0 render self-check (GOAL.md section 12): contextflow.render_check of the clone renders libero_spatial task 0 from
# init state 0 after the 10 settle steps on every GPU at once (CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k); reference
# top_sum 17989059, wrist_sum 18617173 (only a reference). Run twice (repeat check). proc_watch records the open files.
# Start: setsid nohup bash $PSR/scripts/m0_render.sh >> $PSR/logs/m0/render_check.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/env.sh
mkdir -p $PSR/outputs/m0 $PSR/logs/m0
cd $PSR/code
for rep in 1 2; do
  echo "$(date -u '+%F %T') $(hostname) render check $rep start, code $(git -C $PSR/code describe --tags --always --dirty)"
  python $PSR/scripts/proc_watch.py --pattern 'contextflow\.render_check' --out $PSR/logs/m0/proc_render_$rep.json \
    --until_gone --grace 15 --interval 0.2 &
  W=$!
  sleep 1
  python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $PSR/outputs/m0/render_check_$rep.json
  rc=$?
  wait $W
  echo "$(date -u '+%F %T') render check $rep done (exit $rc)"
done
python - <<'PY'
import json
ref = (17989059, 18617173)
for rep in (1, 2):
    r = json.load(open(f"/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/outputs/m0/render_check_{rep}.json"))
    good = [g for g, v in r["gpus"].items() if (v.get("top_sum"), v.get("wrist_sum")) == ref]
    print(rep, "GPUs equal to reference:", good, "all identical:", r["all_identical"],
          {g: (v.get("top_sum"), v.get("wrist_sum"), v.get("top_std"), v.get("wrist_std")) for g, v in r["gpus"].items()})
PY
