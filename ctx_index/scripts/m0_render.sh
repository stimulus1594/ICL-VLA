#!/bin/bash
# M0 render self-check (GOAL.md section 8): contextflow.render_check of the clone (ctx_index/code, copied from
# layout_test/code_cf) renders libero_spatial task 0 from init state 0 after the 10 settle steps on every GPU at once
# (CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k); expected top_sum 17989059, wrist_sum 18617173 on all 8 GPUs.
# scripts/proc_watch.py records the files the render processes have open (no file of the old shared directory).
# Start: setsid nohup bash $CI/scripts/m0_render.sh >> $CI/logs/m0/render_check.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/ctx_index/env.sh
CI=$CI_ROOT
mkdir -p $CI/outputs/m0 $CI/logs/m0
cd $CI/code
echo "$(date -u '+%F %T') $(hostname) render check start, code $(git -C $CI/code describe --tags --always --dirty)"
python $CI/scripts/proc_watch.py --pattern 'contextflow\.render_check' --out $CI/logs/m0/proc_render.json \
  --until_gone --grace 15 --interval 0.2 &
W=$!
sleep 1
python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $CI/outputs/m0/render_check.json
rc=$?
wait $W
python - <<'EOF'
import json
r = json.load(open("/high_perf_store3/users/fuhu/zero-wam/ctx_index/outputs/m0/render_check.json"))
ref = (17989059, 18617173)
good = [g for g, v in r["gpus"].items() if (v.get("top_sum"), v.get("wrist_sum")) == ref]
print("GPUs equal to 17989059 / 18617173:", good, "all 8:", len(good) == 8)
EOF
echo "$(date -u '+%F %T') render check done (exit $rc)"
