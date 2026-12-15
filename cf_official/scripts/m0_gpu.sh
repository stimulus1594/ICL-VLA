#!/bin/bash
# M0 GPU checks (GOAL.md section 8):
#   1. a real S1 request (scripts/m0_render.py request, our client env, GPU 0 for EGL);
#   2. rendering consistency on O2 init state 0: official LIBERO submodule without the colour fix, our env without and
#      with it, against LeRobot episode 821 frame 0 (scripts/m0_render.py frames / compare);
#   3. the three runs load and infer the S1 request on GPU 1, 2, 3 (scripts/m0_gpu_load.py, server env), one process
#      per run; the demo episode comes from the InjectDemoFromCustomDataset log line.
# Writes logs/m0/gpu_load_<run>.{log,json}, logs/m0/render/*, outputs/report/{render_consistency_m0,gpu_load_m0}.json.
# Start: setsid nohup bash $CO/scripts/m0_gpu.sh >> $CO/logs/m0/m0_gpu.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
L=$CO/logs/m0
R=$L/render
mkdir -p $L $R $CO/outputs/report
echo "$(date -u '+%F %T') $(hostname) M0 GPU checks start"
(
  source $CO/env_client.sh; cd $CO/.cache/tmp
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python $CO/scripts/m0_render.py request $L/s1_request.npz > $L/s1_request.log 2>&1
  for m in ours_default ours_colorspace; do
    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python $CO/scripts/m0_render.py frames $m $R > $R/$m.log 2>&1
  done
)
(
  source $CO/env_official_client.sh; cd $CO/.cache/tmp
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python $CO/scripts/m0_render.py frames official_default $R > $R/official_default.log 2>&1
)
(source $CO/env_client.sh; cd $CO/.cache/tmp; python $CO/scripts/m0_render.py compare $R > $R/compare.log 2>&1)
cp $R/render_consistency_m0.json $CO/outputs/report/render_consistency_m0.json
echo "$(date -u '+%F %T') request and render consistency done: $(tail -1 $L/s1_request.log)"
g=1
for run in run1 run2 run3; do
  ( source $CO/env_server.sh; mkdir -p $CO/.cache/tmp/m0_$run; cd $CO/.cache/tmp/m0_$run
    XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$g $SERVER_PY $CO/scripts/m0_gpu_load.py $L/s1_request.npz $L/gpu_load_$run.json $run > $L/gpu_load_$run.log 2>&1 ) &
  g=$((g + 1))
done
wait
python3 - <<'EOF'
import json, re, socket, time
L = "/high_perf_store3/users/fuhu/zero-wam/cf_official/logs/m0"
res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "runs": {}}
for g, run in enumerate(("run1", "run2", "run3"), start=1):
    log = open(f"{L}/gpu_load_{run}.log").read()
    eps = re.findall(r"\[InjectDemoFromCustomDataset\] Test task: '(.*)' \(index=(\d+)\), demo episode\(s\): \[([\d, ]+)\]", log)
    try:
        r = json.load(open(f"{L}/gpu_load_{run}.json"))
    except FileNotFoundError:
        r = {}
    res["runs"][run] = {"gpu": g, **r.get(run, {"error": "no result"}), "env": r.get("env"),
                        "demo_log_lines": [{"prompt": p, "task_index": int(i), "episodes": [int(x) for x in e.split(",")]} for p, i, e in eps]}
res["all_ok"] = all(v.get("actions_shape") == [50, 7] and v.get("actions_finite") and
                    v["demo_log_lines"] and all(d["episodes"] == [1278] for d in v["demo_log_lines"]) for v in res["runs"].values())
json.dump(res, open("/high_perf_store3/users/fuhu/zero-wam/cf_official/outputs/report/gpu_load_m0.json", "w"), indent=1)
print(json.dumps(res, indent=1))
EOF
echo "$(date -u '+%F %T') M0 GPU checks done"
