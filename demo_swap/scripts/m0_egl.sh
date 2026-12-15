#!/bin/bash
# M0 render check (GOAL.md section 8): start 4 render processes at once on every GPU (CUDA_VISIBLE_DEVICES=k
# MUJOCO_EGL_DEVICE_ID=k, libero_spatial task 0, init state 0, contextflow.render_check --child copied from the
# video_icl branch) and keep the GPUs whose 4 frames all equal the earlier self-check frame (top std 50.26, wrist 63.29,
# pixel sums 17989059 / 18617173; video_icl/scripts_A/egl_ok.py, used read-only).
# Writes logs/m0/egl_multi_<k>_<j>.txt, logs/m0/egl_good_gpus.txt and outputs/report/render_check_m0.json.
source /high_perf_store3/users/fuhu/zero-wam/demo_swap/env.sh
export PYTHONDONTWRITEBYTECODE=1
L=$SW_ROOT/logs/m0
mkdir -p $L
cd $SW_ROOT/code
for k in 0 1 2 3 4 5 6 7; do for j in 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$k MUJOCO_EGL_DEVICE_ID=$k python -m contextflow.render_check --child > $L/egl_multi_${k}_$j.txt 2>&1 &
done; done
wait
good=""
for k in 0 1 2 3 4 5 6 7; do
  python $ZW_ROOT/video_icl/scripts_A/egl_ok.py $L/egl_multi_${k}_1.txt $L/egl_multi_${k}_2.txt $L/egl_multi_${k}_3.txt $L/egl_multi_${k}_4.txt && good="$good $k"
done
echo $good > $L/egl_good_gpus.txt
python - <<'EOF'
import json, os, socket, time
L = os.environ["SW_ROOT"] + "/logs/m0"
res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
       "method": "4 processes of contextflow.render_check --child started at once on every GPU, CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k",
       "reference": {"top_std": 50.26, "wrist_std": 63.29, "top_sum": 17989059, "wrist_sum": 18617173}, "gpus": {}}
for k in range(8):
    for j in range(1, 5):
        lines = [x for x in open(f"{L}/egl_multi_{k}_{j}.txt") if x.startswith("RESULT ")]
        res["gpus"].setdefault(str(k), []).append(json.loads(lines[-1][7:]) if lines else {"error": "no RESULT line"})
ref = (17989059, 18617173)
res["good_gpus"] = [int(k) for k, v in res["gpus"].items() if all((r.get("top_sum"), r.get("wrist_sum")) == ref for r in v)]
json.dump(res, open(os.environ["SW_ROOT"] + "/outputs/report/render_check_m0.json", "w"), indent=1)
for k, v in res["gpus"].items():
    print(k, [(r.get("top_std"), r.get("wrist_std"), r.get("top_sum"), r.get("wrist_sum")) for r in v])
print("good GPUs:", res["good_gpus"])
EOF
