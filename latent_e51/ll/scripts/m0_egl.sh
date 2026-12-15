#!/bin/bash
# M0 render check (GOAL.md sections 3 and 6), same method as layout_test/scripts/m0_egl.sh and
# demo_swap/scripts/m0_egl.sh (used read-only): start 4 processes of contextflow.render_check --child (code_cf clone,
# libero_spatial task 0, init state 0, original rendering) at once on every GPU (CUDA_VISIBLE_DEVICES=k
# MUJOCO_EGL_DEVICE_ID=k) and keep the GPUs whose 4 frames all equal the earlier self-check frame (top std 50.26,
# wrist 63.29, pixel sums 17989059 / 18617173; judged by video_icl/scripts_A/egl_ok.py, used read-only).
# Writes logs/m0/egl_multi_<k>_<j>.txt, logs/m0/egl_good_gpus.txt and outputs/report/render_check_m0.json.
# Start: setsid nohup bash $LL/scripts/m0_egl.sh >> $LL/logs/m0/m0_egl.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
LL=$LL_ROOT
L=$LL/logs/m0
mkdir -p $L $LL/outputs/report
cd $LL/code_cf
echo "$(date -u '+%F %T') $(hostname) render check start, code $(git -C $LL/code_cf describe --tags --always --dirty)"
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
LL = os.environ["LL_ROOT"]
L = LL + "/logs/m0"
res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
       "method": "4 processes of contextflow.render_check --child (code_cf of LL_ROOT) started at once on every GPU, "
                 "CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k",
       "reference": {"top_std": 50.26, "wrist_std": 63.29, "top_sum": 17989059, "wrist_sum": 18617173}, "gpus": {}}
for k in range(8):
    for j in range(1, 5):
        lines = [x for x in open(f"{L}/egl_multi_{k}_{j}.txt") if x.startswith("RESULT ")]
        res["gpus"].setdefault(str(k), []).append(json.loads(lines[-1][7:]) if lines else {"error": "no RESULT line"})
ref = (17989059, 18617173)
res["good_gpus"] = [int(k) for k, v in res["gpus"].items() if all((r.get("top_sum"), r.get("wrist_sum")) == ref for r in v)]
json.dump(res, open(LL + "/outputs/report/render_check_m0.json", "w"), indent=1)
for k, v in res["gpus"].items():
    print(k, [(r.get("top_std"), r.get("wrist_std"), r.get("top_sum"), r.get("wrist_sum")) for r in v])
print("good GPUs:", res["good_gpus"])
EOF
echo "$(date -u '+%F %T') render check done, good GPUs: $(cat $L/egl_good_gpus.txt)"
