#!/bin/bash
# Machine D: which physical GPU does MuJoCo's EGL context land on for MUJOCO_EGL_DEVICE_ID=k (with
# CUDA_VISIBLE_DEVICES=k, as contextflow.vid_eval sets them)? Renders one tiny scene per k, holds the context for 20 s
# and prints the per-GPU memory difference (nvidia-smi) against a snapshot taken just before.
source /high_perf_store3/users/fuhu/zero-wam/video_icl/env_D.sh
for k in ${*:-0 1 2 3 4 5 6 7}; do
  before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' ')
  CUDA_VISIBLE_DEVICES=$k MUJOCO_EGL_DEVICE_ID=$k MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python - <<'EOF' &
import time
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 1'/><geom type='sphere' size='0.1'/></worldbody></mujoco>")
r = mujoco.Renderer(m, 224, 224)
d = mujoco.MjData(m)
r.update_scene(d)
img = r.render()
print("rendered", img.shape, int(img.sum()), flush=True)
time.sleep(20)
EOF
  sleep 12
  after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' ')
  wait
  python3 -c "
b=list(map(int,'$before'.split())); a=list(map(int,'$after'.split()))
d=[x-y for x,y in zip(a,b)]
print('MUJOCO_EGL_DEVICE_ID=$k: memory change per physical GPU (MiB):', d, '-> GPU', max(range(len(d)), key=lambda i: d[i]))"
done
