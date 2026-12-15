"""Copied from cappro/code/contextflow/render_check.py (video_icl commit 73fdea5, sha256 0a192244...1436) for pi0_check
GOAL.md 8 A-M0; only change: the child process is started as module pc_render_check (this file in $PA/lib) instead
of contextflow.render_check. Run in env_client.sh:

  python -m pc_render_check --gpus 0,1,2,3,4,5,6,7 --out $PA/outputs/report/render_check.json

Original docstring:
EGL render self-check (video_icl GOAL.md A-M0): render libero_spatial task 0 from init state 0 on every GPU and
print the pixel standard deviation of the top (agentview) and wrist images, as fed to the policy (rotated 180 degrees,
resize_with_pad to 224) after the 10 settle steps of the eval loop. Normal values: top about 49-50, wrist about 63.
Broken EGL devices give blank frames (std near 0) or values that differ between GPUs.

  source $VID/env.sh
  python -m contextflow.render_check --gpus 0,1,2,3,4,5,6,7 --out $VID_ROOT/outputs/report/render_check.json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time


def render_one() -> dict:
    import numpy as np

    from libero_icl import common

    suite = common.get_suite("libero_spatial")
    task = suite.get_task(0)
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(common.DUMMY_ACTION)
    image, wrist = common.obs_to_images(obs)
    env.close()
    return {"top_std": round(float(image.std()), 2), "wrist_std": round(float(wrist.std()), 2),
            "top_mean": round(float(image.mean()), 2), "wrist_mean": round(float(wrist.mean()), 2),
            "top_sum": int(image.astype(np.int64).sum()), "wrist_sum": int(wrist.astype(np.int64).sum())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default=None)
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        print("RESULT " + json.dumps(render_one()), flush=True)
        return
    procs = {}
    for g in args.gpus.split(","):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        procs[g] = subprocess.Popen([sys.executable, "-m", "pc_render_check", "--child"], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "gpus": {}}
    for g, pr in procs.items():
        out, _ = pr.communicate()
        line = [x for x in out.splitlines() if x.startswith("RESULT ")]
        res["gpus"][g] = json.loads(line[-1][7:]) if line else {"error": out[-2000:]}
        print(f"gpu {g}: {res['gpus'][g]}", flush=True)
    ok = [r for r in res["gpus"].values() if "top_std" in r]
    res["all_identical"] = len({(r["top_sum"], r["wrist_sum"]) for r in ok}) == 1 and len(ok) == len(procs)
    print(f"all GPUs rendered identical frames: {res['all_identical']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
