"""ici_rr M0 diagnostic: the frame of contextflow.render_check (libero_spatial task 0, init state 0, seed 7, after the
10 settle steps, rotated + resize_with_pad to 224) rendered on one EGL device and saved, then compared pixel by pixel.
Client environment (env_client.sh), run from $RC/clones/pb_code like render_check.

  render:  CUDA_VISIBLE_DEVICES=g MUJOCO_EGL_DEVICE_ID=g python $RC/scripts/rr_render_diff.py render <out.npz>
  compare: python $RC/scripts/rr_render_diff.py compare <ref.npz> <other.npz> [...]
"""

from __future__ import annotations

import json
import sys

import numpy as np


def render(out: str) -> None:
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
    np.savez(out, top=image, wrist=wrist)
    print(json.dumps({"out": out, "top_sum": int(image.astype(np.int64).sum()),
                      "wrist_sum": int(wrist.astype(np.int64).sum())}))


def compare(ref: str, others: list[str]) -> None:
    r = np.load(ref)
    for o in others:
        d = np.load(o)
        rec = {"ref": ref, "other": o}
        for k in ("top", "wrist"):
            diff = d[k].astype(np.int64) - r[k].astype(np.int64)
            px = np.any(diff != 0, axis=-1)
            ys, xs = np.nonzero(px)
            rec[k] = {"sum_diff": int(diff.sum()), "pixels_differ": int(px.sum()), "of": int(px.size),
                      "max_abs": int(np.abs(diff).max()), "mean_abs_over_differing": float(np.abs(diff[px]).mean())
                      if px.any() else 0.0,
                      "bbox_yx": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if px.any() else None}
        print(json.dumps(rec))


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3:])
