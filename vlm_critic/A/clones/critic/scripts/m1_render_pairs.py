"""M1: pixel-aligned image pairs for the image unification (recorded states only, no action replay).

gx jobs (one per gxllll task): states of hdf5 demos rendered
    x = 'default' textures at 256x256 (what the gxllll rollouts look like, before openpi's 180-degree rotation)
    y = 'linear' textures at 128x128 (what the hdf5 frames look like)
  MuJoCo caches decoded texture files by name inside a process, so the texture mode of the first compile wins. Each
  process therefore renders in one mode only (--mode default -> pairs/gx_default/, --mode linear -> pairs/gx_linear/
  and pairs/mh/); the translator script joins x and y on (demo, t).
  translator training uses demos 0, 5, ..., 40 of training tasks; demos 45 and 47 of training tasks and demos 0, 5 of the
  held-out tasks are only for validation (val = True).
mh jobs (one per minhao task): x = last continuation frame of every branch rollout (minhao's own renderer),
    y = 'linear' 128x128 render of the rollout's recorded final_state. val = demo 45-49 or held-out task.

Output: critic/.cache/pairs/<gx_default|gx_linear|mh>/<task>.npz
Usage: python scripts/m1_render_pairs.py --mode default|linear --worker I --num_workers N
       (MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES)
"""

from __future__ import annotations

import argparse
import os
import time
import traceback

import h5py
import numpy as np

from crit import data as D
from crit.render import StateRenderer

OUT = f"{D.CR}/.cache/pairs"
STEP = 8


def jobs() -> list[tuple[str, str, str]]:
    out = [("gx", s, t) for s in D.GX_SUITES for t in D.task_map()[s]]
    out += [("mh", "libero_spatial", t) for t in D.mh_tasks()]
    return out


def gx_job(suite: str, task: str, mode: str) -> dict:
    held = D.is_heldout_task(suite, task)
    demos = [(0, True), (5, True)] if held else [(k, False) for k in range(0, 45, 5)] + [(45, True), (47, True)]
    r = StateRenderer(suite, task, mode, 256 if mode == "default" else 128)
    keys = ("x_agent", "x_wrist") if mode == "default" else ("y_agent", "y_wrist", "h5_agent", "h5_wrist")
    rec = {k: [] for k in keys + ("demo", "t", "val")}
    with h5py.File(D.hdf5_path(suite, task), "r") as h:
        for k, val in demos:
            g = h[f"data/demo_{k}"]
            states = g["states"][()]
            r.load(g.attrs["model_file"])
            if mode == "linear":
                ag, wr = g["obs/agentview_rgb"][()], g["obs/eye_in_hand_rgb"][()]
            for t in list(range(1, len(states), STEP)):
                a, w = r.render(states[t])
                if mode == "default":
                    rec["x_agent"].append(a)
                    rec["x_wrist"].append(w)
                else:
                    rec["y_agent"].append(a)
                    rec["y_wrist"].append(w)
                    rec["h5_agent"].append(ag[t - 1])
                    rec["h5_wrist"].append(wr[t - 1])
                rec["demo"].append(k)
                rec["t"].append(t)
                rec["val"].append(val)
    r.close()
    return {k: np.stack(v) if k.endswith(("agent", "wrist")) else np.asarray(v) for k, v in rec.items()}


def mh_job(task: str) -> dict:
    held = D.is_heldout_task("libero_spatial", task)
    r_lin = StateRenderer("libero_spatial", task, "linear", 128)
    rec = {k: [] for k in ("x_agent", "x_wrist", "y_agent", "y_wrist", "demo", "t", "rung", "val")}
    with h5py.File(D.hdf5_path("libero_spatial", task), "r") as h:
        for k in range(D.N_DEMOS):
            xml = h[f"data/demo_{k}"].attrs["model_file"]
            r_lin.load(xml)
            res = D.mh_result(task, k)
            for t in res["branch_indices"]:
                for ri, rung in enumerate(D.MH_RUNGS):
                    b = D.read_mh_branch(task, k, t, rung)
                    ya, yw = r_lin.render(b["final_state"])
                    for key, v in (("x_agent", b["agent"][-1]), ("x_wrist", b["wrist"][-1]), ("y_agent", ya),
                                   ("y_wrist", yw), ("demo", k), ("t", t), ("rung", ri),
                                   ("val", held or k in D.HELDOUT_DEMOS)):
                        rec[key].append(v)
    r_lin.close()
    return {k: np.stack(v) if k.endswith(("agent", "wrist")) else np.asarray(v) for k, v in rec.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["default", "linear"], required=True)
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--num_workers", type=int, required=True)
    args = ap.parse_args()
    todo = [j for j in jobs() if not (j[0] == "mh" and args.mode == "default")]
    for i, (kind, suite, task) in enumerate(todo):
        if i % args.num_workers != args.worker:
            continue
        path = f"{OUT}/{kind if kind == 'mh' else 'gx_' + args.mode}/{task}.npz"
        if os.path.exists(path):
            print(f"skip {path}", flush=True)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        t0 = time.time()
        try:
            rec = gx_job(suite, task, args.mode) if kind == "gx" else mh_job(task)
            np.savez_compressed(path + ".tmp.npz", **rec)
            os.replace(path + ".tmp.npz", path)
            print(f"done {kind} {task} n={len(rec['t'])} {time.time() - t0:.0f}s", flush=True)
        except Exception:
            print(f"FAIL {kind} {task}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
