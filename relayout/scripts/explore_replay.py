"""Exploration: native replay of one LIBERO HDF5 demo (regenerate.py protocol, texture colour fix), timing, the OSC
gain (achieved EE displacement per commanded action) and a comparison with the converted LeRobot episodes of the task."""
import json
import pathlib
import sys
import time

import h5py
import numpy as np

from eicl.cf_colorspace_eval import patch_texture_colorspace

patch_texture_colorspace()
from libero_icl import common  # noqa: E402
from libero_icl.regenerate import is_noop  # noqa: E402

suite_name, suite_tid, cf_tid, demo_key = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
suite = common.get_suite(suite_name)
task = suite.get_task(suite_tid)
raw = h5py.File(f"/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5/{suite_name}/{task.name}_demo.hdf5", "r")["data"]
demo = raw[demo_key]
acts, states = demo["actions"][()], demo["states"][()]
env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=0)
t0 = time.time()
env.reset()
obs = env.set_init_state(states[0])
for _ in range(common.NUM_STEPS_WAIT):
    obs, _, done, _ = env.step(common.DUMMY_ACTION)
kept, P, S, tops = [], [], [], []
for a in acts:
    prev = kept[-1] if kept else None
    if is_noop(a, prev):
        continue
    P.append(np.array(obs["robot0_eef_pos"]))
    S.append(common.obs_to_state(obs))
    top, wrist = common.obs_to_images(obs)
    tops.append(top)
    kept.append(a)
    obs, _, done, _ = env.step(a.tolist())
P.append(np.array(obs["robot0_eef_pos"]))
dt = time.time() - t0
kept = np.array(kept)
P = np.array(P)
dP = np.diff(P, axis=0)
cmd = 0.05 * kept[:, :3]
alpha = float((dP * cmd).sum() / (cmd * cmd).sum())
# lagged model dP_t = a1*cmd_t + a2*dP_{t-1}
X = np.concatenate([cmd[1:].reshape(-1, 1), dP[:-1].reshape(-1, 1)], 1)
coef = np.linalg.lstsq(X, dP[1:].reshape(-1), rcond=None)[0]
print(f"done={done} len={len(kept)} raw={len(acts)} {dt:.1f}s ({dt / len(kept) * 1000:.0f} ms/step)")
print(f"alpha (dP ~ alpha*0.05*a) = {alpha:.3f}; lagged fit a1={coef[0]:.3f} a2={coef[1]:.3f}")
g = kept[:, -1]
print("gripper switches", np.nonzero(np.diff(g))[0])
print("z traj around close:", np.round(P[np.nonzero(np.diff(g))[0][0] - 3: np.nonzero(np.diff(g))[0][0] + 25, 2], 3).tolist())
# compare with LeRobot-converted episodes of the task
best = None
for ep in sorted(pathlib.Path(f"/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/libero4/task_{cf_tid}").glob("ep_*")):
    st = np.load(ep / "state.npy")
    n = min(len(st), len(S))
    err = float(np.abs(st[:n] - np.array(S)[:n]).mean()) + abs(len(st) - len(S)) * 1e-3
    if best is None or err < best[0]:
        best = (err, ep, len(st))
print("closest LeRobot episode:", best)
ep = best[1]
lt = np.load(ep / "top_image.npy", mmap_mode="r")
for k in [0, len(tops) // 2]:
    if k < len(lt):
        d = np.abs(lt[k].astype(int) - tops[k].astype(int))
        print(f"frame {k}: mean |diff| {d.mean():.2f}, frac>20: {(d > 20).mean():.4f}; means {lt[k].mean():.1f} vs {tops[k].mean():.1f}")
np.save("/tmp/explore_tops.npy", np.stack([tops[0], lt[0]]))
