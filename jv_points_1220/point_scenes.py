"""Training-only random placement and calibration. No camera matrices in the deployed actor."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import open_samples as src
from protocol import array_hash, require

BLOCK = 12
BLOCKS = 48


def plan(block, offset):
    require(0 <= block < BLOCKS and 0 <= offset < BLOCK, "layout index")
    part = block // 3
    k = src.LAYOUTS[block % 3]
    val = part >= 14
    init = 24 + (offset + part) % 6 if val else (offset + part * 11) % 24
    return k, init, val, 6_640_031 + block * BLOCK + offset


def uniform(rng):
    # Rand layout without ordering by class, including the area on either side of the tool.
    for attempt in range(24):
        points = []
        for xy in rng.uniform([-0.215, -0.253], [0.163, 0.083], (350, 2)):
            if all(np.linalg.norm(xy - p) > 0.115 for p in points):
                points.append(xy)
            if len(points) == 6:
                return np.array(points)
    raise ValueError("layout")


def poses(env, names):
    return np.stack([env.sim.data.body_xpos[env.env.obj_body_id[n]].copy() for n in names])


def project(env, xyz):
    from robosuite.macros import IMAGE_CONVENTION
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    p = get_camera_transform_matrix(env.sim, "agentview", 256, 256)
    h = np.column_stack((xyz, np.ones(len(xyz)))) @ p.T
    uv = h[:, :2] / h[:, 2:3] / 256
    uv[:, 0] = 1 - uv[:, 0]
    if IMAGE_CONVENTION == "opencv":
        uv[:, 1] = 1 - uv[:, 1]
    require(np.isfinite(uv).all() and ((uv > 0.015) & (uv < 0.985)).all(), "offscreen")
    return uv


def raw(env, states, names, init, seed):
    from libero_icl import common

    rng = np.random.default_rng(seed)
    s = states[init].copy()
    loc = []
    for n in names:
        a, b = env.sim.model.get_joint_qpos_addr(env.env.objects_dict[n].joints[0])
        require(b - a == 7, "rigid")
        loc.append([1 + a, 2 + a])
    s[np.asarray(loc)] = uniform(rng)[rng.permutation(6)]
    obs = env.set_init_state(s)
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, end, _ = env.step(common.DUMMY_ACTION)
        require(not end, "terminal scene")
    xyz = poses(env, names)
    uv = project(env, xyz)
    top = common.obs_to_images(obs)[0]
    require(top.shape == (224, 224, 3) and top.dtype == np.uint8 and top.std() > 1, "top RGB")
    return {
        "top": top,
        "uv": uv.astype("f"),
        "xyz": xyz.astype("f"),
        "start": array_hash(env.get_sim_state()),
    }


def render(block):
    from libero_icl import common

    layout = plan(block, 0)[0]
    spec, states = src.task(layout)
    env = common.make_env(spec, common.LIBERO_ENV_RESOLUTION, seed=7)
    try:
        np.random.seed(6_650_019 + block)
        env.reset()
        names = sorted(set(env.env.objects_dict) - {"basket_1"})
        ids = np.array([src.CLASSES.index(n.removesuffix("_1")) for n in names])
        require(len(names) == 6 and set(ids) <= set(src.TRAIN_IDS), "held geometry")
        records = []
        for j in range(BLOCK):
            k, i, val, seed = plan(block, j)
            require(k == layout and val == (i >= 24), "split")
            x = raw(env, states, names, i, seed)
            order = np.random.default_rng(seed + 177).permutation(6)
            records.append(
                dict(
                    x,
                    xyz=x["xyz"][order],
                    uv=x["uv"][order],
                    ids=ids[order],
                    val=val,
                    index=block * BLOCK + j,
                )
            )
        return {k: np.stack([row[k] for row in records]) for k in records[0]}
    finally:
        env.close()


def write(path, data):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".pending")
    with tmp.open("wb") as h:
        np.savez(h, **data)
    os.replace(tmp, p)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_all(files):
    blocks = [load(p) for p in files]
    d = {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}
    require(len(set(d["index"])) == len(set(d["start"])) == len(d["val"]), "replicated scene")
    require(set(d["ids"].ravel()) == set(src.TRAIN_IDS), "category coverage")
    for ix, va in zip(d["index"], d["val"], strict=True):
        require(plan(*divmod(int(ix), BLOCK))[2] == va, "geometry leakage")
    return d
