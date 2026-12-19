"""Generate matched pick trajectories. The simulator and all privileged labels stay on this side."""

from __future__ import annotations

from contextlib import contextmanager

import dual
import numpy as np
import plan
from protocol import array_hash, require

TRAIN_LAYOUTS = ("object00", "object01")
HORIZON = 125
STEP = 5
FRAMES = np.rint(np.linspace(0, HORIZON - 1, 16)).astype(int)


def cases():
    for i in range(30):
        for task in TRAIN_LAYOUTS:
            yield dict(plan.scene(task, i, "synth"), split="fit" if i < 24 else "val")


def permute(env, initial, seed, reverse):
    sim = env.sim
    require(
        len(initial) == 1 + sim.model.nq + sim.model.nv
        and np.array_equal(env.get_sim_state()[1 : 1 + sim.model.nq], sim.data.qpos),
        "state packing",
    )
    names = list(dual.OBJECTS) + sorted(set(env.env.objects_dict) - set(dual.OBJECTS) - {"basket_1"})
    require(len(names) == 6 and len(set(names)) == 6, "training inventory")
    coords = []
    for name in names:
        obj = env.env.objects_dict[name]
        lo, hi = sim.model.get_joint_qpos_addr(obj.joints[0])
        require(hi - lo == 7, "joint")
        coords.append([lo + 1, lo + 2])
    ids = np.array(coords)
    rng = np.random.default_rng(seed)
    # The same jittered layout is used for both action targets, then the two objects are swapped.
    xy = initial[ids][rng.permutation(len(ids))] + rng.uniform(-0.012, 0.012, (len(ids), 2))
    if reverse:
        xy[:2] = xy[1::-1].copy()
    y = initial.copy()
    y[ids] = xy
    return y


@contextmanager
def scene(c, reverse, render):
    import arena

    require(c["task"] in TRAIN_LAYOUTS and 0 <= c["init"] < 30, "not training data")

    def edit(env, s):
        return permute(env, s, c["reset_seed"] + 195, reverse)

    with arena.scene(
        c, render=render, index_fixture=True, initial_edit=edit, grounding_train=True
    ) as context:
        yield context


def centers(env):
    return np.stack([env.sim.data.body_xpos[env.env.obj_body_id[k]].copy() for k in dual.OBJECTS])


def pixels(env, xyz):
    # The policy observation has already been rotated 180 degrees from bottom-up OpenGL.
    from robosuite.macros import IMAGE_CONVENTION
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    mat = get_camera_transform_matrix(env.sim, "agentview", 256, 256)
    uv = np.column_stack((xyz, np.ones(2))) @ mat.T
    uv = uv[:, :2] / uv[:, 2:3] / 256.0
    uv[:, 0] = 1 - uv[:, 0]
    if IMAGE_CONVENTION == "opencv":
        uv[:, 1] = 1 - uv[:, 1]
    require(np.isfinite(uv).all() and ((uv > 0.02) & (uv < 0.98)).all(), "off-camera point")
    return uv.astype(np.float32)


def trajectory(c, reverse, label, render=True):
    from libero_icl import common

    require(label in (0, 1), "bad target")
    with scene(c, reverse, render) as (env, o, judge):
        xyz = centers(env)
        uv = pixels(env, xyz)
        start = array_hash(env.get_sim_state())
        sensor = dual.Contacts(env, judge)
        frames = []
        tops = []
        wrists = []
        states = []
        cmds = []
        for z, grip, duration in ((0.17, -1, 45), (0.01, -1, 40), (0.01, 1, 15), (0.11, 1, 25)):
            for _ in range(duration):
                t = len(cmds)
                if t % STEP == 0:
                    states.append(common.obs_to_state(o))
                if render and (t % STEP == 0 or t in FRAMES):
                    top, wrist = common.obs_to_images(o)
                    if t % STEP == 0:
                        tops.append(top.copy())
                        wrists.append(wrist.copy())
                    if t in FRAMES:
                        frames.append(top.copy())
                delta = np.clip((xyz[label] + [0, 0, z] - o["robot0_eef_pos"]) * 8, -0.6, 0.6)
                action = np.array([*delta, 0.0, 0.0, 0.0, grip], np.float32)
                cmds.append(action)
                o, _, ended, _ = env.step(action.tolist())
                sensor.update(len(cmds))
                if ended:
                    return None
        if not (
            sensor.first == dual.OBJECTS[label]
            and sensor.first in sensor.last
            and sensor.lift is not None
            and centers(env)[label, 2] - xyz[label, 2] > 0.02
        ):
            return None
        out = {
            "xyz": xyz.astype(np.float32),
            "uv": uv,
            "state": np.stack(states),
            "actions": np.stack(cmds).reshape(-1, STEP, 7),
            "start": np.asarray(start),
            "first": np.int32(sensor.at),
            "lift": np.int32(sensor.lift),
        }
        if render:
            out.update(video=np.stack(frames), top=np.stack(tops), wrist=np.stack(wrists))
            require(
                out["video"].shape == (16, 224, 224, 3) and out["video"].dtype == np.uint8, "teacher video"
            )
        return out


def make(c, render=True):
    # Keep all four or none: missing one target must never induce positional label imbalance.
    items = []
    for reverse in (False, True):
        a = trajectory(c, reverse, 0, render)
        if a is None:
            return None
        b = trajectory(c, reverse, 1, render)
        if b is None:
            return None
        require(
            str(a["start"]) == str(b["start"])
            and np.array_equal(a["xyz"], b["xyz"])
            and np.array_equal(a["state"][0], b["state"][0]),
            "different starts",
        )
        if render:
            require(
                all(np.mean(np.abs(a[k][0].astype(float) - b[k][0])) < 0.5 for k in ("top", "wrist")),
                "camera drift",
            )
            for k in ("top", "wrist", "video"):
                b[k][0] = a[k][0]
        require(np.linalg.norm(a["actions"][0] - b["actions"][0]) > 0.025, "unchanged first actions")
        items.append({k: np.stack([a[k], b[k]]) for k in a})
    data = {k: np.stack([x[k] for x in items]) for k in items[0]}
    delta = data["xyz"][0, 0, :, :2] - data["xyz"][1, 0, ::-1, :2]
    if np.linalg.norm(delta, axis=-1).max() > 0.005:
        return None
    return data
