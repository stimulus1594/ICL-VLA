"""Simulator-only interventions. No object poses or identities go to the actor."""

from __future__ import annotations

import dual
import numpy as np
from protocol import array_hash, require

LAYOUTS = ("native", "swapped")
TOL = 0.005


def swap_xy(env, initial):
    # Flattened MjSimState starts with time followed by the nq generalized coordinates.
    sim = env.sim
    require(
        len(initial) == 1 + sim.model.nq + sim.model.nv
        and np.array_equal(env.get_sim_state()[1 : 1 + sim.model.nq], sim.data.qpos),
        "state format",
    )
    addresses = []
    for name in dual.OBJECTS:
        joints = env.env.objects_dict[name].joints
        require(len(joints) == 1, "not a single free joint")
        start, end = sim.model.get_joint_qpos_addr(joints[0])
        require(end - start == 7, "not a free body")
        addresses.extend([1 + start, 2 + start])
    require(len(set(addresses)) == 4, "overlapping poses")
    result = initial.copy()
    result[addresses] = initial[addresses[2:] + addresses[:2]]
    mask = np.ones(len(result), bool)
    mask[addresses] = False
    require(np.array_equal(result[mask], initial[mask]), "non-XY state changed")
    return result


def edit(layout):
    require(layout in LAYOUTS, "unknown layout")
    return None if layout == "native" else swap_xy


def geometry(case, layout):
    import arena

    with arena.scene(case, render=False, initial_edit=edit(layout)) as (env, _obs, judge):
        inner = env.env
        poses = {
            name: inner.sim.data.body_xpos[inner.obj_body_id[name]].copy().tolist()
            for name in inner.objects_dict
            if name in inner.obj_body_id
        }
        joints = inner.sim.data.qpos[:7].copy()
        require(
            np.isfinite(joints).all()
            and not env.check_success()
            and all(not inner._check_grasp(judge.gripper, inner.objects_dict[k]) for k in dual.OBJECTS),
            "not empty at reset",
        )
        return {"poses": poses, "arm": joints.tolist(), "state": array_hash(env.get_sim_state())}


def certify(case):
    raw = {name: geometry(case, name) for name in LAYOUTS}
    a, b = (raw[k] for k in LAYOUTS)
    require(a["state"] != b["state"] and a["poses"].keys() == b["poses"].keys(), "swap missing")
    da = np.array([a["poses"][k] for k in dual.OBJECTS])
    db = np.array([b["poses"][k] for k in dual.OBJECTS])
    xy_distance = float(np.linalg.norm(da[0, :2] - da[1, :2]))
    swap_error = float(np.linalg.norm(da[::-1, :2] - db[:, :2], axis=1).max())
    others = max(
        float(np.linalg.norm(np.subtract(a["poses"][k], b["poses"][k])))
        for k in a["poses"]
        if k not in dual.OBJECTS
    )
    z_change = float(np.max(np.abs(da[:, 2] - db[:, 2])))
    arm_change = float(np.max(np.abs(np.subtract(a["arm"], b["arm"]))))
    clean = xy_distance > 0.08 and max(swap_error, z_change, others) <= TOL and arm_change < 1e-5
    result = {
        "clean": bool(clean),
        "separation": xy_distance,
        "swap_error": swap_error,
        "other_drift": others,
        "z_change": z_change,
        "arm_change": arm_change,
    }
    for layout in LAYOUTS:
        fx = dual.certify(case, initial_edit=edit(layout))
        require(fx["state"] == raw[layout]["state"], "different probe state")
        result[layout] = fx
    result["eligible"] = bool(clean and all(result[t][k] for t in LAYOUTS for k in ("a", "b")))
    return result
