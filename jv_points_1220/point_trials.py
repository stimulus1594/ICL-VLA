"""Closed-loop paired interventions and independent trajectory-level measurements."""

from __future__ import annotations

import audit_time
import clock_trials
import numpy as np
import object_plan as op
import pick
import splits
from protocol import array_hash, atomic, read, require

EVAL = ("human", "robot", "depth", "gain")
BRANCHES = {
    "human": ("phase", "point", "raw"),
    "robot": ("phase", "point", "raw"),
    "depth": ("phase", "height", "nearest", "simple"),
    "gain": ("phase", "slower", "faster"),
}
GAINS = {"phase": 1.0, "slower": 0.5, "faster": 1.5}


def cases(role):
    require(role in EVAL, "role")
    if role in splits.SOURCES:
        return clock_trials.cases("confirm-" + role)
    if role == "depth":
        return [r for r in splits.scenes("stress") if r["kind"] == "extra"]
    return [r for s in splits.SOURCES for r in clock_trials.cases("oracle-" + s) if r["kind"] == "known"]


def codes(role, arm):
    return op.COMPOSITE if role == "gain" or arm == "raw" else clock_trials.CODES


def options(role, pilot=False):
    for pos in pick.POSITIONS:
        for code in clock_trials.CODES:
            for arm in ("phase",) if pilot else BRANCHES[role]:
                if code in codes(role, arm):
                    yield pos, code, arm


def condition(role, arm, xyz):
    require(arm in BRANCHES[role], "arm")
    if arm == "height":
        return arm, xyz[2:].copy(), 0
    if arm == "nearest":
        return arm, xyz.copy(), 0
    return arm, None, 0


def diagnostics(model, goal, locations):
    if model.debug is None:
        return None
    x = np.asarray(model.debug["used_xyz"])
    truth = locations[goal]
    d = {
        "baseline": array_hash(model.phase_xyz),
        "base_xy_cm": float(np.linalg.norm(model.phase_xyz[:2] - truth[:2]) * 100),
        "base_z_cm": float(abs(model.phase_xyz[2] - truth[2]) * 100),
    }
    if model.candidates is None:
        return d
    a = model.candidates["xyz"]
    delta = a - truth
    distance = np.linalg.norm(delta, axis=1)
    xy = np.linalg.norm(delta[:, :2], axis=1)
    z = np.abs(delta[:, 2])
    passing = (xy < 0.02) & (z < 0.015)
    j = int(model.details["used"])
    require(np.array_equal(x, a[j]), "wrong selected candidate")
    available = [v for k, v in locations.items() if k != "basket_1"]

    def correct(i):
        near = min(np.linalg.norm(a[i] - v) for v in available)
        return bool(distance[i] <= near + 1.0e-7)

    d.update(
        proposals=array_hash(a),
        number=len(a),
        any_close=bool(passing.any()),
        close=bool(passing[j]),
        is_nearest=bool(j == int(distance.argmin())),
        identity_correct=correct(j),
        selected=j,
        min_cm=float(distance.min() * 100),
        chosen_cm=float(distance[j] * 100),
    )
    if "frames" in model.details:
        d.update(
            indices=model.details["frames"],
            votes=model.details["votes"],
            seed_correct=[correct(i) for i in model.details["votes"]],
            simple_correct=correct(model.details["heuristic"]),
        )
    return d


def extra_controls(x, goal, path):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as trace:
        states, cmd, phys = (trace[k] for k in ("states", "commands", "physical"))
    audit_time.check_array(x, states, cmd, phys)
    free = x["stops"]["free"]
    instant = x["stops"]["phase"]
    clock = audit_time.select(states, instant["t"] if instant["status"] == "DONE" else None)
    observed = {}
    for m, t in clock.items():
        if t == free["t"] and free["status"] in ("INVALID", "END"):
            t = None
        observed[m] = audit_time.score(t, goal, free, phys)
    return observed


def cell(role, model, c, folder, forbidden, pilot, emit):
    fx, _ = splits.certify(c)
    clips = op.clips(*splits.rgb_pair(c["source"], c["support_rank"], c["kind"]))
    videos = {k: array_hash(v) for k, v in clips.items()}
    require(not (set(videos.values()) & forbidden), "training overlap")
    meta = {"case": c, "fixture": fx, "videos": videos}
    p = folder / "case.json"
    if p.exists():
        require(read(p) == meta, "changed scene")
    else:
        atomic(p, meta)
    rows = {}
    if fx["eligible"]:
        loc = {}
        for pos in pick.POSITIONS:
            (folder / pos).mkdir(exist_ok=True)
            state, loc[pos], _ = splits.geometry(c, pos)
            require(state == fx[pos]["state"], "scene scores")
        for pos, code, arm in options(role, pilot):
            path = folder / pos / (arm + "_" + code + ".json")
            clip, q = op.request("learned", code)
            goal = pick.target(c, code)
            if not path.exists():
                target = loc[pos][goal]
                x = clock_trials.rollout(
                    model, c, clips[clip], q, pos, fx[pos], target, condition(role, arm, target), path
                )
                x["diagnostics"] = diagnostics(model, goal, loc[pos])
                x["intervention"] = arm
                x["privileged"] = arm in ("height", "nearest")
                x["gain"] = GAINS.get(arm, 1.0)
                x["controls"] = extra_controls(x, goal, path)
                atomic(path, x)
            x = read(path)
            rows.setdefault(arm, {})[op.branch(pos, "learned", code)] = x
            emit(x["stops"]["free"]["t"])
    return dict(meta, rows=rows)
