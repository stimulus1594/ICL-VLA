"""Post-hoc, paired controls for time-of-stop confounding. Read-only access to the R2 trace archives."""

from __future__ import annotations

import os
from collections import defaultdict

import clock_trials as trials
import confirm_score as metrics
import numpy as np
import object_plan as op
import pick
from protocol import OUT, ROOT, array_hash, atomic, file_hash, progress, read, require

SOURCE = "26e2a0d9004ac6e3c985e97bf62985eb7b1fbfc0"
TIMES = (105, 110, 115)
EXTRA = tuple(f"fixed_{t}" for t in TIMES) + ("motion", "motion_at_110", "wait_1", "wait_5")
BASE = metrics.STOPS[:-1]
TOLS = (0, 1, 3, 5, 10)


def motion(states):
    # No object location, category, commands, contact indicators or annotations.
    z = states[:, 2]
    opening = np.abs(states[-1, 6:8]).sum()
    return bool(z[0] - min(z) >= 0.04 and z[-1] - min(z) >= 0.018 and 0.012 <= opening < 0.075)


def select(states, immediate):
    """Decision times depend on the clock, current/past proprioception or Phase's public stop only."""
    horizon = len(states) - 1
    times = {f"fixed_{t}": t if t <= horizon else None for t in TIMES}
    times["motion"] = next((t for t in range(5, horizon + 1, 5) if motion(states[: t + 1])), None)
    times["motion_at_110"] = 110 if horizon >= 110 and motion(states[:111]) else None
    for d in (1, 5):
        times[f"wait_{d}"] = immediate + d if immediate is not None and immediate + d <= horizon else None
    return times


def score(time, goal, free, physical):
    if time is None:
        return {"t": None, "first": None, "lag": None, "held": False}
    require(1 <= time <= free["t"], "not an observed prefix")
    first = free["first"] if free["grasp"] is not None and free["grasp"] <= time else None
    lag = time - free["lift"] if first == goal and free["lift"] is not None and free["lift"] <= time else None
    obj, high = physical[time - 1]
    require(high in ("True", "False"), "height evidence")
    return {"t": time, "first": first, "lag": lag, "held": bool(obj == goal and high == "True")}


def success(point, tolerance=10):
    return point["held"] and point["lag"] is not None and 0 <= point["lag"] <= tolerance


def check_array(x, states, commands, physical):
    free = x["stops"]["free"]
    require(len(states) == free["t"] + 1 == len(commands) + 1 == len(physical) + 1, "trace length")
    require(np.isfinite(states).all() and np.isfinite(commands).all(), "finite trace")
    for z in x["stops"].values():
        t = z["t"]
        require(
            array_hash(
                np.asarray(commands[:t], np.float32).reshape(-1, 7), np.asarray(states[: t + 1], np.float32)
            )
            == z["prefix"],
            "prefix changed",
        )


def compare(x, goal, states, commands, physical):
    check_array(x, states, commands, physical)
    free = x["stops"]["free"]
    observed = {}
    for m in BASE:
        z, status = metrics.endpoint(x, m)
        p = score(z["t"] if status == "DONE" else None, goal, free, physical)
        require(success(p) == metrics.outcomes(x, goal, m)["complete"], "actual stop mismatch")
        observed[m] = p
    cuts = select(states, observed["phase"]["t"])
    for m, t in cuts.items():
        # Never wait beyond a natural termination or execute in response to an invalid request.
        if t == free["t"] and free["status"] in ("END", "INVALID"):
            t = None
        observed[m] = score(t, goal, free, physical)
    return observed


def locate(role):
    name = "jvdc20-r2-" + role
    roots = list((ROOT.parents[2] / name).glob("*/work"))
    require(len(roots) == 1 and roots[0].resolve().parents[2] == ROOT.parents[2], "source")
    w = roots[0]
    folder = w / "reports/jv_confirm_1220" / name
    doc = read(folder / "done.json")
    require(doc["code"] == SOURCE and doc["verified_after"] and doc["role"] == role, "batch")
    for k in ("clock_trials", "confirm_score", "confirm_control"):
        f = "jv_confirm_1220/" + k + ".py"
        require(file_hash(ROOT / f) == file_hash(w / f), "different code")
    require(not (w / "out").is_symlink(), "linked")
    return folder, w / "out", doc


def collect(role, emit):
    p, priv, doc = locate(role)
    require(metrics.recount(p, role) == doc["result"], "upstream audit")
    rows = []
    for rank in range(8):
        for index, row in enumerate(read(p / f"part{rank}.json")):
            if not row["fixture"]["eligible"]:
                continue
            c = row["case"]
            folder = priv / f"slot{rank}" / f"cell{index:03d}"
            require(read(folder / "case.json")["case"] == c, "case")
            for pos in pick.POSITIONS:
                for k in trials.CODES:
                    f = trials.paths(folder, pos, "phase", k).with_suffix(".npz")
                    require(not f.is_symlink() and f.resolve().is_relative_to(priv.resolve()), "file")
                    x = row["rows"]["phase"][op.branch(pos, "learned", k)]
                    g = pick.target(c, k)
                    with np.load(f, allow_pickle=False) as z:
                        obs = compare(x, g, z["states"], z["commands"], z["physical"])
                    rows.append({"case": c, "pos": pos, "request": k, "goal": g, "observed": obs})
                    emit()
    require(len(rows) == doc["result"]["rollouts"], "coverage")
    return rows, doc


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        c = r["case"]
        k = (
            c["source"]
            + "_"
            + trials.scene_group(c)
            + ("_dual" if r["request"] in trials.CODES[2:] else "_single")
        )
        by[k].append(r)
    results = {}
    for k, cells in by.items():
        summary = {}
        for m in BASE + EXTRA:
            p = [r["observed"][m] for r in cells]
            stops = sum(q["t"] is not None for q in p)
            ok = sum(success(q) for q in p)
            item = {
                "n": len(p),
                "done": stops,
                "complete": ok,
                "false_done": stops - ok,
                "wrong_done": sum(
                    q["first"] is not None and q["first"] != r["goal"] for q, r in zip(p, cells, strict=True)
                ),
                "empty_done": sum(q["t"] is not None and q["first"] is None for q in p),
                "tolerance": {str(t): sum(success(q, t) for q in p) for t in TOLS},
            }
            for ref in ("phase", "one", "fixed_110"):
                delta = [
                    int(success(q)) - int(success(r["observed"][ref])) for q, r in zip(p, cells, strict=True)
                ]
                item["vs_" + ref] = {"gain": delta.count(1), "loss": delta.count(-1), "net": sum(delta)}
            summary[m] = item
        results[k] = summary
    return results


def main():
    name = os.environ["FLEET_RUN"]
    require(
        name == "jvdc20-clock" and ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(),
        "fleet only",
    )
    output = ROOT / "reports/jv_confirm_1220" / name
    require(not output.exists(), "overwrite")
    count = 0

    def update():
        nonlocal count
        count += 1
        if count % 24 == 0:
            progress(phase=1, processed=count, planned=2016, steps=0)

    progress(phase=1, processed=0, planned=2016, steps=0)
    rows = []
    hashes = set()
    for role in ("confirm-human", "confirm-robot"):
        part, d = collect(role, update)
        hashes.add((d["phase_sha"], d["guard_sha"]))
        for i in range(0, len(part), 100):
            atomic(output / f"{role}-{i // 100:02d}.json", part[i : i + 100])
        rows.extend(part)
    require(len(hashes) == 1 and count == 2016, "references")
    phase, guard = hashes.pop()
    atomic(
        output / "done.json",
        {
            "source": SOURCE,
            "code": os.environ["FLEET_SHA"],
            "count": count,
            "posthoc": True,
            "phase_sha": phase,
            "guard_sha": guard,
            "summary": summarize(rows),
            "verified_after": True,
        },
    )
    progress(phase=2, processed=count, planned=count, steps=0)


if __name__ == "__main__":
    main()
