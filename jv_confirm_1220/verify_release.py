"""Verify the synchronized six-job evidence on CPU. No weights or private trajectories needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    for package in (
        "jv_open_1220",
        "jv_transfer_1219",
        "jv_grounding_1219",
        "jv_objects_1219",
        "jv_heads_1219",
        "jv_gates_1219",
        "jv_validation_1219",
        "jv_recovery_1219",
        "joint_video_1222",
    ):
        sys.path.append(str(Path(__file__).resolve().parent.parent / package))

import audit_time as clock
import clock_trials as trials
import confirm_score as scoring
import object_plan as op
import pick
from protocol import ROOT, read, require

CLOCK_CODE = "12368ad2a92e5431c898c62d0e1e640278ab4b2d"
PREFIX = "jvdc20-r2-"


def confirm_clock(r, x):
    """Cross-check retained end-state fields with published summaries of the same prefixes."""
    goal = r["goal"]
    decisions = r["observed"]
    require(set(decisions) == set(clock.BASE + clock.EXTRA), "clock arms")
    free = x["stops"]["free"]
    for arm, p in decisions.items():
        t = p["t"]
        if t is None:
            require(not p["held"] and p["lag"] is None and p["first"] is None, "inactive end")
        else:
            require(0 < t <= free["t"], "time")
            first = free["first"] if free["grasp"] is not None and free["grasp"] <= t else None
            lag = (
                t - free["lift"] if first == goal and free["lift"] is not None and free["lift"] <= t else None
            )
            require(p["first"] == first and p["lag"] == lag, "physical evidence")
        if arm in clock.BASE:
            z, action = scoring.endpoint(x, arm)
            require(t == (z["t"] if action == "DONE" else None), "original decision time")
            require(clock.success(p) == scoring.outcomes(x, goal, arm)["complete"], "decision mismatch")
        if arm in ("fixed_105", "fixed_110", "fixed_115", "wait_1", "wait_5"):
            if arm.startswith("fixed"):
                intended = int(arm.split("_")[1])
            else:
                initial = decisions["phase"]["t"]
                intended = None if initial is None else initial + int(arm.split("_")[1])
            if intended is not None and (
                intended > free["t"] or (intended == free["t"] and free["status"] in ("END", "INVALID"))
            ):
                intended = None
            require(t == intended, "control decision time")


def verify(folder):
    paths = [folder / (PREFIX + role) for role in scoring.ROLES]
    scores = scoring.verify(paths)
    guard = read(folder / (PREFIX + "guard") / "done.json")
    require(guard["verified_after"] and guard["code"] == clock.SOURCE, "calibration")
    restored = 0
    for p in paths:
        doc = read(p / "done.json")
        require(
            doc["code"] == clock.SOURCE
            and all(
                doc[k] == guard[k]
                for k in ("model", "adapter", "phase_sha", "match_sha", "guard_sha", "old_gate", "old_align")
            ),
            "mismatched release",
        )
        require(doc["role"] in scoring.ROLES and p.name == PREFIX + doc["role"], "task")
        results = scores[doc["role"]]
        require(results["rollouts"] == doc["stages"]["episodes"]["processed"], "rollout count")
        b = results["baseline"]
        require(b["n"] == b["phase_exact"] == b["view_exact"] == b["physics_exact"], "Phase drift")
        n = read(p / "restored.json")["restored"]
        require(0 <= n <= results["rollouts"], "reused subset")
        restored += n
    job = folder / "jvdc20-clock"
    d = read(job / "done.json")
    require(
        d["source"] == clock.SOURCE and d["code"] == CLOCK_CODE and d["verified_after"] and d["posthoc"],
        "audit identity",
    )
    require(d["guard_sha"] == guard["guard_sha"] and d["phase_sha"] == guard["phase_sha"], "clock parameters")
    rows = []
    for source in ("human", "robot"):
        upstream = folder / (PREFIX + "confirm-" + source)
        raw = {scoring.key(r["case"]): r for rank in range(8) for r in read(upstream / f"part{rank}.json")}
        needed = {
            (k, pos, query)
            for k, r in raw.items()
            if r["fixture"]["eligible"]
            for pos in pick.POSITIONS
            for query in trials.CODES
        }
        for path in sorted(job.glob("confirm-" + source + "-*.json")):
            for row in read(path):
                c = row["case"]
                key = scoring.key(c)
                address = key, row["pos"], row["request"]
                require(
                    address in needed and c == raw[key]["case"] and c["source"] == source,
                    "duplicate or missing request",
                )
                needed.remove(address)
                require(row["goal"] == pick.target(c, row["request"]), "target")
                x = raw[key]["rows"]["phase"][op.branch(row["pos"], "learned", row["request"])]
                confirm_clock(row, x)
                rows.append(row)
        require(not needed, "missing clock control")
    require(len(rows) == d["count"] == 2016 and clock.summarize(rows) == d["summary"], "clock recount")
    require(sum(s["rollouts"] for s in scores.values()) == 6336, "full cohort")
    return {
        "rollouts": 6336,
        "restored_included": restored,
        "baseline_exact": sum(x["baseline"]["phase_exact"] for x in scores.values()),
        "clock_replays": len(rows),
        "verified": True,
    }


if __name__ == "__main__":
    print(json.dumps(verify(ROOT / "reports/jv_confirm_1220"), sort_keys=True))
