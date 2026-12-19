"""Recompute development diagnostics from the synchronized parts, never from progress counters."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import clock_trials as trials
import object_plan as op
import pick
import splits
from confirm_control import LABELS
from protocol import ROOT, read, require

NAMES = ("phase", "one", "next")
STOPS = NAMES + tuple(k + "_guard" for k in NAMES) + ("free",)
ROLES = ("confirm-human", "confirm-robot", "oracle-human", "oracle-robot")


def key(c):
    return (*op.key(c), c["kind"], c["shift"])


@lru_cache(maxsize=3)
def reference(role):
    base = ROOT / "reports/jv_open_1220" / ("jvoc20-" + role)
    return {key(r["case"]): r for i in range(8) for r in read(base / f"part{i}.json")}


def endpoint(x, method):
    r = x["stops"][method.removesuffix("_guard")]
    return r, r["guarded"] if method.endswith("_guard") else r["status"]


def outcomes(x, goal, method):
    r, s = endpoint(x, method)
    hit = r["first"] == goal
    lift = hit and r["lift"] is not None
    timely = lift and r["held_high"] and r["t"] - r["lift"] <= 10
    wrong = r["first"] is not None and not hit
    done = s == "DONE"
    reject = s == "REJECT"
    return {
        "n": True,
        "started": r["t"] > 0,
        "hit": hit,
        "wrong": wrong,
        "miss": r["first"] is None,
        "lift": lift,
        "candidate": r["status"] == "DONE",
        "declared": done,
        "complete": done and timely,
        "late_or_lost": done and lift and not timely,
        "false_done": done and not timely,
        "wrong_done": done and wrong,
        "wrong_candidate": wrong and r["status"] == "DONE",
        "wrong_veto": wrong and reject,
        "correct_veto": reject and timely,
        "veto": reject,
        "candidate_would_succeed": timely and r["status"] == "DONE",
        "premature_on_target": done and hit and not lift,
        "empty_done": done and r["first"] is None,
        "not_ready": s == "NOT_READY",
        "timeout": s == "TIMEOUT",
        "invalid": s == "INVALID",
        "raised_no_done": lift and not done,
    }


def audit(role, r):
    case, rows, fx = r["case"], r["rows"], r["fixture"]
    require(case["source"] == role.split("-")[1] and len(set(r["videos"].values())) == 6, "source")
    if not fx["eligible"]:
        require(not rows, "exclusion")
        return
    require(fx["clean"] and all(fx[p][k] for p in pick.POSITIONS for k in ("a", "b")), "reachability")
    require(set(rows) == set(trials.arms(role)), "treatments")
    expected = {op.branch(p, "learned", k) for p in pick.POSITIONS for k in trials.CODES}
    for arm, group in rows.items():
        require(set(group) == expected, "branch count")
        for p in pick.POSITIONS:
            for k in trials.CODES:
                tag = op.branch(p, "learned", k)
                x, b = group[tag], rows["phase"][tag]
                clip, request = op.request("learned", k)
                require(
                    x["scene"] == fx[p]["state"]
                    and x["support"] == r["videos"][clip]
                    and all(x[z] == b[z] for z in ("scene", "view", "noise", "slot", "support")),
                    "unpaired",
                )
                require(
                    x["axes"] == {"phase": 0, "open": 0, "true_xy": 2, "true_xyz": 3, "foil_xyz": 3}[arm],
                    "wrong intervention",
                )
                require(set(x["stops"]) == set(NAMES) | {"free"}, "prefixes")
                first = x["stops"]["phase"]
                if first["status"] != "INVALID" or first["t"]:
                    loc = x["location"]
                    require(
                        x["slot"] == request - 1
                        and loc["base"] == b["location"]["base"]
                        and loc["span"] == b["location"]["span"],
                        "routing",
                    )
                    if not x["axes"]:
                        require(loc["used"] == loc["original"], "override")
                    else:
                        require(loc["original"] == b["location"]["original"], "phase mismatch")
                    if arm in ("true_xyz", "true_xy"):
                        require(loc["xy_cm"] < 1.0e-3, "true xy")
                    if arm == "true_xy":
                        require(loc["z_cm"] == b["location"]["z_cm"], "changed z")
                    if arm == "true_xyz":
                        require(loc["z_cm"] < 1.0e-3, "true z")
                    if arm == "foil_xyz":
                        opposite = (
                            "singleA" if pick.target(case, k) == splits.NAMES[case["kind"]][1] else "singleB"
                        )
                        other = rows["true_xyz"][op.branch(p, "learned", opposite)]["location"]
                        require(loc["xy_cm"] > 7.9 and (not other or other["used"] == loc["used"]), "foil")
                for name, z in x["stops"].items():
                    t = z["t"]
                    require(0 <= t <= x["stops"]["free"]["t"] <= splits.WINDOW, "horizon")
                    require((z["first"] is None) == (z["grasp"] is None), "contact flag")
                    if z["grasp"] is not None:
                        require(3 <= z["grasp"] <= t, "contact time")
                    if z["lift"] is not None:
                        require(z["grasp"] <= z["lift"] <= t, "lift time")
                    if name == "free":
                        continue
                    require(t >= first["t"] and z["candidate"] == first["candidate"], "candidate mismatch")
                    if z["status"] == "DONE":
                        delay = next(d for d, n in LABELS.items() if n == name)
                        require(
                            z["candidate"] <= z["confirm_from"] == t - delay and z["confirm_from"] % 5 == 0,
                            "timing",
                        )
                        require(
                            z["verifier"]["reason"] in ("verified", "mismatch", "uncertain", "empty")
                            and z["guarded"]
                            == ("DONE" if z["verifier"]["reason"] == "verified" else "REJECT"),
                            "guard",
                        )
                        require(z.get("online_status", z["guarded"]) == z["guarded"], "guard replay")
                    else:
                        require(
                            z["verifier"] is None
                            and z["guarded"] == z["status"]
                            and z["confirm_from"] is None,
                            "guard changed non-DONE",
                        )
                    if first["status"] != "DONE":
                        require(
                            first["prefix"] == z["prefix"] and first["status"] == z["status"],
                            "unauthorized divergence",
                        )
    for pos in pick.POSITIONS:
        require(len({x["view"] for k, x in rows["phase"].items() if k.startswith(pos + "_")}) == 1, "view")
    require(len({x["noise"] for x in rows["phase"].values()}) == 1, "noise")


def measure(records, arm, codes, method):
    def v(r, pos, k, a=arm, m=method):
        return outcomes(r["rows"][a][op.branch(pos, "learned", k)], pick.target(r["case"], k), m)

    def total(xs):
        return {k: sum(int(x[k]) for x in xs) for k in xs[0]}

    d = {}
    for p in pick.POSITIONS:
        xs = [v(r, p, k) for r in records for k in codes]
        d[p] = total(xs)
        d[p]["by_target"] = {
            name: total([v(r, p, k) for r in records for k in codes if pick.target(r["case"], k) == name])
            for name in splits.NAMES[records[0]["case"]["kind"]]
        }
    keys = [(r, p, k) for r in records for p in pick.POSITIONS for k in codes]
    d["pooled"] = total([v(*x) for x in keys])
    d["pairs"] = {}
    for metric in ("hit", "lift", "complete"):
        if method == "free" and metric == "complete":
            continue

        def good(r, p, k, m=metric):
            return v(r, p, k)[m]

        info = {
            "requests": len(records) * len(codes),
            "both": sum(all(good(r, p, k) for p in pick.POSITIONS) for r in records for k in codes),
            "all_requests": sum(all(good(r, p, k) for k in codes for p in pick.POSITIONS) for r in records),
        }
        if len(codes) == 4:
            info.update(
                switch_request=sum(
                    good(r, p, o + "1") and good(r, p, o + "2")
                    for r in records
                    for p in pick.POSITIONS
                    for o in ("AB", "BA")
                ),
                reverse_order=sum(
                    good(r, p, "AB" + i) and good(r, p, "BA" + i)
                    for r in records
                    for p in pick.POSITIONS
                    for i in "12"
                ),
            )
        for label, a, m in (
            ("vs_phase", "phase", "phase" if method != "free" else "free"),
            ("vs_immediate", arm, "phase" if method != "free" else "free"),
        ):
            delta = [int(good(*z)) - int(v(*z, a=a, m=m)[metric]) for z in keys]
            groups = Counter()
            for (r, _, _), n in zip(keys, delta, strict=True):
                c = r["case"]
                groups[c["task"], c["init"]] += n
            info[label] = {
                "won": delta.count(1),
                "lost": delta.count(-1),
                "unique_starts": len(groups),
                "improved": sum(j > 0 for j in groups.values()),
                "worsened": sum(j < 0 for j in groups.values()),
            }
        d["pairs"][metric] = info
    return d


def recount(folder, role):
    import statistics

    groups = defaultdict(list)
    rows = []
    expected = trials.cases(role)
    replay = Counter()
    for rank in range(8):
        part = read(folder / f"part{rank}.json")
        require([r["case"] for r in part] == expected[rank::8], "rank order")
        for r in part:
            audit(role, r)
            c = r["case"]
            rows.append(r)
            groups[trials.scene_group(c)].append(r)
            if not r["fixture"]["eligible"]:
                continue
            hist = reference("stress" if c["shift"] else c["source"])[key(c)]
            require(hist["videos"] == r["videos"], "reference support")
            for name, x in r["rows"]["phase"].items():
                prev = hist["rows"]["phase"][name]
                replay["n"] += 1
                replay["phase_exact"] += int(prev["trajectory"] == x["stops"]["phase"]["prefix"])
                replay["view_exact"] += int(prev["view"] == x["view"])
                replay["physics_exact"] += int(prev["state"] == x["scene"])
            for h in r["rows"].values():
                for x in h.values():
                    for stop in NAMES:
                        z = x["stops"][stop]
                        if z["verifier"]:
                            replay["online" if "online_status" in z else "cached"] += 1
                            replay[z["verifier"]["reason"]] += 1
    require(len(rows) == len({key(row["case"]) for row in rows}) == len(expected), "duplicates")
    summary = {}
    for name, batch in groups.items():
        valid = [r for r in batch if r["fixture"]["eligible"]]
        require(valid, "no eligible cases")
        results = {}
        for v in trials.arms(role):
            arm = {}
            for family, cs in [("single", trials.CODES[:2]), ("dual", trials.CODES[2:])]:
                scores = {m: measure(valid, v, cs, m) for m in STOPS}
                loc = [
                    r["rows"][v][op.branch(p, "learned", k)]["location"]
                    for r in valid
                    for p in pick.POSITIONS
                    for k in cs
                ]
                scores["localization"] = {
                    axis: statistics.median([l[axis] for l in loc if l]) if any(loc) else None
                    for axis in ("xy_cm", "z_cm")
                }
                arm[family] = scores
            results[v] = arm
        summary[name] = {"total": len(batch), "eligible": len(valid), "arms": results}
    return {
        "groups": summary,
        "baseline": dict(replay),
        "rollouts": sum(sum(len(x) for x in r["rows"].values()) for r in rows),
    }


def verify(paths):
    releases = set()
    data = {}
    for folder in paths:
        d = read(folder / "done.json")
        role = d["role"]
        require(role in ROLES and role not in data and d["verified_after"], "finished")
        releases.add(
            tuple(
                d[k]
                for k in (
                    "code",
                    "guard_sha",
                    "phase_sha",
                    "match_sha",
                    "model",
                    "adapter",
                    "old_gate",
                    "old_align",
                )
            )
        )
        rec = recount(folder, role)
        require(rec == d["result"], "summary mismatch")
        data[role] = rec
    require(set(data) == set(ROLES) and len(releases) == 1, "different jobs")
    return data


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(verify([Path(p) for p in sys.argv[1:]]), indent=2, allow_nan=False))
