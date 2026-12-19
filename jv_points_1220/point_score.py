"""Re-score only committed physical branches. All privileged and development arms stay stratified."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import audit_time
import clock_trials
import confirm_score as old
import object_plan as op
import pick
import point_trials as trials
import splits
from protocol import read, require

RULES = ("phase", "one", "next", "free")


def audit(row, role, pilot=False):
    fx, rows, _c = row["fixture"], row["rows"], row["case"]
    if not fx["eligible"]:
        require(not rows, "excluded")
        return
    require(fx["clean"] and all(fx[p][q] for p in pick.POSITIONS for q in ("a", "b")), "unreachable")
    require(len(set(row["videos"].values())) == 6, "ambiguous videos")
    expected = {(arm, op.branch(pos, "learned", code)) for pos, code, arm in trials.options(role, pilot)}
    require({(arm, k) for arm, r in rows.items() for k in r} == expected, "coverage")
    for pos, code, arm in trials.options(role, pilot):
        k = op.branch(pos, "learned", code)
        x, b = rows[arm][k], rows["phase"][k]
        clip, q = op.request("learned", code)
        require(
            x["support"] == row["videos"][clip]
            and x["scene"] == fx[pos]["state"]
            and all(x[a] == b[a] for a in ("view", "scene", "noise", "slot", "support")),
            "unpaired request",
        )
        require(
            x["intervention"] == arm
            and x["privileged"] == (arm in ("nearest", "height"))
            and x["gain"] == trials.GAINS.get(arm, 1.0),
            "wrong intervention",
        )
        require(
            set(x["stops"]) == set(RULES) and set(x["controls"]) == set(audit_time.EXTRA), "ablation count"
        )
        init = x["stops"]["phase"]
        if init["status"] == "INVALID" and not init["t"]:
            require(x["location"] is None and not x["stops"]["free"]["t"], "invalid action")
            continue
        l, d = x["location"], x["diagnostics"]
        require(
            x["slot"] == q - 1
            and l["base"] == b["location"]["base"]
            and l["span"] == b["location"]["span"]
            and d["baseline"] == b["diagnostics"]["baseline"],
            "changed Phase",
        )
        if arm == "height":
            require(abs(l["xy_cm"] - d["base_xy_cm"]) < 1.0e-4 and l["z_cm"] < 1e-3, "height-only")
        elif arm in ("point", "raw", "nearest", "simple"):
            require(
                0 <= d["selected"] < d["number"] <= 10
                and d["min_cm"] <= d["chosen_cm"] + 1e-6
                and (not d["close"] or d["any_close"]),
                "point evidence",
            )
            if arm == "nearest":
                require(d["is_nearest"], "not closest")
            if arm != "nearest":
                require(
                    len(d["indices"]) == 8
                    and 0 <= min(d["indices"]) <= max(d["indices"]) < 16
                    and len(d["votes"]) == 3,
                    "support segment",
                )
            if arm in ("raw", "simple"):
                other = rows["point" if arm == "raw" else "nearest"][k]
                require(d["proposals"] == other["diagnostics"]["proposals"], "changed detector")
        else:
            require(l["used"] == b["location"]["used"], "gain changed target")
        free = x["stops"]["free"]
        require(0 <= free["t"] <= splits.WINDOW, "horizon")
        for method, s in x["stops"].items():
            require(0 <= s["t"] <= free["t"], "noncausal decision")
            if s["first"] is not None:
                require(3 <= s["grasp"] <= s["t"], "contact")
            if s["lift"] is not None:
                require(s["grasp"] <= s["lift"] <= s["t"], "lift")
            if s["status"] == "DONE":
                require(
                    s["t"] - s["confirm_from"] == {"phase": 0, "one": 1, "next": 5}[method]
                    and s["confirm_from"] % 5 == 0,
                    "confirmation timing",
                )
        for ctl, p in x["controls"].items():
            t = p["t"]
            if t is not None:
                require(0 < t <= free["t"], "invalid clock")
            if ctl.startswith("fixed_") and t is not None:
                require(t == int(ctl[-3:]), "fixed clock")
            if ctl.startswith("wait_") and t is not None:
                require(init["status"] == "DONE" and t == init["t"] + int(ctl[-1]), "simple wait")
    for pos in pick.POSITIONS:
        require(
            len({x["view"] for k, x in rows["phase"].items() if k.startswith(pos + "_")}) == 1,
            "different views",
        )
    require(len({x["noise"] for x in rows["phase"].values()}) == 1, "noise")


def summary(cases, arm, codes):
    def get(i, p, k, a=arm):
        r = cases[i]
        return r["rows"][a][op.branch(p, "learned", k)]

    def goal(i, k):
        return pick.target(cases[i]["case"], k)

    keys = [(i, p, k) for i in range(len(cases)) for p in pick.POSITIONS for k in codes]
    result = {}
    prev = {}
    for m in RULES:
        prev[m] = {(i, p, k): old.outcomes(get(i, p, k, "phase"), goal(i, k), m) for i, p, k in keys}

    def aggregate(xs):
        return {f: sum(int(x[f]) for x in xs) for f in xs[0]}

    for m in RULES:
        values = {(i, p, k): old.outcomes(get(i, p, k), goal(i, k), m) for i, p, k in keys}

        def both(i, k, field, values=values):
            return all(values[i, p, k][field] for p in pick.POSITIONS)

        fields = ("hit", "lift") if m == "free" else ("hit", "lift", "complete")
        item = {}
        for pos in (*pick.POSITIONS, "pooled"):
            ks = [key for key in keys if pos == "pooled" or key[1] == pos]
            rec = aggregate([values[x] for x in ks])
            if m == "free":
                rec = {
                    k: v
                    for k, v in rec.items()
                    if k in ("hit", "lift", "wrong", "miss", "n", "started", "timeout", "invalid")
                }
            rec["by_target"] = {}
            for name in splits.NAMES[cases[0]["case"]["kind"]]:
                group = [values[i, p, k] for i, p, k in ks if goal(i, k) == name]
                rec["by_target"][name] = {
                    f: sum(int(y[f]) for y in group) for f in ("n", "wrong", "miss", *fields)
                }
            item[pos] = rec
        paired = {}
        for f in fields:
            delta = {k: int(v[f]) - int(prev[m][k][f]) for k, v in values.items()}
            starts = Counter()
            for (i, p, k), v in delta.items():
                c = cases[i]["case"]
                starts[c["task"], c["init"]] += v
            info = {
                "won": sum(v > 0 for v in delta.values()),
                "lost": sum(v < 0 for v in delta.values()),
                "starts": len(starts),
                "better": sum(v > 0 for v in starts.values()),
                "worse": sum(v < 0 for v in starts.values()),
                "follows": sum(both(i, k, f) for i in range(len(cases)) for k in codes),
                "perfect": sum(all(both(i, k, f) for k in codes) for i in range(len(cases))),
            }
            if len(codes) == 4:
                info.update(
                    switch_request=sum(
                        values[i, p, o + "1"][f] and values[i, p, o + "2"][f]
                        for i in range(len(cases))
                        for o in ("AB", "BA")
                        for p in pick.POSITIONS
                    ),
                    reverse_order=sum(
                        values[i, p, "AB" + n][f] and values[i, p, "BA" + n][f]
                        for i in range(len(cases))
                        for n in "12"
                        for p in pick.POSITIONS
                    ),
                )
            paired[f] = info
        item["paired"] = paired
        result[m] = item

    def loc(xs):
        ds = [a["diagnostics"] for a in xs if a["diagnostics"]]
        ls = [a["location"] for a in xs if a["location"]]
        r = {
            "n": len(ds),
            "xy_cm": median(v["xy_cm"] for v in ls) if ls else None,
            "z_cm": median(v["z_cm"] for v in ls) if ls else None,
        }
        if ds and "number" in ds[0]:
            r.update(
                {
                    k: sum(int(d[k]) for d in ds)
                    for k in ("close", "any_close", "identity_correct", "is_nearest")
                }
            )
            if "seed_correct" in ds[0]:
                r["seed_correct"] = [sum(d["seed_correct"][j] for d in ds) for j in range(3)]
                r["simple_correct"] = sum(d["simple_correct"] for d in ds)
        return r

    result["locations"] = {
        p: loc([get(*key) for key in keys if p == "pooled" or key[1] == p])
        for p in ("native", "swapped", "pooled")
    }
    result["clocks"] = {}
    for ctl in audit_time.EXTRA:
        pts = [get(*key)["controls"][ctl] for key in keys]
        ok = sum(audit_time.success(p) for p in pts)
        result["clocks"][ctl] = {
            "n": len(pts),
            "complete": ok,
            "false_done": sum(p["t"] is not None for p in pts) - ok,
        }
    result["paired_window"] = {}
    if arm == "point" and len(codes) == 4:
        for measure in ("hit", "complete"):
            delta = [
                int(old.outcomes(get(i, p, k), goal(i, k), "one")[measure])
                - int(old.outcomes(get(i, p, k, "raw"), goal(i, k), "one")[measure])
                for i, p, k in keys
            ]
            result["paired_window"][measure] = {"gain": delta.count(1), "loss": delta.count(-1)}
    return result


def recount(folder, role, width):
    plan = trials.cases(role)
    strata = defaultdict(list)
    seen = set()
    replay = Counter()
    n = 0
    for rank in range(width):
        part = read(folder / f"part{rank}.json")
        require([r["case"] for r in part] == plan[rank::width], "missing or out of order")
        for r in part:
            audit(r, role)
            c = r["case"]
            require(old.key(c) not in seen, "duplicate")
            seen.add(old.key(c))
            strata[c["source"] + "_" + clock_trials.scene_group(c)].append(r)
            if r["fixture"]["eligible"]:
                n += sum(len(z) for z in r["rows"].values())
                hist = old.reference("stress" if c["shift"] else c["source"])[old.key(c)]
                require(r["videos"] == hist["videos"], "not same videos")
                for k, x in r["rows"]["phase"].items():
                    replay["n"] += 1
                    replay["phase_exact"] += int(
                        x["stops"]["phase"]["prefix"] == hist["rows"]["phase"][k]["trajectory"]
                    )
    groups = {}
    for group, cells in strata.items():
        rows = [r for r in cells if r["fixture"]["eligible"]]
        require(rows, "no eligible cases")
        scores = {}
        for arm in trials.BRANCHES[role]:
            scores[arm] = {"dual": summary(rows, arm, op.COMPOSITE)}
            if len(trials.codes(role, arm)) > 4:
                scores[arm]["single"] = summary(rows, arm, clock_trials.CODES[:2])
        groups[group] = {"cases": len(cells), "eligible": len(rows), "scores": scores}
    return {"groups": groups, "replay": dict(replay), "rollouts": n}


def verify(paths):
    results = {}
    fit = None
    refs = set()
    for p in paths:
        m = read(p / "done.json")
        require(m["verified_after"] and m["role"] not in results, "release")
        refs.add(tuple(m[k] for k in ("code", "phase_sha", "model", "adapter", "old_align", "old_gate")))
        if m["role"] == "fit":
            fit = m
            continue
        r = recount(p, m["role"], m["width"])
        require(r == m["results"] and r["rollouts"] == m["simulation_count"], "wrong scores")
        results[m["role"]] = m
    require(fit and len(refs) == 1 and set(results) == set(trials.EVAL), "incomplete")
    for role, m in results.items():
        require(m["weights"] == ({} if role == "gain" else fit["weights"]), "different seeds")
    return {k: v["results"] for k, v in results.items()}


if __name__ == "__main__":
    print(json.dumps(verify([Path(x) for x in sys.argv[1:]]), indent=2))
