"""Counterfactual target, placement and completion metrics. Never used as action inputs."""

from __future__ import annotations

import numpy as np
import object_plan as op
import pick
import splits
from protocol import read, require


def target(c, code):
    return splits.NAMES[c["kind"]][int(op.expected(code) == op.TARGETS["B"])]


def outcomes(row, goal):
    hit = row["first"] == goal
    lift = hit and row["lift_step"] is not None
    return {"contact": hit, "lift": lift, "complete": lift and row["stopped"]}


def audit(r, variants=pick.VARIANTS):
    rows = r["rows"]
    fx = r["fixture"]
    if not fx["eligible"]:
        require(not rows, "excluded included")
        return
    require(
        set(rows) == set(variants)
        and fx["clean"]
        and all(fx[z][k] for z in pick.POSITIONS for k in ("a", "b")),
        "bad controls",
    )
    require(len(set(r["videos"].values())) == 6, "support count")
    for v in variants:
        require(
            set(rows[v]) == {op.branch(z, m, k) for z in pick.POSITIONS for m, k in pick.options(v)},
            "branches",
        )
        for pos in pick.POSITIONS:
            for mode, code in pick.options(v):
                name = op.branch(pos, mode, code)
                x = rows[v][name]
                b = rows["previous"][name]
                video, req = op.request(mode, code)
                require(
                    x["support"] == r["videos"][video]
                    and x["state"] == fx[pos]["state"]
                    and all(x[k] == b[k] for k in ("state", "view", "noise", "support", "slot")),
                    "unmatched start",
                )
                require(0 <= x["steps"] <= splits.WINDOW, "length")
                if x["first_status"] == "INVALID":
                    require(not x["steps"], "invalid command")
                else:
                    require(
                        x["slot"] == (-1 if req is None else req - 1)
                        and x["predicted"]
                        and x["predicted"]["base"] == b["predicted"]["base"],
                        "policy drift",
                    )
                if v in ("phase", "both"):
                    parent = rows["match" if v == "both" else "previous"][name]
                    require(
                        x["proposal"] == parent["proposal"] and x["predicted"] == parent["predicted"],
                        "state changed action",
                    )
                if x["lift_step"] is not None:
                    require(
                        x["first"] and 3 <= x["grasp_step"] <= x["lift_step"] <= x["steps"], "physical scores"
                    )
                if x["stopped"]:
                    require(
                        x["status"] == "DONE" and x["held_high_at_end"] and x["steps"] - x["lift_step"] <= 10,
                        "bad stop",
                    )
    require(len({x["noise"] for x in rows["previous"].values()}) == 1, "noise")
    for pos in pick.POSITIONS:
        require(
            len({x["view"] for name, x in rows["previous"].items() if name.startswith(pos + "_")}) == 1,
            "view",
        )


def metrics(rs, v, m, keys):
    def entry(r, pos, k, version=v):
        return r["rows"][version][op.branch(pos, m, k)]

    def scores(r, pos, k):
        return outcomes(entry(r, pos, k), target(r["case"], k))

    out = {}
    for pos in pick.POSITIONS:
        xs = [
            (entry(r, pos, k), entry(r, pos, k, "previous"), target(r["case"], k)) for r in rs for k in keys
        ]
        pairs = [(outcomes(a, g), outcomes(b, g)) for a, b, g in xs]
        loc = [(a["predicted"], g) for a, b, g in xs if a["predicted"] is not None]
        result = {
            "n": len(xs),
            "started": sum(a["steps"] > 0 for a, _, _ in xs),
            "wrong": sum(a["first"] is not None and a["first"] != g for a, _, g in xs),
            "no_grasp": sum(a["first"] is None for a, _, _ in xs),
            "false_done": sum(a["status"] == "DONE" and not outcomes(a, g)["lift"] for a, _, g in xs),
            "invalid": sum(a["first_status"] == "INVALID" for a, _, g in xs),
            "localized_n": len(loc),
            "nearest": sum(d["nearest"] == g for d, g in loc),
            "median_cm": float(np.median([d["distance_cm"][g] for d, g in loc])) if loc else None,
        }
        for field in ("contact", "lift", "complete"):
            if field == "complete" and m != "learned":
                continue
            result[field] = {
                "hits": sum(x[field] for x, _ in pairs),
                "only_new": sum(x[field] and not y[field] for x, y in pairs),
                "only_base": sum(y[field] and not x[field] for x, y in pairs),
                "all_requests": sum(all(scores(r, pos, k)[field] for k in keys) for r in rs),
            }
            if len(keys) == 4:

                def h(r, k, z=pos, f=field):
                    return scores(r, z, k)[f]

                result[field].update(
                    switched_request=sum(h(r, o + "1") and h(r, o + "2") for o in ("AB", "BA") for r in rs),
                    reversed_order=sum(h(r, "AB" + i) and h(r, "BA" + i) for i in ("1", "2") for r in rs),
                )
        out[pos] = result
    paired = {"n": len(rs) * len(keys), "cases": len(rs)}
    for field in ("contact", "lift", "complete"):
        if field == "complete" and m != "learned":
            continue
        paired[field] = {
            "follows": sum(all(scores(r, z, k)[field] for z in pick.POSITIONS) for r in rs for k in keys),
            "all_success": sum(all(scores(r, z, k)[field] for k in keys for z in pick.POSITIONS) for r in rs),
        }
    paired["original_site"] = sum(
        scores(r, "native", k)["contact"]
        and entry(r, "swapped", k)["first"] in splits.NAMES[r["case"]["kind"]]
        and not scores(r, "swapped", k)["contact"]
        for r in rs
        for k in keys
    )
    out["paired"] = paired
    return out


def summarize(records):
    require(records, "empty")
    seen = set()
    for r in records:
        audit(r)
        c = r["case"]
        key = (*op.key(c), c["kind"], c["shift"])
        require(key not in seen, "duplicate")
        seen.add(key)
    output = {}
    for src in splits.SOURCES:
        for kind in splits.NAMES:
            subset = [r for r in records if r["case"]["source"] == src and r["case"]["kind"] == kind]
            if not subset:
                continue
            good = [r for r in subset if r["fixture"]["eligible"]]
            require(good, "no valid trials")
            summary = {}
            for v in pick.VARIANTS:
                for m in ("learned", "auto", "free"):
                    for f, codes in pick.FAMILIES.items():
                        if (m, codes[0]) in set(pick.options(v)):
                            summary[v + "_" + m + "_" + f] = metrics(good, v, m, codes)
            output[src + "_" + kind] = {"cases": len(subset), "eligible": len(good), "scores": summary}
    return output


def recount(path, role):
    rows = []
    for rank in range(8):
        part = read(path / f"part{rank}.json")
        require([x["case"] for x in part] == list(splits.scenes(role))[rank::8], "case sequence")
        rows.extend(part)
    return summarize(rows)


def verify(paths):
    result = {}
    identities = set()
    for path in paths:
        d = read(path / "done.json")
        role = d["role"]
        require(d["verified_after"] and role not in result, "invalid run")
        identities.add(
            (
                d["code"],
                d["adapter"],
                d["hashes"]["state"],
                d["hashes"]["match"],
                d["old_gate"],
                d["old_align"],
            )
        )
        require(d["summary"] == recount(path, role), "bad score")
        result[role] = d["summary"]
    require(set(result) == {"human", "robot", "stress"} and len(identities) == 1, "incomplete cohort")
    return result


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(verify([Path(x) for x in sys.argv[1:]]), indent=2, allow_nan=False))
