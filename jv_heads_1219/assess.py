"""Prespecified paired comparisons. Never score a selector using its own predictions."""

from __future__ import annotations

import design
import dual
import numpy as np
from protocol import read, require

MODES = ("original", "learned")
REQUESTS = ("requested", "wrong_ordinal")


def setup_cases(role, rank, n):
    if role == "fit":
        return design.assigned(rank, n)
    return list(dual.cases(role))[rank::n]


def ordinary(model, case, rgb, prefix, mode, folder):
    import runtime
    import trials

    model.enabled = mode == "learned"
    arms = {}
    for req in REQUESTS:
        recorder = design.Recorder("A")
        summary, tr = trials.attempt(
            model,
            case,
            rgb,
            runtime.history_inputs(),
            case["first_seed"],
            request=design.requests(case)[req],
            prefix=prefix,
            gate_study=recorder,
        )
        tr["physical_steps"] = np.asarray(recorder.transitions, float).reshape(-1, 8)
        trials.store(folder / (mode + "_" + req + ".npz"), tr)
        arms[req] = recorder.finish(summary, case["ordinal"])
    return arms


def audit_pair(result, role):
    if not result["eligible"]:
        require(result.get("reason") in ("missing_verified_grasp", "not_both_feasible"), "exclusion")
        return
    regular = role == "fit"
    modes = MODES if regular else dual.MODES
    arms = result["arms"]
    require(set(arms) == set(modes), "modes")
    if regular:
        require(all(set(arms[m]) == set(REQUESTS) for m in modes), "paired requests")
    else:
        require(result["fixture"]["a"] and result["fixture"]["b"], "unverified")
        for m in modes:
            score = dual.score(arms[m]["branches"])
            if all("raw_view" not in a for a in arms[m]["branches"].values()):
                score.pop("rerender_differences")
            if m == "free":
                score["strict_four"] = None
            require(arms[m]["score"] == score, "recount")
    sets = [arms[m] if regular else arms[m]["branches"] for m in modes]
    for k in sets[0]:
        common = (
            ("observation_sha", "scene_sha", "noise_sha", "slot", "proposed_sha", "verbs")
            if regular
            else ("view", "scene", "noise", "slot", "proposal", "support", "verbs")
        )
        for f in common:
            require(all(a[k][f] == sets[0][k][f] for a in sets), "changed " + f)
    if regular:
        for f in ("scene_sha", "observation_sha", "noise_sha"):
            require(len({a[k][f] for a in sets for k in a}) == 1, "different start")
        for a in sets:
            require(all(a[k]["history_n"] == 0 for k in a), "history")
        if result["split"] == "held":
            old = design.reference()[design.key(result)]
            require(old["support_sha"] == result["support_sha"], "support drift")
            result["same_reference"] = all(
                arms["original"][k][f] == old["detail"][k][f]
                for k in REQUESTS
                for f in ("trajectory_sha", "first_status", "status", "slot", "success", "steps")
            )


def single_stats(rows):
    result = {}
    for mode in MODES:
        keys = [
            "start",
            "reach",
            "success",
            "wrong_started",
            "wrong_reach",
            "wrong_handled",
            "paired_success",
            "ready_order",
        ]
        d = dict.fromkeys(keys, 0)
        for r in rows:
            a, b = (r["arms"][mode][k] for k in REQUESTS)
            control = b["steps"] == 0 and b["status"] == ("NOT_READY" if r["ordinal"] == 1 else "DONE")
            ranked = (
                a["initial_ready"] is not None
                and b["initial_ready"] is not None
                and a["initial_ready"] > b["initial_ready"]
            )
            for k, v in zip(
                keys,
                [
                    a["steps"] > 0,
                    a["reached"],
                    a["success"],
                    b["steps"] > 0,
                    b["reached"],
                    control,
                    a["success"] and control,
                    ranked,
                ],
            ):
                d[k] += int(v)
        result[mode] = d
    result["pairs"] = len(rows)
    return result


def summarize(role, records):
    expected = [x for rank in range(8) for x in setup_cases(role, rank, 8)]
    require(len(records) == len(expected), "incomplete")
    for r, c in zip(records, expected):
        require(all(r[k] == v for k, v in c.items()), "case mismatch")
        audit_pair(r, role)
    ok = [r for r in records if r["eligible"]]
    result = {"processed": len(records), "excluded": len(records) - len(ok), "eligible": len(ok)}
    if role == "fit":
        result["matched_prior"] = sum(r["same_reference"] for r in ok if r["split"] == "held")
        for split in ("dev", "held"):
            for src in ("human", "robot"):
                selected = [r for r in ok if r["split"] == split and r["source"] == src]
                for j in (1, 2):
                    result[f"{split}_{src}_{j}"] = single_stats([r for r in selected if r["ordinal"] == j])
                groups = {}
                for r in selected:
                    groups.setdefault((r["task"], r["init"]), {})[r["ordinal"]] = r
                both = [g for g in groups.values() if len(g) == 2]
                require(all(g[1]["support_sha"] == g[2]["support_sha"] for g in both), "different support")
                flip = {"pairs": len(both)}
                for m in MODES:
                    flip[m] = sum(
                        all(
                            g[j]["arms"][m]["requested"]["initial_ready"] is not None
                            and g[j]["arms"][m]["wrong_ordinal"]["initial_ready"] is not None
                            and g[j]["arms"][m]["requested"]["initial_ready"]
                            > g[j]["arms"][m]["wrong_ordinal"]["initial_ready"]
                            for j in (1, 2)
                        )
                        for g in both
                    )
                result[f"{split}_{src}_ready_both_correct"] = flip
    else:
        for m in dual.MODES:
            data = [r["arms"][m]["score"] for r in ok]
            result[m] = (
                {k: sum(int(d[k]) for d in data) if data[0][k] is not None else None for k in data[0]}
                if data
                else {}
            )
        result["quartets"] = len(ok)
        result["physical_starts"] = len({(r["task"], r["init"]) for r in ok})
    require(len(ok) > 0, "no eligible data")
    return result


def recount(path):
    meta = read(path / "identity.json")
    require(meta["model"] == design.MODEL, "unexpected policy")
    return summarize(meta["role"], [r for i in range(8) for r in read(path / f"part{i}.json")])


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(recount(Path(sys.argv[1])), indent=2, allow_nan=False))
