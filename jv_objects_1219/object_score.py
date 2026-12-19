"""Offline recount. One cell per source, physical start and demonstration rank."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import object_plan as p
from protocol import read, require


def results(rs):
    return [r for r in rs if r["fixture"]["eligible"]]


def items(rs, layout, mode, codes):
    return [(r["rows"][p.branch(layout, mode, k)], k) for r in rs for k in codes]


def table(xs):
    return {
        "n": len(xs),
        "hit": sum(p.hit(x, k) for x, k in xs),
        "lifted": sum(p.hit(x, k) and x["lift_step"] is not None for x, k in xs),
        "started": sum(x["steps"] > 0 for x, k in xs),
        "invalid": sum(not p.valid(x) for x, k in xs),
        "no_grasp": sum(x["first_object"] is None for x, k in xs),
        "opposite": sum(x["first_object"] in p.TARGETS.values() and not p.hit(x, k) for x, k in xs),
        "distractor": sum(
            x["first_object"] is not None and x["first_object"] not in p.TARGETS.values() for x, k in xs
        ),
        "timely_stop_hits": sum(p.hit(x, k) and x["stopped"] for x, k in xs),
        "done_without_grasp": sum(x["status"] == "DONE" and x["first_object"] is None for x, k in xs),
        "first": dict(Counter(x["first_object"] or "none" for x, k in xs)),
    }


def swap(rs, mode, codes):
    summary = Counter()
    for r in rs:
        for k in codes:
            a, b = (r["rows"][p.branch(layout, mode, k)] for layout in p.LAYOUTS)
            summary[p.pair_category(a, b, k)] += 1
    return dict(
        n=sum(summary.values()),
        **{
            s: summary[s]
            for s in (
                "identity_correct",
                "identity_wrong",
                "old_site_after_correct",
                "old_site_after_wrong",
                "distractor",
                "missing_grasp",
            )
        },
    )


def delta(rs, layout, mode, pairs):
    # An edge may reuse the same oracle clip. These are descriptive matched contrasts.
    changes = Counter()
    for r in rs:
        for left, right in pairs:
            x, y = (p.hit(r["rows"][p.branch(layout, mode, k)], k) for k in (left, right))
            changes[x, y] += 1
    n = sum(changes.values())
    a, b = changes[True, False], changes[False, True]
    return {
        "n": n,
        "both": changes[True, True],
        "neither": changes[False, False],
        "left_only": a,
        "right_only": b,
        "delta_pp": 100 * (a - b) / n if n else None,
    }


def pair_tests(rs, layout, mode):
    def success(r, code):
        return p.hit(r["rows"][p.branch(layout, mode, code)], code)

    result = {}
    for family in ("single", "oracle"):
        a, b = family + "A", family + "B"
        result[family + "_both"] = sum(success(r, a) and success(r, b) for r in rs)
        result[family + "_reversed"] = sum(
            r["rows"][p.branch(layout, mode, a)]["first_object"] == p.TARGETS["B"]
            and r["rows"][p.branch(layout, mode, b)]["first_object"] == p.TARGETS["A"]
            for r in rs
        )
    result["oracle_minus_single"] = delta(rs, layout, mode, [("oracle" + x, "single" + x) for x in "AB"])
    if mode != "auto":
        result["dual_all_four"] = sum(all(success(r, c) for c in p.COMPOSITE) for r in rs)
        result["dual_both_in_order"] = sum(
            success(r, o + "1") and success(r, o + "2") for o in ("AB", "BA") for r in rs
        )
        result["dual_both_after_reversal"] = sum(
            success(r, "AB" + j) and success(r, "BA" + j) for j in ("1", "2") for r in rs
        )
        for j in ("1", "2"):
            # Report separately because a local request for the crop is always 1.
            right = [o + j for o in ("AB", "BA")]
            result["oracle_minus_dual_request_" + j] = delta(
                rs, layout, mode, [("oracle" + k[int(j) - 1], k) for k in right]
            )
            result["oracle_both_ordered_" + j] = sum(
                all(success(r, "oracle" + k[int(j) - 1]) for k in right) for r in rs
            )
    return result


def summary(records):
    rs = results(records)
    require(len({p.key(r["case"]) for r in records}) == len(records), "duplicates")
    for r in records:
        p.validate(r)
    sets = {}
    fixtures = {}
    for r in rs:
        c = r["case"]
        v = (c["source"], c["support_rank"])
        require(sets.setdefault(v, r["videos"]) == r["videos"], "video mismatch across trials")
        for layout in p.LAYOUTS:
            a = r["rows"][p.branch(layout, "learned", "singleA")]
            identity = (c["task"], c["init"], layout)
            require(
                fixtures.setdefault(identity, (a["scene"], a["noise"])) == (a["scene"], a["noise"]),
                "different physical start",
            )
    out = {
        "cells": len(records),
        "eligible": len(rs),
        "physical_starts": len(fixtures) // 2,
        "excluded": len(records) - len(rs),
        "attempts": 40 * len(rs),
        "by_mode": {},
    }
    for mode in p.MODES:
        categories = {"single": ("singleA", "singleB"), "oracle": ("oracleA", "oracleB")}
        if mode != "auto":
            categories["dual"] = p.COMPOSITE
        d = out["by_mode"][mode] = {}
        for layout in p.LAYOUTS:
            z = d[layout] = {"comparisons": pair_tests(rs, layout, mode)}
            for family, codes in categories.items():
                a = items(rs, layout, mode, codes)
                z[family] = {
                    "total": table(a),
                    "by_code": {k: table(items(rs, layout, mode, [k])) for k in codes},
                }
                if mode != "learned":
                    for row in [z[family]["total"], *z[family]["by_code"].values()]:
                        row["timely_stop_hits"] = None
        d["position"] = {
            family: {"total": swap(rs, mode, codes), "by_code": {k: swap(rs, mode, [k]) for k in codes}}
            for family, codes in categories.items()
        }
    return out


def recount(folder):
    meta = read(folder / "identity.json")
    require(
        meta["model"] == p.MODEL and meta["head_sha"] == p.HEAD and meta["training"] is False, "wrong model"
    )
    cases = p.cases(meta["source"], meta["task"])
    rows = []
    for i in range(8):
        group = read(folder / f"part{i}.json")
        require([r["case"] for r in group] == cases[i::8], "missing cases or wrong seed")
        rows.extend(group)
    return meta, rows, summary(rows)


def collect(folders):
    groups = {}
    version = set()
    for path in folders:
        meta, rows, stats = recount(path)
        done = read(path / "done.json")
        require(
            all(done[k] == v for k, v in meta.items())
            and done["checked_after"]
            and stats == done["summary"]
            and done["attempts"] == stats["attempts"],
            "summary drift",
        )
        tag = meta["source"], meta["task"]
        require(tag not in groups, "duplicate shard")
        groups[tag] = rows
        version.add(meta["code"])
    require(
        len(version) == 1 and set(groups) == {(s, t) for s in p.SOURCES for t in p.TASKS},
        "incomplete experiment",
    )
    return {s: summary([r for t in p.TASKS for r in groups[s, t]]) for s in p.SOURCES}


if __name__ == "__main__":
    print(json.dumps(collect([Path(k) for k in sys.argv[1:]]), indent=2, allow_nan=False))
