"""Frozen, paired RGB inputs. Unique physical rollouts are separate from logical comparisons."""

from __future__ import annotations

import random

import design
import dual
import numpy as np
from protocol import array_hash, require

MODEL = design.MODEL
HEAD = "df749f4ead7f043f8902f7b6918400a4f1d280cc0083f9d226b548a468f92d23"
SOURCES = ("human", "robot")
TASKS = dual.TASKS
LAYOUTS = ("native", "swapped")
MODES = ("learned", "free", "auto")
TARGETS = {"A": dual.OBJECTS[0], "B": dual.OBJECTS[1]}
COMPOSITE = ("AB1", "AB2", "BA1", "BA2")


def cases(source, task):
    require(source in SOURCES and task in TASKS, "bad assignment")
    return [c for c in dual.cases(source) if c["task"] == task]


def key(c):
    return (c["source"], c["task"], c["init"], c["support_rank"])


def clips(a, b):
    """Ground-truth splice at 8. No learned boundary, demonstration state or target labels."""
    original = dual.compose(a, b)
    result = dict(singleA=a, singleB=b, **original)
    for order in dual.ORDERS:
        for pos, letter in enumerate(order):
            part = original[order][8 * pos : 8 * (pos + 1)]
            resized = np.repeat(part, 2, axis=0)
            name = "oracle" + letter
            require(np.array_equal(result.setdefault(name, resized), resized), "inconsistent oracle")
    require(len({array_hash(v) for v in result.values()}) == 6, "degenerate support")
    return result


def videos(bank, case):
    import frozen

    return clips(*(frozen.video_for(bank, dict(case, task=t), "correct") for t in TASKS))


def options():
    for mode in MODES:
        for family in ("single", "oracle"):
            for letter in TARGETS:
                yield mode, family + letter
        if mode != "auto":
            for code in COMPOSITE:
                yield mode, code


def branch(layout, mode, code):
    return f"{layout}_{mode}_{code}"


def request(mode, code):
    if code in COMPOSITE:
        require(mode != "auto", "ambiguous auto")
        return code[:2], int(code[2])
    require(code in ("singleA", "singleB", "oracleA", "oracleB"), "unknown request")
    return code, None if mode == "auto" else 1


def expected(code):
    return dual.target(code[:2], int(code[2])) if code in COMPOSITE else TARGETS[code[-1]]


def schedule(case):
    # Keep counterparts close for restartability. Randomize without using observed outcomes.
    rng = random.Random(case["first_seed"] + case["support_rank"] * 777)
    blocks = list(options())
    rng.shuffle(blocks)
    plan = []
    for mode, code in blocks:
        layouts = list(LAYOUTS)
        rng.shuffle(layouts)
        plan.extend((layout, mode, code) for layout in layouts)
    return plan


def valid(x):
    return x["first_status"] != "INVALID"


def hit(x, code):
    return bool(valid(x) and x["first_object"] == expected(code))


def pair_category(x, y, code):
    a, b = x["first_object"], y["first_object"]
    if a is None or b is None:
        return "missing_grasp"
    if a not in TARGETS.values() or b not in TARGETS.values():
        return "distractor"
    if a == b:
        return "identity_correct" if a == expected(code) else "identity_wrong"
    return "old_site_after_correct" if a == expected(code) else "old_site_after_wrong"


def validate(r):
    """Recheck coverage, control equivalence and treatment identity at full precision."""
    c = r["case"]
    fx = r["fixture"]
    rows = r["rows"]
    if not fx["eligible"]:
        require(
            not rows and (not fx["clean"] or not all(fx[t]["a"] and fx[t]["b"] for t in LAYOUTS)),
            "bad exclusion",
        )
        return
    require(fx["clean"] and all(fx[t]["a"] and fx[t]["b"] for t in LAYOUTS), "infeasible")
    require(set(rows) == {branch(*key) for key in schedule(c)} and len(rows) == 40, "missing branches")
    require(len({x["noise"] for x in rows.values()}) == 1, "noise mismatch")
    for layout in LAYOUTS:
        for field in ("scene", "view"):
            require(len({rows[branch(layout, m, k)][field] for m, k in options()}) == 1, "unpaired " + field)
    for f in ("scene", "view"):
        require(rows["native_learned_AB1"][f] != rows["swapped_learned_AB1"][f], "unchanged " + f)
    require(len(r["videos"]) == len(set(r["videos"].values())) == 6, "clip audit")
    for layout, mode, code in schedule(c):
        x = rows[branch(layout, mode, code)]
        video, q = request(mode, code)
        require(x["support"] == r["videos"][video] and x["steps"] >= 0, "support or steps")
        if mode == "auto":
            require(x["slot"] == -1 and x["first_status"] == "AUTO" and x["steps"] > 0, "auto")
        elif valid(x):
            require(x["slot"] == q - 1 and x["proposal"] is not None, "routing")
            if mode == "free":
                require(x["steps"] > 0, "bypass")
        else:
            require(x["steps"] == 0 and x["status"] == "INVALID", "invalid request moved")
        if mode == "free":
            ref = rows[branch(layout, "learned", code)]
            for field in ("proposal", "slot", "predicted", "verbs", "initial_logits"):
                require(x[field] == ref[field], "action or logits drift " + field)
        require((x["first_object"] is None) == (x["grasp_step"] is None), "contact")
        if x["lift_step"] is not None:
            require(3 <= x["grasp_step"] <= x["lift_step"] <= x["steps"], "lift")
        if x["stopped"]:
            require(mode == "learned" and x["status"] == "DONE" and x["steps"] - x["grasp_step"] <= 5, "stop")
