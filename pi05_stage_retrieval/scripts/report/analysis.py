"""Numbers of the report (GOAL.md 10, 11) from the per-trial records of load.py. Statistics: scripts/ci_stats.py
(copied from ctx_index): Wilson intervals, exact two-sided McNemar over (task, perturbation, init state) pairs,
Newcombe's paired interval, and the four classes of section 11."""
from __future__ import annotations

import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ci_stats as CS  # noqa: E402

HELD_TASKS = ("S1", "S2", "O1", "O2")
TRAIN_TASKS = ("TS1", "TS2", "TO1", "TO2")
PERTURBS = ("none", "shift5", "shift10", "swap")


def select(rows, **kw):
    out = []
    for r in rows:
        ok = True
        for k, v in kw.items():
            if isinstance(v, (list, tuple, set)):
                ok &= r[k] in v
            else:
                ok &= r[k] == v
        if ok:
            out.append(r)
    return out


def key(r):
    return (r["task"], r["perturb"], r["init_state"])


def succ_map(rows):
    m = {}
    for r in rows:
        k = key(r)
        assert k not in m, ("duplicate trial", r["cell"], k)
        m[k] = r["success"]
    return m


def rate(rows):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    lo, hi = CS.wilson(k, n) if n else (0.0, 0.0)
    return {"k": k, "n": n, "pct": 100 * k / n if n else None, "wilson_pct": [100 * lo, 100 * hi]}


def compare(rows, a: dict, b: dict, **common) -> dict:
    """a, b: selectors of the two models (e.g. {"model": "K", "library": "L1"}); per seed and pooled over seeds.
    Pooling = the union of the per-seed pairs (keys made distinct by the seed)."""
    out = {}
    pa_all, pb_all = {}, {}
    for seed in (42, 43):
        ra = select(rows, seed=seed, **a, **common)
        rb = select(rows, seed=seed, **b, **common)
        if not ra or not rb:
            continue
        sa, sb = succ_map(ra), succ_map(rb)
        if set(sa) != set(sb):
            out[f"seed{seed}"] = {"error": f"unpaired: {len(sa)} vs {len(sb)}"}
            continue
        c = CS.paired(sa, sb)
        c["class"] = CS.classify(c["diff_pp"], c["p"])
        out[f"seed{seed}"] = c
        pa_all.update({(seed, *k): v for k, v in sa.items()})
        pb_all.update({(seed, *k): v for k, v in sb.items()})
    if pa_all and len(out) == 2 and all("error" not in v for v in out.values()):
        c = CS.paired(pa_all, pb_all)
        c["class"] = CS.classify(c["diff_pp"], c["p"])
        out["pooled"] = c
        out["both_seeds_positive"] = all(out[f"seed{s}"]["diff_pp"] > 0 for s in (42, 43))
    return out


def outcome_table(rows):
    c = collections.Counter(r["outcome"] for r in rows)
    n = len(rows)
    return {k: {"n": v, "pct": 100 * v / n} for k, v in sorted(c.items())} | {"total": n}


def first_close_place(rows):
    """Shift perturbations: is the first gripper close nearer the target's old (unperturbed) place or its new one."""
    old = new = none = 0
    for r in rows:
        a, b = r.get("first_close_dist_old"), r.get("first_close_dist_new")
        if a is None or b is None:
            none += 1
        elif a < b:
            old += 1
        else:
            new += 1
    return {"old": old, "new": new, "no_close": none, "old_share_of_closed": old / max(1, old + new)}


def retrieval_summary(rows):
    keys = ("refresh_rate", "retrieved_same_task", "retrieved_top1_same_task", "retrieved_support", "retrieved_stage_match",
            "changed_ids_rate")
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(v)) if v else None
    hit = [r for r in rows if r.get("retrieved_top1_same_task") is not None]
    good = [r for r in hit if r["retrieved_top1_same_task"] >= 0.999]
    out["trials_all_top1_target_task"] = len(good)
    out["failure_rate_given_all_top1_target_task"] = (sum(not r["success"] for r in good) / len(good)) if good else None
    out["trials_with_retrieval"] = len(hit)
    out["empty_slots"] = int(sum(r.get("empty_slots", 0) for r in rows))
    return out


def latency(rows):
    out = {}
    for k in ("encode_ms", "rank_ms", "build_ms", "kv_ms", "sample_ms", "total_ms"):
        v = [r["timing_median"][k] for r in rows if k in (r.get("timing_median") or {})]
        if v:
            out[k] = {"median_of_trial_medians": float(np.median(v)), "p90": float(np.percentile(v, 90)), "trials": len(v)}
    return out
