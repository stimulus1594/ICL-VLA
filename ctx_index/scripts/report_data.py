"""Result loading for the ctx_index report (scripts/make_report.py): per-trial success, the layout records (first close
nearer the old / new place, lost to the old place) and the per-inference alignment records, with layout_test's
definitions (relayout/report.py, copied: first close = first policy step whose gripper command goes from <= 0 to > 0;
'old' / 'new' = the EE xy at that step is nearer the target's unperturbed settled place / its actual place; lost to the
old place = succeeds unperturbed and, perturbed, fails with its first close nearer the old place).

Roots: ctx_index/outputs/eval for this task's models; layout_test/outputs/eval for cf_a2, cf_a2_demo_siglip, b1, b0;
relayout/outputs/eval for relayout's models (read only).
"""

from __future__ import annotations

import collections
import json
import pathlib
import statistics

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CI = ZW / "ctx_index"
ROOTS = {"ci": CI / "outputs" / "eval", "lt": ZW / "layout_test" / "outputs" / "eval",
         "rl": ZW / "relayout" / "outputs" / "eval"}
LT_MODELS = {"cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "b0"}
RL_MODELS = {"replay_open", "replay_state", "track_oracle", "rl_cpl", "rl_cpl_s43", "rl_mate_nat_shf",
             "rl_mate_nat_shf_s43", "cf_a2_retest"}
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD, TRAIN = ["S1", "S2", "O1", "O2"], ["TO1", "TO2"]
PERTURBS = ["none", "shift5", "shift10", "swap"]


def root_of(model: str) -> pathlib.Path:
    if model in LT_MODELS:
        return ROOTS["lt"]
    if model in RL_MODELS:
        return ROOTS["rl"]
    return ROOTS["ci"]


def paths(model: str, perturb: str, key: str):
    suite, tid = TASKS[key]
    d = root_of(model) / model / perturb / suite
    return d / f"task_{tid:02d}.json", d / f"task_{tid:02d}.layout.json"


def keys_for(perturb: str, group: list[str]) -> list[str]:
    return [k for k in group if not (perturb == "swap" and TASKS[k][0] == "libero_spatial")]


def where(t: dict) -> str:
    fc = t["first_close"]
    if fc is None:
        return "none"
    if t["perturb"] == "none":
        return "closed"
    return "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new"


_CACHE: dict = {}


def cell(model: str, perturb: str, key: str) -> dict | None:
    ck = (model, perturb, key)
    if ck in _CACHE:
        return _CACHE[ck]
    rp, lp = paths(model, perturb, key)
    if not (rp.exists() and lp.exists()):
        _CACHE[ck] = None
        return None
    r, lay = json.loads(rp.read_text()), json.loads(lp.read_text())
    assert r["args"]["perturb"] == perturb and r["num_trials"] == 50, (model, perturb, key)
    assert [t["init_state"] for t in r["trials"]] == list(range(50)), (model, perturb, key)
    assert r["args"]["seed"] == 7 and r["args"]["replan_steps"] == 5, (model, perturb, key)
    succ = {t["init_state"]: bool(t["success"]) for t in r["trials"]}
    lt = {t["init_state"]: t for t in lay["trials"]}
    w = {i: where(t) for i, t in lt.items()}
    d_old = [t["first_close"]["dist_target_old"] for t in lt.values() if t["first_close"]]
    d_new = [t["first_close"]["dist_target_new"] for t in lt.values() if t["first_close"]]
    out = {"model": model, "perturb": perturb, "task": key, "success": sum(succ.values()), "n": len(succ),
           "succ": succ, "steps": {t["init_state"]: int(t["steps"]) for t in r["trials"]}, "where": w,
           "first_close": dict(collections.Counter(w.values())),
           "median_dist_old_cm": round(100 * statistics.median(d_old), 1) if d_old else None,
           "median_dist_new_cm": round(100 * statistics.median(d_new), 1) if d_new else None,
           "layout_eval": r["args"].get("layout_eval"), "code_version": r.get("code_version"),
           "model_code_version": lay.get("model_code_version"), "demo": r.get("demo"),
           "retrieval": {t["init_state"]: t.get("retrieval") for t in r["trials"]},
           "file": str(rp), "layout_file": str(lp), "args": r["args"]}
    if perturb == "swap":
        out["partner_in_basket"] = sum(bool(t.get("swap_partner_in_basket")) for t in lt.values())
    _CACHE[ck] = out
    return out


def successes(model: str, perturb: str, group: list[str]) -> dict | None:
    """{(task, init_state): success} over the tasks of the group (swap: Object tasks only), or None if a cell is missing."""
    out = {}
    for k in keys_for(perturb, group):
        c = cell(model, perturb, k)
        if c is None:
            return None
        out.update({(k, i): s for i, s in c["succ"].items()})
    return out


def aggregate(model: str, perturb: str, group: list[str]) -> dict | None:
    """relayout/report.py's aggregate (same definitions), plus the files it read."""
    cs = {k: cell(model, perturb, k) for k in keys_for(perturb, group)}
    if any(v is None for v in cs.values()):
        return None
    k = sum(c["success"] for c in cs.values())
    n = sum(c["n"] for c in cs.values())
    fc = collections.Counter()
    for c in cs.values():
        fc.update(c["first_close"])
    out = {"success": k, "n": n, "rate": k / n, "per_task": {kk: c["success"] for kk, c in cs.items()},
           "first_close": dict(fc), "files": [c["file"] for c in cs.values()]}
    if perturb != "none":
        base = {kk: cell(model, "none", kk) for kk in cs}
        if all(b is not None for b in base.values()):
            r = range(50)
            out.update(
                none_success=sum(base[kk]["succ"][i] for kk in cs for i in r),
                lost_old=sum(base[kk]["succ"][i] and not cs[kk]["succ"][i] and cs[kk]["where"][i] == "old"
                             for kk in cs for i in r),
                lost_new=sum(base[kk]["succ"][i] and not cs[kk]["succ"][i] and cs[kk]["where"][i] == "new"
                             for kk in cs for i in r))
        closed = fc.get("old", 0) + fc.get("new", 0)
        out["nearer_old_frac"] = fc.get("old", 0) / closed if closed else None
        if perturb == "swap":
            out["partner_in_basket"] = sum(c["partner_in_basket"] for c in cs.values())
    return out
