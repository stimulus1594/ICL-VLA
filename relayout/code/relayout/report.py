"""Tables of the layout-perturbation evaluations of every model (relayout R1-R3), with layout_test's definitions.

Results: layout_test/outputs/eval/<model>/... for the earlier models (cf_a2, cf_a2_demo_siglip, b1, vid_a_robot, b0;
read only) and relayout/outputs/eval/<model>/... for the new ones; both written by layout_eval (tag layout_m1) with the
same protocol (50 trials, init states 0-49, seed 7, replan 5, texture colour fix).

Definitions (layout_test/lib/layout_report.py): first close = first policy step whose gripper command goes from <= 0 to
> 0; 'old' / 'new' = the EE xy at that step is nearer the target's unperturbed settled place / its actual place;
lost to the old place = a trial that succeeds unperturbed and, perturbed, fails with its first close nearer the old place.
Paired two-sided exact McNemar over (task, init state).

  python -m relayout.report --models cf_a2,rl_cpl,rl_dec --out $RL/outputs/report/layout_tables.json --md $RL/outputs/report/LAYOUT.md
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import statistics

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
ROOTS = {"layout_test": ZW / "layout_test" / "outputs" / "eval", "relayout": ZW / "relayout" / "outputs" / "eval"}
OLD_MODELS = {"cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "b0"}
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5),
         "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD, TRAIN = ["S1", "S2", "O1", "O2"], ["TO1", "TO2"]
PERTURBS = ["none", "shift5", "shift10", "swap"]
LABEL = {"cf_a2": "CF*", "cf_a2_demo_siglip": "CF*+DS", "b1": "B1", "vid_a_robot": "V-R", "b0": "B0",
         "rl_cpl": "CF* + relayout, coupled", "rl_dec": "CF* + relayout, decoupled (ours)",
         "replay_open": "replay, open loop", "replay_state": "replay, nearest state", "b0h": "B0 (held-out)",
         "replay_rt": "replay of the re-targeted demo", "cf_a2_rt": "CF* + re-targeted demo",
         "rl_dec_c2": "decoupled, demo masked", "rl_dec_c3": "decoupled, paired task's demo", "rl_dec_10000": "decoupled @10k",
         "rl_app": "decoupled + appearance groups", "rl_app_np": "decoupled + appearance, no instruction",
         "rl_app_c2": "appearance, demo masked", "rl_app_c3": "appearance, paired task's demo",
         "track_oracle": "trajectory transfer (oracle)", "track_dino": "trajectory transfer (DINOv2)",
         "cf_a2_np": "CF*, no instruction", "rl_dec_np": "decoupled, no instruction", "rl_cpl_np": "coupled, no instruction",
         "rl_app_10000": "appearance @10k", "rl_app_np_10000": "appearance @10k, no instruction",
         "rl_app8": "decoupled + appearance 0.8", "rl_app8_np": "decoupled + appearance 0.8, no instruction",
         "rl_shape": "decoupled + shape groups", "rl_shape_np": "decoupled + shape groups, no instruction",
         "rl_shape8": "decoupled + shape groups 0.8", "rl_shape8_np": "decoupled + shape groups 0.8, no instruction",
         "rl_same": "decoupled + same-shape groups", "rl_same_np": "decoupled + same-shape groups, no instruction",
         "rl_same8": "decoupled + same-shape groups 0.8", "rl_same8_np": "decoupled + same-shape groups 0.8, no instruction",
         "rl_mate": "decoupled + spot-mate groups", "rl_mate_np": "decoupled + spot-mate groups, no instruction",
         "rl_mate_shf": "decoupled + spot-mate groups + shuffled scenes",
         "rl_mate_shf_np": "decoupled + spot-mate groups + shuffled scenes, no instruction",
         "rl_dec_shf": "decoupled + shuffled scenes", "rl_dec_shf_np": "decoupled + shuffled scenes, no instruction",
         "rl_mate_held": "decoupled + spot-mate groups with held-out cues",
         "rl_mate_held_np": "decoupled + spot-mate groups with held-out cues, no instruction",
         "cf_a2_retest": "CF* (re-evaluated)"}


def root_of(model: str) -> pathlib.Path:
    return ROOTS["layout_test" if model in OLD_MODELS else "relayout"]


def paths(model: str, perturb: str, key: str):
    suite, tid = TASKS[key]
    d = root_of(model) / model / perturb / suite
    return d / f"task_{tid:02d}.json", d / f"task_{tid:02d}.layout.json"


def available(model: str, perturb: str, key: str) -> bool:
    r, l = paths(model, perturb, key)
    return r.exists() and l.exists()


def where(t: dict) -> str:
    fc = t["first_close"]
    if fc is None:
        return "none"
    if t["perturb"] == "none":
        return "closed"
    return "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new"


def cell(model: str, perturb: str, key: str) -> dict | None:
    if not available(model, perturb, key):
        return None
    rp, lp = paths(model, perturb, key)
    r, lay = json.loads(rp.read_text()), json.loads(lp.read_text())
    assert r["args"]["perturb"] == perturb and r["num_trials"] == 50, (model, perturb, key)
    assert [t["init_state"] for t in r["trials"]] == list(range(50))
    succ = {t["init_state"]: bool(t["success"]) for t in r["trials"]}
    lt = {t["init_state"]: t for t in lay["trials"]}
    w = {i: where(t) for i, t in lt.items()}
    d_old = [t["first_close"]["dist_target_old"] for t in lt.values() if t["first_close"]]
    d_new = [t["first_close"]["dist_target_new"] for t in lt.values() if t["first_close"]]
    out = {"success": sum(succ.values()), "n": len(succ), "succ": succ, "where": w,
           "first_close": dict(collections.Counter(w.values())),
           "median_dist_old_cm": round(100 * statistics.median(d_old), 1) if d_old else None,
           "median_dist_new_cm": round(100 * statistics.median(d_new), 1) if d_new else None,
           "layout_eval": r["args"].get("layout_eval"), "demo": r.get("demo")}
    if perturb == "swap":
        out["partner_in_basket"] = sum(bool(t.get("swap_partner_in_basket")) for t in lt.values())
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def keys_for(perturb: str, group: list[str]) -> list[str]:
    return [k for k in group if not (perturb == "swap" and TASKS[k][0] == "libero_spatial")]


def aggregate(model: str, perturb: str, group: list[str]) -> dict | None:
    cs = {k: cell(model, perturb, k) for k in keys_for(perturb, group)}
    if any(v is None for v in cs.values()):
        return None
    k = sum(c["success"] for c in cs.values())
    n = sum(c["n"] for c in cs.values())
    fc = collections.Counter()
    for c in cs.values():
        fc.update(c["first_close"])
    lo, hi = wilson(k, n)
    out = {"success": k, "n": n, "rate": k / n, "wilson": [lo, hi], "per_task": {kk: c["success"] for kk, c in cs.items()},
           "first_close": dict(fc)}
    if perturb != "none":
        base = {kk: cell(model, "none", kk) for kk in cs}
        n10 = sum(base[kk]["succ"][i] and not cs[kk]["succ"][i] for kk in cs for i in range(50))
        n01 = sum(not base[kk]["succ"][i] and cs[kk]["succ"][i] for kk in cs for i in range(50))
        base_succ = sum(base[kk]["succ"][i] for kk in cs for i in range(50))
        kept = sum(base[kk]["succ"][i] and cs[kk]["succ"][i] for kk in cs for i in range(50))
        lost_old = sum(base[kk]["succ"][i] and not cs[kk]["succ"][i] and cs[kk]["where"][i] == "old" for kk in cs for i in range(50))
        lost_new = sum(base[kk]["succ"][i] and not cs[kk]["succ"][i] and cs[kk]["where"][i] == "new" for kk in cs for i in range(50))
        closed = fc.get("old", 0) + fc.get("new", 0)
        out.update(vs_none={"only_none": n10, "only_perturbed": n01, "p": mcnemar_exact(n10, n01)},
                   none_success=base_succ, kept=kept, lost_old=lost_old, lost_new=lost_new,
                   nearer_old_frac=fc.get("old", 0) / closed if closed else None,
                   none_success_same_tasks=base_succ)
        if perturb == "swap":
            out["partner_in_basket"] = sum(c["partner_in_basket"] for c in cs.values())
    return out


def paired(model_a: str, model_b: str, perturb: str, group: list[str]) -> dict | None:
    ks = keys_for(perturb, group)
    ca = {k: cell(model_a, perturb, k) for k in ks}
    cb = {k: cell(model_b, perturb, k) for k in ks}
    if any(v is None for v in list(ca.values()) + list(cb.values())):
        return None
    n10 = sum(ca[k]["succ"][i] and not cb[k]["succ"][i] for k in ks for i in range(50))
    n01 = sum(not ca[k]["succ"][i] and cb[k]["succ"][i] for k in ks for i in range(50))
    return {"only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


def compute(models: list[str]) -> dict:
    out = {"models": models, "tables": {}, "paired": {}}
    for m in models:
        for gname, group in (("held", HELD), ("train", TRAIN)):
            for p in PERTURBS:
                a = aggregate(m, p, group)
                if a is not None:
                    out["tables"][f"{m}|{gname}|{p}"] = a
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for gname, group in (("held", HELD), ("train", TRAIN)):
                for p in PERTURBS:
                    r = paired(a, b, p, group)
                    if r is not None:
                        out["paired"][f"{a}|{b}|{gname}|{p}"] = r
    return out


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "—"


def markdown(res: dict) -> str:
    L = ["# Layout perturbations: all models", "", "Generated by `python -m relayout.report`; every number from the "
         "per-trial result files (see the module docstring).", ""]
    for gname, title in (("held", "Held-out tasks S1 S2 O1 O2 (swap: O1+O2 only)"), ("train", "Training tasks TO1 TO2")):
        L += [f"## {title}", "", "| model | none | shift5 | shift10 | swap | none (O1+O2) | lost to the old place at shift10 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for m in res["models"]:
            T = {p: res["tables"].get(f"{m}|{gname}|{p}") for p in PERTURBS}
            if T["none"] is None:
                continue
            row = [LABEL.get(m, m)]
            for p in PERTURBS:
                t = T[p]
                row.append("—" if t is None else f"{t['success']}/{t['n']} = {100 * t['rate']:.1f}%")
            ob = [k for k in (["O1", "O2"] if gname == "held" else ["TO1", "TO2"])]
            base_o = sum(T["none"]["per_task"].get(k, 0) for k in ob)
            row.append(f"{base_o}/{50 * len(ob)}")
            s10 = T["shift10"]
            row.append("—" if s10 is None else f"{s10['lost_old']}/{s10['none_success']} ({100 * s10['lost_old'] / max(1, s10['none_success']):.0f}%)")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        L += ["| model | perturbation | per task | first close nearer old / new | vs none (only none / only perturbed, p) |",
              "| --- | --- | --- | --- | --- |"]
        for m in res["models"]:
            for p in PERTURBS[1:]:
                t = res["tables"].get(f"{m}|{gname}|{p}")
                if t is None:
                    continue
                fc = t["first_close"]
                v = t["vs_none"]
                L.append(f"| {LABEL.get(m, m)} | {p} | {', '.join(f'{k} {s}' for k, s in t['per_task'].items())} | "
                         f"{fc.get('old', 0)} / {fc.get('new', 0)} | {v['only_none']} / {v['only_perturbed']}, p = {v['p']:.2g} |")
        L.append("")
    if res["paired"]:
        L += ["## Paired comparisons between models (McNemar over task x init state)", "",
              "| A | B | tasks | perturbation | only A / only B | p |", "| --- | --- | --- | --- | --- | --- |"]
        for key, r in res["paired"].items():
            a, b, g, p = key.split("|")
            L.append(f"| {LABEL.get(a, a)} | {LABEL.get(b, b)} | {g} | {p} | {r['only_a']} / {r['only_b']} | {r['p']:.2g} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--md", default=None)
    args = p.parse_args()
    res = compute(args.models.split(","))
    slim = json.loads(json.dumps(res, default=str))
    pathlib.Path(args.out).write_text(json.dumps(slim, indent=1))
    if args.md:
        pathlib.Path(args.md).write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
