"""Tables of R8, the replay test on the LIBERO-90 living-room tasks (relayout.l90), with relayout.report's definitions.

Results: relayout/outputs/eval_l90/<model>/<perturb>/libero_90/task_XX{,.layout}.json (scripts/eval_cell.sh with SUITE
libero_90; N trials per cell from init state 0). Definitions as in relayout.report: first close nearer the target's old
(unperturbed settled) or new place; lost to the old place = succeeds unperturbed, fails perturbed with the first close
nearer the old place; paired two-sided exact McNemar over (task, init state). Also: which object is nearest the
end-effector at the first close (target / swap partner / other) and which objects are lifted.

  python -m relayout.report_l90 --models replay_open,cf_a2,rl_cpl,rl_dec --out $RL/outputs/report/l90_tables.json \
      --md $RL/outputs/report/L90.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib

from relayout.report import LABEL, mcnemar_exact, where, wilson

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
ROOT = pathlib.Path(os.environ.get("L90_ROOT", str(ZW / "relayout" / "outputs" / "eval_l90")))
TASKS = [46, 47, 48, 49, 50, 52, 53, 54]
SCENE = {46: 1, 47: 1, 48: 1, 49: 1, 50: 2, 52: 2, 53: 2, 54: 2}
SUITE, KEY = "libero_90", "L{}"


def configure(suite: str) -> None:
    """libero_90 (R8, default) or libero_novel (R9: relayout.novel; scene 1 = O1's, scene 2 = O2's)."""
    global ROOT, TASKS, SCENE, SUITE, KEY
    if suite == "libero_novel":
        ROOT = pathlib.Path(os.environ.get("NOVEL_ROOT", str(ZW / "relayout" / "outputs" / "eval_novel")))
        TASKS, SCENE, SUITE, KEY = [1, 2, 3], {1: 1, 2: 2, 3: 2}, "libero_novel", "N{}"
PERTURBS = ["none", "shift5", "shift10", "swap"]
LABEL_L90 = {**LABEL, "b0": "B0 (instruction only)", "cf_a2": "CF*", "cf_a2_demo_siglip": "CF*+DS",
             "b1n": "B1 (B0 fine-tuned on the demonstration)", "b1l": "B1 (B0 fine-tuned on the demonstration)"}


def paths(model: str, perturb: str, tid: int):
    d = ROOT / model / perturb / SUITE
    return d / f"task_{tid:02d}.json", d / f"task_{tid:02d}.layout.json"


def cell(model: str, perturb: str, tid: int) -> dict | None:
    rp, lp = paths(model, perturb, tid)
    if not (rp.exists() and lp.exists()):
        return None
    r, lay = json.loads(rp.read_text()), json.loads(lp.read_text())
    assert r["args"]["perturb"] == perturb, (model, perturb, tid)
    n = r["num_trials"]
    assert [t["init_state"] for t in r["trials"]] == list(range(n)), (model, perturb, tid)
    succ = {t["init_state"]: bool(t["success"]) for t in r["trials"]}
    lt = {t["init_state"]: t for t in lay["trials"]}
    spec = lay["spec"]
    w, grasp = {}, {}
    for i, t in lt.items():
        w[i] = where(t)
        fc = t["first_close"]
        near = None if fc is None else fc["nearest_object_now"]
        grasp[i] = ("none" if near is None else "target" if near == spec["target"] else
                    "partner" if near == spec.get("swap") and perturb == "swap" else "other")
    return {"success": sum(succ.values()), "n": n, "succ": succ, "where": w, "grasp": grasp,
            "condition_met": sum(bool(t.get("condition_met")) for t in lt.values()) if perturb != "none" else None,
            "first_close": dict(collections.Counter(w.values())), "grasp_counts": dict(collections.Counter(grasp.values())),
            "partner_in_basket": sum(bool(t.get("swap_partner_in_basket")) for t in lt.values()) if perturb == "swap" else None}


def aggregate(model: str, perturb: str, tasks=None) -> dict | None:
    tasks = TASKS if tasks is None else tasks
    cs = {t: cell(model, perturb, t) for t in tasks}
    if any(v is None for v in cs.values()):
        return None
    k = sum(c["success"] for c in cs.values())
    n = sum(c["n"] for c in cs.values())
    out = {"success": k, "n": n, "rate": k / n, "wilson": list(wilson(k, n)),
           "per_task": {KEY.format(t): c["success"] for t, c in cs.items()},
           "first_close": dict(sum((collections.Counter(c["first_close"]) for c in cs.values()), collections.Counter())),
           "grasp": dict(sum((collections.Counter(c["grasp_counts"]) for c in cs.values()), collections.Counter()))}
    if perturb != "none":
        base = {t: cell(model, "none", t) for t in tasks}
        if all(b is not None and b["n"] == cs[t]["n"] for t, b in base.items()):
            idx = [(t, i) for t in tasks for i in range(cs[t]["n"])]
            n10 = sum(base[t]["succ"][i] and not cs[t]["succ"][i] for t, i in idx)
            n01 = sum(not base[t]["succ"][i] and cs[t]["succ"][i] for t, i in idx)
            out.update(vs_none={"only_none": n10, "only_perturbed": n01, "p": mcnemar_exact(n10, n01)},
                       none_success=sum(base[t]["succ"][i] for t, i in idx),
                       kept=sum(base[t]["succ"][i] and cs[t]["succ"][i] for t, i in idx),
                       lost_old=sum(base[t]["succ"][i] and not cs[t]["succ"][i] and cs[t]["where"][i] == "old"
                                    for t, i in idx))
        out["condition_met"] = sum(c["condition_met"] for c in cs.values())
        if perturb == "swap":
            out["partner_in_basket"] = sum(c["partner_in_basket"] for c in cs.values())
    return out


def paired(a: str, b: str, perturb: str, tasks=None) -> dict | None:
    tasks = TASKS if tasks is None else tasks
    ca = {t: cell(a, perturb, t) for t in tasks}
    cb = {t: cell(b, perturb, t) for t in tasks}
    if any(v is None for v in list(ca.values()) + list(cb.values())):
        return None
    if any(ca[t]["n"] != cb[t]["n"] for t in tasks):
        return None
    idx = [(t, i) for t in tasks for i in range(ca[t]["n"])]
    n10 = sum(ca[t]["succ"][i] and not cb[t]["succ"][i] for t, i in idx)
    n01 = sum(not ca[t]["succ"][i] and cb[t]["succ"][i] for t, i in idx)
    return {"only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


def compute(models: list[str]) -> dict:
    out = {"models": models, "tasks": TASKS, "suite": SUITE, "tables": {}, "paired": {}}
    for m in models:
        for p in PERTURBS:
            a = aggregate(m, p)
            if a is not None:
                out["tables"][f"{m}|all|{p}"] = a
            for sc in (1, 2):
                a = aggregate(m, p, [t for t in TASKS if SCENE[t] == sc])
                if a is not None:
                    out["tables"][f"{m}|scene{sc}|{p}"] = a
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for p in PERTURBS:
                r = paired(a, b, p)
                if r is not None:
                    out["paired"][f"{a}|{b}|all|{p}"] = r
    return out


def markdown(res: dict) -> str:
    if SUITE == "libero_novel":
        head = ["# R9: held-out Object scenes with a target no model has seen", "",
                "Generated by `python -m relayout.report_l90 --suite libero_novel` from `outputs/eval_novel`. N1: O1's scene, "
                "new salad dressing; N2: O2's scene, macaroni and cheese; N3: O2's scene, popcorn (relayout.novel).", ""]
    else:
        head = ["# R8: LIBERO-90 living-room tasks under layout perturbations", "",
                "Generated by `python -m relayout.report_l90` from `outputs/eval_l90`. Tasks: LIBERO-90 "
                + ", ".join(str(t) for t in TASKS) + " (scene 1: 46-49, scene 2: 50-54).", ""]
    L = head + [
         "| model | none | shift5 | shift10 | swap | lost to the old place at shift10 | first grasp at the swap partner |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in res["models"]:
        T = {p: res["tables"].get(f"{m}|all|{p}") for p in PERTURBS}
        if T["none"] is None:
            continue
        row = [LABEL_L90.get(m, m)]
        for p in PERTURBS:
            t = T[p]
            row.append("—" if t is None else f"{t['success']}/{t['n']} = {100 * t['rate']:.1f}%")
        s10 = T["shift10"]
        row.append("—" if s10 is None or "lost_old" not in s10 else
                   f"{s10['lost_old']}/{s10['none_success']} ({100 * s10['lost_old'] / max(1, s10['none_success']):.0f}%)")
        sw = T["swap"]
        row.append("—" if sw is None else f"{sw['grasp'].get('partner', 0)}/{sw['n']}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "| model | perturbation | per task | first close nearer old / new | condition met | vs none (only none / only perturbed, p) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for m in res["models"]:
        for p in PERTURBS:
            t = res["tables"].get(f"{m}|all|{p}")
            if t is None:
                continue
            fc = t["first_close"]
            v = t.get("vs_none")
            L.append(f"| {LABEL_L90.get(m, m)} | {p} | {', '.join(f'{k} {s}' for k, s in t['per_task'].items())} | "
                     f"{fc.get('old', 0)} / {fc.get('new', 0)} | {t.get('condition_met', '—')} | "
                     + ("—" if v is None else f"{v['only_none']} / {v['only_perturbed']}, p = {v['p']:.2g}") + " |")
    if res["paired"]:
        L += ["", "| A | B | perturbation | only A / only B | p |", "| --- | --- | --- | --- | --- |"]
        for key, r in res["paired"].items():
            a, b, _, p = key.split("|")
            L.append(f"| {LABEL_L90.get(a, a)} | {LABEL_L90.get(b, b)} | {p} | {r['only_a']} / {r['only_b']} | {r['p']:.2g} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--md", default=None)
    p.add_argument("--suite", choices=["libero_90", "libero_novel"], default="libero_90")
    args = p.parse_args()
    configure(args.suite)
    res = compute(args.models.split(","))
    res["suite"] = args.suite
    pathlib.Path(args.out).write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1))
    md = markdown(res)
    if args.md:
        pathlib.Path(args.md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
