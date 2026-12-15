"""Trial-by-trial comparison of two sets of result files (GOAL.md section 8, gates G1 / G2): for every task, the success
and the step count of each trial (init state) must be equal.

  python scripts/compare_cells.py --a outputs/eval/g1_cf_a2/none --b $LT/outputs/eval/cf_a2/none --out outputs/m1/gate_g1.json
"""

import argparse
import json
import pathlib

TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5),
         "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}


def load(root: pathlib.Path, suite: str, tid: int):
    f = root / suite / f"task_{tid:02d}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return {t["init_state"]: (bool(t["success"]), int(t["steps"])) for t in r["trials"]}, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--tasks", default="S1,S2,O1,O2")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    a, b = pathlib.Path(args.a), pathlib.Path(args.b)
    res = {"a": str(a), "b": str(b), "tasks": {}, "identical": True}
    for k in args.tasks.split(","):
        suite, tid = TASKS[k]
        ra, rb = load(a, suite, tid), load(b, suite, tid)
        if ra is None or rb is None:
            res["tasks"][k] = {"missing": [str(x) for x, r in ((a, ra), (b, rb)) if r is None]}
            res["identical"] = False
            continue
        (ta, fa), (tb, fb) = ra, rb
        diff = [i for i in sorted(set(ta) | set(tb)) if ta.get(i) != tb.get(i)]
        res["tasks"][k] = {"trials": len(ta), "success_a": sum(v[0] for v in ta.values()),
                           "success_b": sum(v[0] for v in tb.values()), "different_trials": diff,
                           "differences": {i: [ta.get(i), tb.get(i)] for i in diff},
                           "args_a": {x: fa["args"].get(x) for x in ("seed", "replan_steps", "num_trials", "init_offset", "perturb", "layout_eval")},
                           "code_a": fa.get("code_version"), "demo_a": fa.get("demo")}
        res["identical"] &= not diff and len(ta) == len(tb) == 50
    res["success_a"] = sum(v.get("success_a", 0) for v in res["tasks"].values())
    res["success_b"] = sum(v.get("success_b", 0) for v in res["tasks"].values())
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if k != "tasks" else {t: {kk: vv for kk, vv in x.items() if kk not in ("demo_a",)} for t, x in v.items()})
                      for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
