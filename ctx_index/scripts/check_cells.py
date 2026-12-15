"""Milestone check of evaluation cells (GOAL.md section 8, M2-M4): every cell has task_XX.json and task_XX.layout.json,
50 trials, init states 0-49, seed 7, replan 5, the code version (layout_eval and model code), the demonstration's
LeRobot episode, the index and the alignment signal (ctxindex results), and the per-inference alignment records.

  python scripts/check_cells.py --cells "$(python3 scripts/cells.py g22 ci_l ci_gl) $(python3 scripts/cells.py r ci_l ci_gl)" \
      --out outputs/m2/cells_check.json
"""

import argparse
import collections
import json
import pathlib

CI = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ctx_index")
A8 = {("libero_spatial", 3): 1278, ("libero_spatial", 8): 1280, ("libero_object", 7): 814, ("libero_object", 5): 821,
      ("libero_object", 9): 807, ("libero_object", 4): 808}


def check(model, perturb, suite, tid, out_root):
    d = out_root / model / perturb / suite
    f, lf = d / f"task_{int(tid):02d}.json", d / f"task_{int(tid):02d}.layout.json"
    if not (f.exists() and lf.exists()):
        return {"ok": False, "problem": "missing"}
    r, lay = json.loads(f.read_text()), json.loads(lf.read_text())
    a = r["args"]
    probs = []
    if r["num_trials"] != 50 or [t["init_state"] for t in r["trials"]] != list(range(50)):
        probs.append("trials")
    if a["seed"] != 7 or a["replan_steps"] != 5 or a["init_offset"] != 0 or a["exclude"] != "":
        probs.append("args")
    if a.get("perturb") != perturb or a.get("layout_eval") != "layout_m1" or lay.get("layout_eval") != "layout_m1":
        probs.append("layout_eval")
    demo = r.get("demo") or {}
    if demo.get("lerobot_episode") != A8[(suite, int(tid))]:
        probs.append("demo episode")
    if a["policy"] == "ctxindex":
        if demo.get("index") is None or demo.get("align") != a.get("align"):
            probs.append("index/align")
        if not all(t.get("retrieval") and "j" in t["retrieval"][0] for t in r["trials"]):
            probs.append("retrieval records")
    if r.get("code_version") != "ci_m1" or lay.get("model_code_version") != "ci_m1":
        probs.append(f"code {r.get('code_version')} / {lay.get('model_code_version')}")
    return {"ok": not probs, "problems": probs, "success": r["num_success"], "index": demo.get("index"),
            "align": a.get("align"), "demo_episode": demo.get("lerobot_episode"), "code": r.get("code_version"),
            "policy": a["policy"], "parts": demo.get("parts")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", required=True)
    p.add_argument("--out_root", default=str(CI / "outputs" / "eval"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res = {}
    for c in args.cells.split():
        m, pt, s, t = c.split(":")
        res[c] = check(m, pt, s, t, pathlib.Path(args.out_root))
    bad = {c: v for c, v in res.items() if not v["ok"]}
    summary = {"cells": len(res), "ok": len(res) - len(bad), "bad": bad,
               "per_model": dict(collections.Counter(c.split(":")[0] for c in res))}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "cells": res}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
