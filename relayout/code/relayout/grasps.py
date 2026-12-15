"""Which object each policy grasps first: per (model, perturbation, task) cell, the object nearest the end-effector at the
first gripper closure (layout_eval's first_close.nearest_object_now) and how often the target was lifted, from the
task_XX.layout.json files of relayout.report's roots (and outputs/eval_novel, outputs/eval_l90 for libero_novel /
libero_90 tasks).

  python -m relayout.grasps --models rl_dec,rl_app,rl_app_np --tasks O1,O2,S2 --perturbs none,shift10,swap \
      [--out $RL/outputs/report/grasps.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from relayout.report import TASKS, root_of

RL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout")
EXTRA = {**{f"N{i}": ("libero_novel", i) for i in (1, 2, 3)}, **{f"L{t}": ("libero_90", t) for t in (46, 47, 48, 49, 50, 52, 53, 54)},
         "D1": ("libero_novel", 4), "D2": ("libero_novel", 5)}  # D1 / D2: O1's scene with a distractor replaced (relayout.novel)


def layout_file(model: str, perturb: str, key: str) -> pathlib.Path:
    if key in EXTRA:
        suite, tid = EXTRA[key]
        root = RL / "outputs" / ("eval_dsub" if key.startswith("D") else "eval_novel" if suite == "libero_novel" else "eval_l90")
    else:
        suite, tid = TASKS[key]
        root = root_of(model)
    return root / model / perturb / suite / f"task_{tid:02d}.layout.json"


def cell(model: str, perturb: str, key: str) -> dict | None:
    f = layout_file(model, perturb, key)
    if not f.exists():
        return None
    L = json.loads(f.read_text())
    tgt = L["spec"].get("target")
    near = collections.Counter((t["first_close"] or {}).get("nearest_object_now") for t in L["trials"])
    lifted = sum(tgt in (t.get("lifted") or []) for t in L["trials"])
    res = json.loads(f.with_name(f.name.replace(".layout", "")).read_text())
    return {"n": len(L["trials"]), "success": res["num_success"], "target": tgt,
            "first_grasp": dict(near.most_common()), "target_lifted": lifted}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--tasks", default="O1,O2,S1,S2")
    p.add_argument("--perturbs", default="none,shift10,swap")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = {}
    for m in a.models.split(","):
        for k in a.tasks.split(","):
            for pt in a.perturbs.split(","):
                c = cell(m, pt, k)
                if c is None:
                    continue
                out[f"{m}|{k}|{pt}"] = c
                top = ", ".join(f"{o} {n}" for o, n in list(c["first_grasp"].items())[:4])
                print(f"{m:18s} {k:4s} {pt:8s} {c['success']:3d}/{c['n']}  target lifted {c['target_lifted']:3d}  first grasp: {top}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
