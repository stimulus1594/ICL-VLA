"""Stage 2 of the episode index (vlm_critic/GOAL.md 3.2, 3.3): append the 16,800 new rollouts to data/episodes.jsonl (the
stage-1 lines stay byte-identical), with their subtask labels from the recorded StepLabeler outputs, and check the grasp
rule on the train role.

  python scripts/build_rollouts.py [--workers 32]
Outputs: data/episodes.jsonl, outputs/m2/grasp_rule_check.json, outputs/m2/rollout_counts.json.
Grasp rule check: on successful train-role rollouts where the moved object has exactly one grasp run, the first-run end
frame and eicl's end frame (the last run that starts before the placement) differ by at most 5 frames in >= 95% (stop
and ask otherwise, GOAL.md 9); rollouts with several runs: the differences are reported.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

import numpy as np

from vc import episodes as E
from vc import labels as L
from vc import paths as P


def grasp_check(rows: list[dict]) -> dict:
    single, multi = [], []
    for r in rows:
        if r["role"] != "train" or not r["success"]:
            continue
        z = np.load(r["path"])
        meta = json.loads(bytes(z["meta_json"]))
        ev_first = L.rollout_events(meta["goal_predicates"], meta["moved_objects"], meta["tracked_implicit"], z["preds"],
                                    z["grasps"], z["aux"], rule="first")
        ev_eicl = L.rollout_events(meta["goal_predicates"], meta["moved_objects"], meta["tracked_implicit"], z["preds"],
                                   z["grasps"], z["aux"], rule="eicl")
        f = {e[1]: e[0] for e in ev_first["events"] if e[2] == "grasp"}
        g = {e[1]: e[0] for e in ev_eicl["events"] if e[2] == "grasp"}
        for name, t in f.items():
            obj = name.split()[1]
            n_runs = len(ev_first["grasps"].get(obj, []))
            rec = {"episode": r["id"], "subtask": name, "first": t, "eicl": g.get(name), "runs": n_runs}
            rec["diff"] = None if rec["eicl"] is None else abs(t - rec["eicl"])
            (single if n_runs == 1 else multi).append(rec)
    ok = [x for x in single if x["diff"] is not None and x["diff"] <= 5]
    md = [x["diff"] for x in multi if x["diff"] is not None]
    return {"single_run_grasps": len(single), "within_5_frames": len(ok),
            "fraction_within_5": len(ok) / max(1, len(single)), "pass": len(ok) / max(1, len(single)) >= 0.95,
            "single_without_eicl_grasp": sum(1 for x in single if x["eicl"] is None),
            "multi_run_grasps": len(multi), "multi_without_eicl_grasp": sum(1 for x in multi if x["eicl"] is None),
            "multi_diff_frames": {"median": float(np.median(md)) if md else None,
                                  "mean": float(np.mean(md)) if md else None,
                                  "p90": float(np.percentile(md, 90)) if md else None,
                                  "within_5": sum(1 for d in md if d <= 5), "n": len(md)},
            "single_failures": [x for x in single if x["diff"] is None or x["diff"] > 5][:50],
            "multi_examples": multi[:20]}


def counts(rows: list[dict]) -> dict:
    c = collections.defaultdict(lambda: {"episodes": 0, "success": 0, "failure": 0, "wrong_object_failures": 0})
    for r in rows:
        for key in (r["role"], f"{r['role']}/{r['held'] or 'train_tasks'}",
                    f"{r['role']}/{r['model']}/{r['step']}/{r['instruction_condition']}"):
            d = c[key]
            d["episodes"] += 1
            d["success"] += int(r["success"])
            d["failure"] += int(not r["success"])
            d["wrong_object_failures"] += int(bool(r["wrong_object"]) and not r["success"])
    return dict(sorted(c.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    with open(P.EPISODES, "rb") as f:
        stage1 = [line for line in f if not line.startswith(b'{"id": "rollout:')]
    prefix_sha = hashlib.sha256(b"".join(stage1)).hexdigest()
    rows = E.rollout_rows(args.workers)
    tmp = P.EPISODES + ".tmp"
    with open(tmp, "wb") as f:
        f.writelines(stage1)
        for r in rows:
            f.write((json.dumps(r) + "\n").encode())
    os.replace(tmp, P.EPISODES)
    os.makedirs(f"{P.OUTPUTS}/m2", exist_ok=True)
    gc = grasp_check(rows)
    with open(f"{P.OUTPUTS}/m2/grasp_rule_check.json", "w") as f:
        json.dump(gc, f, indent=1)
    cn = counts(rows)
    with open(f"{P.OUTPUTS}/m2/rollout_counts.json", "w") as f:
        json.dump({"stage1_lines": len(stage1), "stage1_sha256": prefix_sha, "rollouts": len(rows), "counts": cn}, f,
                  indent=1)
    print(json.dumps({"stage1_lines": len(stage1), "stage1_sha256": prefix_sha, "rollouts": len(rows),
                      "grasp_check": {k: v for k, v in gc.items() if k not in ("single_failures", "multi_examples")},
                      "train": cn.get("train"), "val": cn.get("val"), "test_seen": cn.get("test_seen"),
                      "test_unseen": cn.get("test_unseen")}, indent=1))


if __name__ == "__main__":
    main()
