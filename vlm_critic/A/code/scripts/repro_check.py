"""Reproduction check of the new rollouts (vlm_critic/GOAL.md 3.2): the 48 held-out cells of pi0_check (GOAL.md 1.3) and
the 8 gate cells (b32, b36 step 29999 true, libero_spatial 4 / 6, libero_object 4 / 9), trial by trial: success and
steps of our task_XX.json against the existing result (pi0_check/B/outputs/eval/<model>/<step>/<instr>/<suite>/, b0 step
29999 true: relayout/outputs/eval/b0h/none/<suite>/). Also counts the failures with another object in the target region
at the end (.layout.json goal_predicates at_end of the non-target objects), old and new.

  python scripts/repro_check.py [--out outputs/m2/repro_check.json]
Stop rule (GOAL.md 9): more than 24 mismatching trials of 2,400, or a cell off by 2 or more, without a known cause.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import cells as C  # noqa: E402

from vc import paths as P  # noqa: E402
from vc import sources as S  # noqa: E402


def ref_dir(model, step, instr, suite) -> str:
    if model == "b0" and step == 29999 and instr == "true":
        return f"{P.RL_B0H}/{suite}"
    return f"{P.PB_EVAL}/{model}/{step}/{instr}/{suite}"


def target_of(layout: dict, trial: dict) -> str | None:
    """The object the task's goal moves: the trial's 'target' (layout spec) or the object of the task's goal predicate."""
    if trial.get("target"):
        return trial["target"]
    return None


def wrong_flag(layout_trial: dict, target: str) -> bool | None:
    g = layout_trial.get("goal_predicates") or {}
    if not g or target not in g:
        return None
    return any(v["at_end"] for k, v in g.items() if k != target)


def task_target(suite: str, tid: int) -> str | None:
    from vc import labels as L
    from vc import tasks as T

    lab = L.task_labels(suite, T.task_name(suite, tid))
    moved = [s[1] for s in lab["goal_predicates"] if s[0] in ("in", "on")]
    return moved[0] if len(moved) == 1 else None


def compare_cell(cell: str) -> dict:
    model, step, instr, suite, tid = cell.split(":")
    step, tid = int(step), int(tid)
    new_dir = S.rollout_cell_dir(model, step, instr, suite)
    newp, refp = f"{new_dir}/task_{tid:02d}.json", f"{ref_dir(model, step, instr, suite)}/task_{tid:02d}.json"
    out = {"cell": cell, "new": newp, "ref": refp}
    if not os.path.exists(newp):
        out["status"] = "missing"
        return out
    new, ref = json.load(open(newp)), json.load(open(refp))
    nl = json.load(open(newp.replace(".json", ".layout.json")))
    rl = json.load(open(refp.replace(".json", ".layout.json")))
    tgt = task_target(suite, tid)
    diffs = []
    for a, b in zip(new["trials"], ref["trials"]):
        assert a["init_state"] == b["init_state"]
        if a["success"] != b["success"] or a["steps"] != b["steps"]:
            diffs.append({"init_state": a["init_state"], "new": [a["success"], a["steps"]], "ref": [b["success"], b["steps"]]})
    wrong_new = [wrong_flag(t, tgt) for t in nl["trials"]]
    wrong_ref = [wrong_flag(t, tgt) for t in rl["trials"]]
    out.update(status="ok", num_trials=[new["num_trials"], ref["num_trials"]],
               num_success=[new["num_success"], ref["num_success"]],
               success_diff=new["num_success"] - ref["num_success"], trial_diffs=diffs, n_diff=len(diffs),
               prompt_same=new["prompt"] == ref["prompt"],
               wrong_object_failures=[sum(1 for w, t in zip(wrong_new, new["trials"]) if w and not t["success"]),
                                      sum(1 for w, t in zip(wrong_ref, ref["trials"]) if w and not t["success"])],
               failures=[new["num_trials"] - new["num_success"], ref["num_trials"] - ref["num_success"]],
               model_code=[nl.get("model_code_version"), rl.get("model_code_version")],
               host=[nl.get("host"), rl.get("host")])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{P.OUTPUTS}/m2/repro_check.json")
    args = ap.parse_args()
    ls = C.lists()
    res = {"test": [compare_cell(c) for c in ls["test"]], "gate": [compare_cell(c) for c in ls["gate"]]}
    summ = {}
    for k, rows in res.items():
        ok = [r for r in rows if r["status"] == "ok"]
        summ[k] = {"cells": len(rows), "compared": len(ok), "trials": sum(r["num_trials"][0] for r in ok),
                   "mismatching_trials": sum(r["n_diff"] for r in ok),
                   "cells_with_mismatch": sum(1 for r in ok if r["n_diff"]),
                   "max_cell_success_diff": max((abs(r["success_diff"]) for r in ok), default=0),
                   "success_new": sum(r["num_success"][0] for r in ok), "success_ref": sum(r["num_success"][1] for r in ok),
                   "wrong_object_failures_new": sum(r["wrong_object_failures"][0] for r in ok),
                   "wrong_object_failures_ref": sum(r["wrong_object_failures"][1] for r in ok),
                   "failures_new": sum(r["failures"][0] for r in ok), "failures_ref": sum(r["failures"][1] for r in ok)}
    t = summ["test"]
    res["summary"] = summ
    res["stop_rule"] = {"more_than_24_trials": t["mismatching_trials"] > 24,
                        "cell_off_by_2_or_more": t["max_cell_success_diff"] >= 2}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"summary": summ, "stop_rule": res["stop_rule"]}, indent=1))
    for k in ("test", "gate"):
        for r in res[k]:
            if r["status"] == "ok" and r["n_diff"]:
                print("mismatch", r["cell"], r["num_success"], r["trial_diffs"][:5])


if __name__ == "__main__":
    main()
