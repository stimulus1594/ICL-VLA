"""Protocol re-check (GOAL_C.md 3.5; copied from pi0_check/B/scripts/recheck.py, f091566, with the pi0_check/C paths):
B0 step 29999 S2 and O2 run again with pi0_check/C (scripts/eval_cell.sh b0h_recheck)
compared trial by trial with relayout's b0h cells (relayout/outputs/eval/b0h/none/<suite>/task_XX.json and .layout.json):
success, steps and the first gripper close (step, nearest object, eef xyz). Writes outputs/report/protocol_recheck.json.
More than 8 successes apart: stop and ask (GOAL_C.md 7).

  python pi0_check/C/scripts/recheck.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

PCC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/C")
RL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout")
CELLS = {"S2": ("libero_spatial", 8), "O2": ("libero_object", 5)}


def load(root: pathlib.Path, suite: str, tid: int):
    r = json.loads((root / suite / f"task_{tid:02d}.json").read_text())
    lay = json.loads((root / suite / f"task_{tid:02d}.layout.json").read_text())
    return r, {t["init_state"]: t for t in lay["trials"]}


def main() -> None:
    out = {"reference": str(RL / "outputs/eval/b0h/none"), "rerun": str(PCC / "outputs/eval/b0h_recheck/29999/true"),
           "cells": {}}
    for key, (suite, tid) in CELLS.items():
        ref, ref_l = load(RL / "outputs/eval/b0h/none", suite, tid)
        new, new_l = load(PCC / "outputs/eval/b0h_recheck/29999/true", suite, tid)
        rt = {t["init_state"]: t for t in ref["trials"]}
        nt = {t["init_state"]: t for t in new["trials"]}
        assert sorted(rt) == sorted(nt) == list(range(50))
        rows = []
        for i in range(50):
            a, b = rt[i], nt[i]
            fa, fb = ref_l[i]["first_close"], new_l[i]["first_close"]
            rows.append({
                "init_state": i, "success": [a["success"], b["success"]], "steps": [a["steps"], b["steps"]],
                "first_close_step": [fa and fa["step"], fb and fb["step"]],
                "first_close_nearest": [fa and fa["nearest_object_now"], fb and fb["nearest_object_now"]],
                "first_close_eef_dist_m": None if not (fa and fb) else
                round(float(np.linalg.norm(np.subtract(fa["eef_xyz"], fb["eef_xyz"]))), 5),
                "identical": a["success"] == b["success"] and a["steps"] == b["steps"]
                and (fa and fa["step"]) == (fb and fb["step"]) and (fa and fa["eef_xyz"]) == (fb and fb["eef_xyz"]),
            })
        n_ref, n_new = sum(a["success"] for a in rt.values()), sum(b["success"] for b in nt.values())
        out["cells"][key] = {
            "suite": suite, "task_id": tid, "successes": [n_ref, n_new], "difference": n_new - n_ref,
            "within_8": abs(n_new - n_ref) <= 8,
            "same_success": sum(r["success"][0] == r["success"][1] for r in rows),
            "same_steps": sum(r["steps"][0] == r["steps"][1] for r in rows),
            "same_first_close_step": sum(r["first_close_step"][0] == r["first_close_step"][1] for r in rows),
            "same_first_close_nearest": sum(r["first_close_nearest"][0] == r["first_close_nearest"][1] for r in rows),
            "identical_trials": sum(r["identical"] for r in rows),
            "reference_args": {k: ref["args"].get(k) for k in ("config", "checkpoint", "seed", "replan_steps", "num_trials",
                                                              "init_offset", "perturb", "layout_eval")},
            "rerun_args": {k: new["args"].get(k) for k in ("config", "checkpoint", "seed", "replan_steps", "num_trials",
                                                          "init_offset", "perturb", "layout_eval", "instruction")},
            "reference_host": ref_l[0] and json.loads((RL / "outputs/eval/b0h/none" / suite / f"task_{tid:02d}.layout.json").read_text()).get("host"),
            "rerun_host": json.loads((PCC / "outputs/eval/b0h_recheck/29999/true" / suite / f"task_{tid:02d}.layout.json").read_text()).get("host"),
            "reference_code": json.loads((RL / "outputs/eval/b0h/none" / suite / f"task_{tid:02d}.layout.json").read_text()).get("model_code_version"),
            "rerun_code": json.loads((PCC / "outputs/eval/b0h_recheck/29999/true" / suite / f"task_{tid:02d}.layout.json").read_text()).get("model_code_version"),
            "trials": rows,
        }
    out["pass"] = all(c["within_8"] for c in out["cells"].values())
    (PCC / "outputs/report").mkdir(parents=True, exist_ok=True)
    (PCC / "outputs/report/protocol_recheck.json").write_text(json.dumps(out, indent=1))
    for k, c in out["cells"].items():
        print(k, {kk: v for kk, v in c.items() if kk not in ("trials",)})
    print("pass:", out["pass"])


if __name__ == "__main__":
    main()
