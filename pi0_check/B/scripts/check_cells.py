"""Checks of GOAL.md 5 for the result files of pi0_check B (outputs/eval/<model>/<step>/<instr>/<suite>/task_XX.json and
.layout.json): 50 trials with init states 0-49, seed 7, replan 5, perturbation none, layout_eval layout_m1; the model's
config and checkpoint (model, step); the instruction condition, the prompt and the prompts the model actually tokenized;
the texture colour fix (texture colour-space histogram equal to relayout's b0h cell of the same suite); a clean code
version of pi0_check/B/code that contains --instruction (6934a19 or a descendant) for B0, and the pi0 path (c000691 or
a descendant) for B36 / B32. Writes outputs/report/cells_check_<name>.json.

  python scripts/check_cells.py b0_small | recheck | b36 | b32 | m3
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cells as _cells  # noqa: E402

PB = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/B")
CF = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
RL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout")
BUTTER = "pick up the butter and place it in the basket"
# --instruction (6934a19) for B0 (its b0 path is ce84a63's); the pi0 path (c000691, b0 path bitwise ce84a63's) for B36 / B32
BASE_COMMIT = {"b0": "6934a19", "b0h_recheck": "6934a19", "b36": "c000691", "b32": "c000691"}
MODELS = {"b0": ("b0", CF / "outputs/checkpoints/b0/run"), "b0h_recheck": ("b0", CF / "outputs/checkpoints/b0/run"),
          "b36": ("pc_b36", PB / "outputs/checkpoints/pc_b36/run"), "b32": ("pc_b32", PB / "outputs/checkpoints/pc_b32/run")}


def colour_ref(suite: str) -> dict:
    tid = {"libero_object": 5, "libero_spatial": 8}[suite]
    return json.loads((RL / f"outputs/eval/b0h/none/{suite}/task_{tid:02d}.layout.json").read_text())["texture_colorspace"]


def version_ok(v: str, model: str) -> bool:
    if v.endswith("-dirty") or v == "unknown":
        return False
    r = subprocess.run(["git", "-C", str(PB / "code"), "merge-base", "--is-ancestor", BASE_COMMIT[model], v.split("-g")[-1]],
                       capture_output=True)
    return r.returncode == 0


def check(c: str) -> dict:
    model, step, instr, suite, tid = c.split(":")
    tid = int(tid)
    d = PB / "outputs/eval" / model / step / instr / suite
    f, fl = d / f"task_{tid:02d}.json", d / f"task_{tid:02d}.layout.json"
    out = {"cell": c, "file": str(f), "exists": f.exists() and fl.exists()}
    if not out["exists"]:
        out["ok"] = False
        return out
    r, lay = json.loads(f.read_text()), json.loads(fl.read_text())
    a = r["args"]
    cfg, ck = MODELS[model]
    expect_prompt = {"true": r["prompt"], "butter": BUTTER, "empty": ""}[instr]
    ins = r.get("instruction") or {}
    checks = {
        "num_trials_50": r["num_trials"] == 50 and len(r["trials"]) == 50 and a["num_trials"] == 50,
        "init_states_0_49": [t["init_state"] for t in r["trials"]] == list(range(50)) and a["init_offset"] == 0,
        "seed_7": a["seed"] == 7, "replan_5": a["replan_steps"] == 5, "perturb_none": a.get("perturb") == "none",
        "layout_eval_m1": a.get("layout_eval") == "layout_m1" and lay["layout_eval"] == "layout_m1",
        "suite_task": r["suite"] == suite and r["task_id"] == tid and a["suite"] == suite,
        "config": a["config"] == cfg and a["policy"] == "contextflow",
        "checkpoint": pathlib.Path(a["checkpoint"]) == ck / step,
        "instruction": a.get("instruction") == instr and ins.get("condition") == instr and ins.get("prompt") == expect_prompt
        and set((ins.get("model_prompts") or {}).keys()) == {expect_prompt} and not a.get("no_prompt"),
        "colour_fix": lay["texture_colorspace"] == colour_ref(suite),
        "layout_trials_50": lay["num_trials"] == 50 and [t["init_state"] for t in lay["trials"]] == list(range(50)),
        "code_version": version_ok(lay["model_code_version"], model),
    }
    out.update(checks=checks, ok=all(checks.values()), successes=r["num_success"], code=lay["model_code_version"],
               host=lay.get("host"), prompt=ins.get("prompt"), model_prompt_calls=sum((ins.get("model_prompts") or {}).values()))
    return out


def main() -> None:
    name = sys.argv[1]
    ls = _cells.lists()
    ls["m3"] = ls["b36"] + ls["b32"]
    res = [check(c) for c in ls[name]]
    summary = {"name": name, "cells": len(res), "ok": sum(r["ok"] for r in res), "all_ok": all(r["ok"] for r in res),
               "results": res}
    (PB / "outputs/report").mkdir(parents=True, exist_ok=True)
    (PB / f"outputs/report/cells_check_{name}.json").write_text(json.dumps(summary, indent=1))
    for r in res:
        bad = [k for k, v in (r.get("checks") or {}).items() if not v]
        print(f"{r['cell']:40s} {'ok' if r['ok'] else 'FAIL'} {r.get('successes')} {r.get('code')} {bad if bad else ''}")
    print(f"{summary['ok']}/{summary['cells']} ok")


if __name__ == "__main__":
    main()
