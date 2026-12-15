"""Checks of GOAL_C.md 3.5 for the result files of pi0_check C (outputs/eval/<model>/<step>/<instr>/<suite>/task_XX.json and
.layout.json); copied from pi0_check/B/scripts/check_cells.py (f091566) with the pi0_check/C paths and models: 50 trials
with init states 0-49, seed 7, replan 5, perturbation none, layout_eval layout_m1; the model's config and checkpoint
(model, step); the instruction condition, the prompt and the prompts the model actually tokenized; the texture colour
fix (texture colour-space histogram equal to relayout's b0h cell of the same suite); a clean code version of
pi0_check/C/code on branch pi0_check_c that contains the pc_b0_32 config (8e0ce34; for the B0 re-check: --instruction,
6934a19). Writes outputs/report/cells_check_<name>.json.

  python scripts/check_cells.py recheck | b0_32 | m3
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cells as _cells  # noqa: E402

PCC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/C")
CF = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
RL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout")
BUTTER = "pick up the butter and place it in the basket"
BRANCH = "pi0_check_c"
# --instruction (6934a19) for the B0 re-check (its b0 path is ce84a63's); the pc_b0_32 config (8e0ce34) for B0-32
BASE_COMMIT = {"b0h_recheck": "6934a19", "b0_32": "8e0ce34"}
MODELS = {"b0h_recheck": ("b0", CF / "outputs/checkpoints/b0/run"),
          "b0_32": ("pc_b0_32", PCC / "outputs/checkpoints/pc_b0_32/run")}


def colour_ref(suite: str) -> dict:
    tid = {"libero_object": 5, "libero_spatial": 8}[suite]
    return json.loads((RL / f"outputs/eval/b0h/none/{suite}/task_{tid:02d}.layout.json").read_text())["texture_colorspace"]


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(PCC / "code"), *args], capture_output=True, text=True)


def version_commit(v: str) -> str | None:
    """The commit of a `git describe --tags --always --dirty` string of pi0_check/C/code (None if dirty or unknown)."""
    if v.endswith("-dirty") or v == "unknown":
        return None
    r = git("rev-parse", "--verify", "--quiet", v.split("-g")[-1] + "^{commit}")
    return r.stdout.strip() or None


def version_ok(v: str, model: str) -> bool:
    c = version_commit(v)
    return c is not None and git("merge-base", "--is-ancestor", BASE_COMMIT[model], c).returncode == 0 \
        and git("merge-base", "--is-ancestor", c, BRANCH).returncode == 0


def check(c: str) -> dict:
    model, step, instr, suite, tid = c.split(":")
    tid = int(tid)
    d = PCC / "outputs/eval" / model / step / instr / suite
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
               code_commit=version_commit(lay["model_code_version"]), host=lay.get("host"), prompt=ins.get("prompt"),
               model_prompt_calls=sum((ins.get("model_prompts") or {}).values()), checkpoint=a["checkpoint"])
    return out


def main() -> None:
    name = sys.argv[1]
    ls = _cells.lists()
    ls["m3"] = ls["b0_32"]
    res = [check(c) for c in ls[name]]
    summary = {"name": name, "cells": len(res), "ok": sum(r["ok"] for r in res), "all_ok": all(r["ok"] for r in res),
               "results": res}
    (PCC / "outputs/report").mkdir(parents=True, exist_ok=True)
    (PCC / f"outputs/report/cells_check_{name}.json").write_text(json.dumps(summary, indent=1))
    for r in res:
        bad = [k for k, v in (r.get("checks") or {}).items() if not v]
        print(f"{r['cell']:40s} {'ok' if r['ok'] else 'FAIL'} {r.get('successes')} {r.get('code')} {bad if bad else ''}")
    print(f"{summary['ok']}/{summary['cells']} ok")


if __name__ == "__main__":
    main()
