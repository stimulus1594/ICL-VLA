"""libero_latent checks, numbers and report (GOAL.md sections 4.4, 5, 6).

  python -m latent_report smoke     M1 GPU smoke checks -> outputs/report/smoke_check.json
  python -m latent_report screen    E0.4 screening -> outputs/report/e04_selection.json (the 10 tasks of e04/k4)
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import sys

import numpy as np

import cells as C

ZW = C.ZW
LL = C.LL
REP = LL / "outputs/report"
RELAYOUT_B0 = ZW / "relayout/outputs/eval/b0h/none"  # B0 standard evaluation on the held-out tasks (colour fix)


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def same_trial(a: dict, ref: dict) -> bool:
    return (a["success"], a["steps"], a["num_inferences"]) == (ref["success"], ref["steps"], ref["num_inferences"])


def header_problems(d: dict, n: int, K: int) -> list[str]:
    """Protocol items every result must have."""
    p = []
    if d["num_trials"] != n or d["init_states"] != list(range(n)):
        p.append(f"init states {d['init_states'][:3]}... ({d['num_trials']}) instead of 0..{n - 1}")
    if d["attempts"] != K or any(len(tr["attempts"]) != K for tr in d["trials"]):
        p.append(f"attempts {d['attempts']} instead of {K}")
    if d["env_seed"] != 7 or d["replan_steps"] != 5 or d["num_steps_wait"] != 10:
        p.append("env seed / replan / settle steps")
    if d["config"] != "b0" or d["checkpoint"] != str(C.CHECKPOINT) or d["policy"] != "contextflow":
        p.append(f"model {d['policy']} {d['config']} {d['checkpoint']}")
    # colour fix: every file texture linear (the 2 builtin textures, skybox gradient and flat table, stay "auto", as in
    # layout_test's results), none sRGB
    tc = d["texture_colorspace"]
    if d["render"] != "colorspace_linear" or tc.get("srgb", 0) or not tc.get("linear") or set(tc) - {"linear", "auto"}:
        p.append(f"render {d['render']} {tc}")
    if d["model_code_version"] != "demo_swap_m1":
        p.append(f"model code {d['model_code_version']}")
    if not d["libero_latent_version"] or d["libero_latent_version"].endswith("-dirty"):
        p.append(f"libero_latent version {d['libero_latent_version']}")
    for tr in d["trials"]:
        att = tr["attempts"]
        if len({a["scene"] for a in att}) != 1 or len({a["np_rng_before_reset"] for a in att}) != 1:
            p.append(f"init {tr['init_state']}: attempts start from different scenes")
        if att[0]["policy_seed"] is not None or [a["policy_seed"] for a in att[1:]] != [
                C_seed(d, tr["init_state"], k) for k in range(2, K + 1)]:
            p.append(f"init {tr['init_state']}: policy seeds")
    return p


def C_seed(d: dict, init_state: int, k: int) -> int:
    import multi_attempt as M

    return M.attempt_seed(d["suite"], d["task_id"], init_state, k)


def smoke() -> dict:
    out = {"cells": {}, "ok": True}
    # 1. O2, init states 0-4, K = 2: attempt 1 == relayout's B0 standard evaluation trial by trial; attempt 2 differs
    d = load(C.result_path("smoke/k2/libero_object/5"))
    ref = load(RELAYOUT_B0 / "libero_object/task_05.json")
    rows = []
    for tr in d["trials"]:
        a1, a2 = tr["attempts"]
        r = ref["trials"][tr["init_state"]]
        assert r["init_state"] == tr["init_state"]
        rows.append({"init_state": tr["init_state"], "attempt1": [a1["success"], a1["steps"], a1["num_inferences"]],
                     "standard_eval": [r["success"], r["steps"], r["num_inferences"]], "equal": same_trial(a1, r),
                     "attempt2": [a2["success"], a2["steps"], a2["num_inferences"]],
                     "attempt2_path_differs": a2["eef_path"] != a1["eef_path"],
                     "same_scene": a1["scene"] == a2["scene"]})
    c = {"result": str(C.result_path("smoke/k2/libero_object/5")), "reference": str(RELAYOUT_B0 / "libero_object/task_05.json"),
         "problems": header_problems(d, 5, 2), "trials": rows,
         "attempt1_equals_standard": all(x["equal"] for x in rows),
         "attempt2_not_identical": any(x["attempt2_path_differs"] for x in rows)}
    c["ok"] = not c["problems"] and c["attempt1_equals_standard"] and c["attempt2_not_identical"] and all(
        x["same_scene"] for x in rows)
    out["cells"]["k2_O2"] = c
    # 2. L1 bowl, empty instruction, 2 runs: the selected candidate is recorded
    d = load(C.result_path("smoke/l1_bowl_empty/libero_goal/1"))
    recs = [tr["attempts"][0]["l1"] for tr in d["trials"]]
    c = {"problems": header_problems(d, 2, 1), "prompt": d["prompt"], "judge": d["latent_l1"]["judge"],
         "records": [{k: r[k] for k in ("selected", "goal_first_step", "goal_at_start", "outcome", "hidden")} for r in recs],
         "success": [tr["attempts"][0]["success"] for tr in d["trials"]]}
    c["ok"] = (not c["problems"] and d["prompt"] == "" and c["judge"] == "any" and len(recs) == 2 and all(
        "selected" in r and set(r["goal_first_step"]) == {"stove", "cabinet", "plate"} for r in recs)
        and all((r["selected"] is not None) == s for r, s in zip(recs, c["success"])))
    out["cells"]["l1_bowl_empty"] = c
    # 3. L2 theta 45 and its compensated expert, 1 run each
    for cond in ("l2_t45", "l2_t45c"):
        d = load(C.result_path(f"smoke/{cond}/libero_spatial/6"))
        a = d["trials"][0]["attempts"][0]
        c = {"problems": header_problems(d, 1, 1), "l2": a["l2"], "success": a["success"], "steps": a["steps"],
             "latent_l2": d["latent_l2"]}
        c["ok"] = not c["problems"] and a["l2"]["theta_deg"] == 45.0 and a["l2"]["compensate"] == (cond == "l2_t45c")
        if cond == "l2_t45c":
            c["ok"] &= a["l2"]["max_compensation_error"] is not None and a["l2"]["max_compensation_error"] < 1e-6
        out["cells"][cond] = c
    out["ok"] = all(c["ok"] for c in out["cells"].values())
    write_json("smoke_check.json", out)
    return out


SCREEN_RULE = ("LIBERO-90 tasks 0, 3, ..., 87, init states 0-9, one attempt each; in the band: 2-8 successes of 10 "
               "(20%-80%, both ends included); more than 10 in the band: the 10 closest to 50% (ties: lower task id); "
               "fewer than 10: all of the band plus the tasks outside it closest to 50% (ties: lower task id); "
               "fewer than 5 in the band: stop and ask (GOAL.md section 7)")


def screen() -> dict:
    rows = []
    for t in C.SCREEN_TASKS:
        cell = f"e04_screen/k1/libero_90/{t}"
        d = load(C.result_path(cell))
        s = sum(tr["attempts"][0]["success"] for tr in d["trials"])
        assert s == d["num_success"]
        rows.append({"task_id": t, "task_name": d["task_name"], "language": d["task_language"], "successes": s,
                     "n": d["num_trials"], "rate": s / d["num_trials"], "problems": header_problems(d, 10, 1),
                     "result": str(C.result_path(cell).relative_to(LL))})

    def key(r):
        return abs(r["successes"] - 5), r["task_id"]

    band = [r for r in rows if 2 <= r["successes"] <= 8]
    if len(band) >= 10:
        sel, filled = sorted(band, key=key)[:10], []
    else:
        filled = sorted([r for r in rows if r not in band], key=key)[:10 - len(band)]
        sel = band + filled
    out = {"rule": SCREEN_RULE, "tasks": rows, "in_band": [r["task_id"] for r in band],
           "selected": sorted(r["task_id"] for r in sel), "filled_from_outside_band": [r["task_id"] for r in filled],
           "fewer_than_5_in_band": len(band) < 5, "protocol_problems": {r["task_id"]: r["problems"] for r in rows
                                                                       if r["problems"]}}
    write_json("e04_selection.json", out)
    return out


def main(argv: list[str]) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        if argv[0] == "smoke":
            r = smoke()
        elif argv[0] == "screen":
            r = screen()
        else:
            raise SystemExit(__doc__)
    print(json.dumps(r, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main(sys.argv[1:])
