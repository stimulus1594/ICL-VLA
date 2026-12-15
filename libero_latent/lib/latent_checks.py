"""libero_latent checks (GOAL.md sections 4.4, 5, 6): smoke, screening selection, protocol and reproduction checks.

  python -m latent_checks smoke     M1 GPU smoke checks -> outputs/report/smoke_check.json
  python -m latent_checks screen    E0.4 screening of all 90 LIBERO-90 tasks (user's decision of 12-03,
                                    GOAL_resume.md section 1) -> outputs/report/e04_selection.json (the 10 tasks of
                                    e04/k4); the 30-task file of 12-02 stays as e04_selection_screen30.json
  python -m latent_checks check     protocol check of every cell of e50, e04_screen, e04 -> outputs/report/checks.json
  python -m latent_checks repro     reproduction checks -> outputs/report/repro.json:
      E0.4 held-out tasks, attempt 1 == relayout's B0 standard evaluation (b0h/none), init state by init state;
      E5.0 L2 theta 0 on TO1 / TO2 == layout_test's B0 evaluation (b0/none, same protocol);
      E5.0 L2 theta 0 on LIBERO-Goal 7 == L1 switch / stove (same env, init states and instruction; the judge's
      predicate is the env's own goal);
      smoke O2 (K = 2, init states 0-4) == E0.4 O2 attempts 1-2 (same seeds, same scenes);
      E0.4 LIBERO-90, attempt 1 of init states 0-9 == the screening of the same task (K = 1, init states 0-9);
      the two E0.4 cells hit by the scene bug: first run (latent_m1, outputs/eval_scene_bug/) against the rerun;
      compensated experts vs theta 0 (same executed actions up to 1e-16): agreement, not required to be identical
  python -m latent_checks scenebug  the scene bug of latent_m1 reproduced on CPU -> outputs/report/scene_bug.json
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
import sys

import numpy as np

import cells as C

ZW = C.ZW
LL = C.LL
REP = LL / "outputs/report"
RELAYOUT_B0 = ZW / "relayout/outputs/eval/b0h/none"  # B0 standard evaluation on the held-out tasks (colour fix)
# maximum policy steps of the protocol (GOAL.md section 1)
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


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
# GOAL_resume.md section 1: the original 30 tasks had 3 in the band, so the user decided (2026-12-03) to select from all
# 90 LIBERO-90 tasks with the same rule; the other 60 were screened with the same protocol (init states 0-9, K = 1)
SCREEN90_RULE = SCREEN_RULE + ". 从 90 个任务里选：原定的 30 个只有 3 个在区间内，用户 12-03 决定"
SCREEN90_TASKS = list(range(90))
SCREEN90_CELLS = [f"e04_screen/k1/libero_90/{t}" for t in SCREEN90_TASKS]
SCREEN30_FILE = "e04_selection_screen30.json"  # the 30-task selection of 12-02 10:03, kept unchanged


def screen_rows(tasks) -> list[dict]:
    rows = []
    for t in tasks:
        cell = f"e04_screen/k1/libero_90/{t}"
        d = load(C.result_path(cell))
        s = sum(tr["attempts"][0]["success"] for tr in d["trials"])
        assert s == d["num_success"]
        rows.append({"task_id": t, "task_name": d["task_name"], "language": d["task_language"], "successes": s,
                     "n": d["num_trials"], "rate": s / d["num_trials"], "problems": header_problems(d, 10, 1),
                     "original_30": t in C.SCREEN_TASKS, "result": str(C.result_path(cell).relative_to(LL))})
    return rows


def select(rows: list[dict]) -> dict:
    """The rule of SCREEN_RULE applied to `rows`."""
    def key(r):
        return abs(r["successes"] - 5), r["task_id"]

    band = [r for r in rows if 2 <= r["successes"] <= 8]
    if len(band) >= 10:
        sel, filled = sorted(band, key=key)[:10], []
    else:
        filled = sorted([r for r in rows if r not in band], key=key)[:10 - len(band)]
        sel = band + filled
    return {"in_band": [r["task_id"] for r in band], "selected": sorted(r["task_id"] for r in sel),
            "filled_from_outside_band": [r["task_id"] for r in filled], "fewer_than_5_in_band": len(band) < 5,
            "band_order": [{"task_id": r["task_id"], "successes": r["successes"], "distance_from_5": abs(
                r["successes"] - 5)} for r in sorted(band, key=key)]}


def screen() -> dict:
    """E0.4 selection from all 90 screened LIBERO-90 tasks (GOAL_resume.md section 1) -> e04_selection.json, the file
    lib/cells.py reads for the e04_l90 cells. The 30-task result is recomputed here for the report only;
    e04_selection_screen30.json (written 12-02 by the same rule on the 30 tasks) is not touched."""
    rows = screen_rows(SCREEN90_TASKS)
    s90 = select(rows)
    s30 = select([r for r in rows if r["original_30"]])
    out = {"rule": SCREEN90_RULE, "tasks": rows, "in_band": s90["in_band"], "selected": s90["selected"],
           "filled_from_outside_band": s90["filled_from_outside_band"],
           "fewer_than_5_in_band": s90["fewer_than_5_in_band"], "band_order": s90["band_order"],
           "protocol_problems": {r["task_id"]: r["problems"] for r in rows if r["problems"]},
           "decision": {"by": "user, 2026-12-03 (GOAL_resume.md section 1, answer to GOAL.md section 7)",
                        "text": "select from all 90 LIBERO-90 tasks with the rule above",
                        "screened": "tasks 0-89, init states 0-9, one attempt each (tasks 0, 3, ..., 87 queued first, "
                                    "the other 60 added 12-02 10:14 with the same protocol)"},
           "original_30": {"tasks": C.SCREEN_TASKS, "in_band": s30["in_band"], "selected_by_rule": s30["selected"],
                           "filled_from_outside_band": s30["filled_from_outside_band"],
                           "fewer_than_5_in_band": s30["fewer_than_5_in_band"],
                           "file": f"outputs/report/{SCREEN30_FILE}", "used": False}}
    old = REP / SCREEN30_FILE
    if old.exists():
        o = load(old)
        out["original_30"]["file_agrees"] = (o["in_band"] == s30["in_band"] and o["selected"] == s30["selected"] and [
            (r["task_id"], r["successes"]) for r in o["tasks"]] == [(r["task_id"], r["successes"]) for r in rows
                                                                    if r["original_30"]])
    write_json("e04_selection.json", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# protocol check of every cell

def expected_n_k(cell: str) -> tuple[int, int]:
    exp, cond, suite, tid = C.parse(cell)
    if exp == "e50":
        return 50, 1
    if exp == "e04_screen":
        return 10, 1
    if exp == "e04":
        return (30 if suite == "libero_90" else 50), 4
    raise ValueError(cell)


# version every result must have: latent_m1, except the two E0.4 cells rerun 12-03 after the scene fix of latent_m1.1
# (multi_attempt truncates LIBERO's growing object_property_initializers list before attempts 2..K; their first runs
# at latent_m1 are kept in outputs/eval_scene_bug/). The fix is a no-op for every other cell: their scenes have no
# open / close / turnon / turnoff init condition, or K = 1.
RERUN_SCENE_FIX = {"e04/k4/libero_90/29": "latent_m1.1", "e04/k4/libero_90/38": "latent_m1.1"}
SCENE_BUG_DIR = LL / "outputs/eval_scene_bug"


def expected_version(cell: str) -> str:
    return RERUN_SCENE_FIX.get(cell, "latent_m1")


def check_cell(cell: str) -> dict:
    import latent

    path = C.result_path(cell)
    if not path.exists():
        return {"cell": cell, "result": str(path.relative_to(LL)), "exists": False, "problems": ["no result file"]}
    d = load(path)
    exp, cond, suite, tid = C.parse(cell)
    n, K = expected_n_k(cell)
    p = header_problems(d, n, K)
    if d["suite"] != suite or d["task_id"] != tid:
        p.append(f"task {d['suite']} {d['task_id']}")
    if d["libero_latent_version"] != expected_version(cell):
        p.append(f"libero_latent version {d['libero_latent_version']} (not {expected_version(cell)})")
    ma = d["multi_attempt"]
    m1 = re.fullmatch(r"l1_([a-z]+)_([a-z]+)", cond)
    m2 = re.fullmatch(r"l2_t(\d+)(c?)", cond)
    if m1:
        g, key = m1.groups()
        info = d["latent_l1"]
        grp = latent.resolve_group(g)
        judge = "any" if key == "empty" else "instructed"
        prompt = "" if key == "empty" else next(c["language"] for c in grp["candidates"] if c["key"] == key)
        if (ma["l1_group"], ma["l1_instruction"], info["judge"], d["prompt"]) != (g, key, judge, prompt):
            p.append(f"L1 condition {ma['l1_group']} {ma['l1_instruction']} {info['judge']} {d['prompt']!r}")
        if info["candidates"] != [{k: c[k] for k in ("key", "language", "task_id", "task_name", "goal")}
                                  for c in grp["candidates"]]:
            p.append("L1 candidates differ from the benchmark / bddl")
        if d["latent_l2"] is not None or ma["theta"] is not None:
            p.append("L2 set in an L1 cell")
        for tr in d["trials"]:
            a = tr["attempts"][0]
            r = a["l1"]
            if set(r["goal_first_step"]) != {c["key"] for c in grp["candidates"]}:
                p.append(f"init {tr['init_state']}: goal_first_step keys")
            if any(r["goal_at_start"].values()):
                p.append(f"init {tr['init_state']}: a goal holds at the start {r['goal_at_start']}")
            want = (r["selected"] is not None) if judge == "any" else (r["selected"] == key)
            if a["success"] != want or (a["success"] and r["goal_first_step"][r["selected"]] != a["steps"]):
                p.append(f"init {tr['init_state']}: success / selection / steps disagree")
    else:
        if d["latent_l1"] is not None or ma["l1_group"] is not None:
            p.append("L1 set outside an L1 cell")
        if d["prompt"] != d["task_language"]:
            p.append(f"prompt {d['prompt']!r} is not the task's instruction")
    if m2:
        th, comp = float(m2.group(1)), bool(m2.group(2))
        info = d["latent_l2"]
        if (ma["theta"], ma["compensate"], info["theta_abs_deg"], info["compensate"]) != (th, comp, th, comp):
            p.append(f"L2 condition {ma['theta']} {ma['compensate']}")
        for tr in d["trials"]:
            r = tr["attempts"][0]["l2"]
            if r["theta_deg"] != (th if tr["init_state"] % 2 == 0 else -th) or r["compensate"] != comp:
                p.append(f"init {tr['init_state']}: theta {r['theta_deg']} compensate {r['compensate']}")
            if comp and not (r["max_compensation_error"] is not None and r["max_compensation_error"] < 1e-6):
                p.append(f"init {tr['init_state']}: compensation error {r['max_compensation_error']}")
    elif d["latent_l2"] is not None or ma["theta"] is not None:
        p.append("L2 set outside an L2 cell")
    if exp == "e04":
        if not ma["save_states"]:
            p.append("save_states off")
        for tr in d["trials"]:
            f = path.parent / tr.get("states_file", "missing")
            if not f.exists() or f.stat().st_size == 0:
                p.append(f"init {tr['init_state']}: no states file")
    elif ma["save_states"]:
        p.append("save_states on")
    if ma["branches"] or ma["stop_hook"]:
        p.append("branches / stop hook set")
    if d["max_steps"] != MAX_STEPS[suite]:
        p.append(f"max steps {d['max_steps']} instead of {MAX_STEPS[suite]}")
    n_att = sum(len(tr["attempts"]) for tr in d["trials"])
    return {"cell": cell, "result": str(path.relative_to(LL)), "exists": True, "num_trials": d["num_trials"],
            "attempts": d["attempts"], "episodes": n_att, "num_success_by_attempt": d["num_success_by_attempt"],
            "version": d["libero_latent_version"], "render": d["render"], "host": d.get("host"),
            "problems": p, "ok": not p}


def states_spot_check(cell: str, n: int = 2) -> dict:
    """Load the npz of the first n init states of a cell and compare its shapes with the attempt records."""
    path = C.result_path(cell)
    d = load(path)
    out = []
    for tr in d["trials"][:n]:
        z = np.load(path.parent / tr["states_file"])
        for a in tr["attempts"]:
            k = a["attempt"]
            st, ap, ae = z[f"a{k}_states"], z[f"a{k}_actions_policy"], z[f"a{k}_actions_executed"]
            n_pol = len(a["eef_path"]) - 1
            out.append({"init_state": tr["init_state"], "attempt": k, "states": list(st.shape),
                        "ok": st.shape[0] == n_pol + 1 == a["num_saved_states"] and ap.shape == ae.shape == (n_pol, 7)
                        and bool(np.array_equal(ap, ae))})
        assert z["model_xml"].size > 1000 and z["np_rng_before_reset"].shape == (624,)
    return {"cell": cell, "checked": out, "ok": all(x["ok"] for x in out)}


def group_cells(g: str) -> list[str]:
    """cells.py's groups, plus e04_screen90: the screening of all 90 LIBERO-90 tasks (cells.py's e04_screen is the
    original 30)."""
    return SCREEN90_CELLS if g == "e04_screen90" else C.cells(g)


def check(groups=("e50", "e04_screen90", "e04")) -> dict:
    res = {"cells": {}, "groups": {}}
    for g in groups:
        cl = group_cells(g)
        for c in cl:
            res["cells"][c] = check_cell(c)
        res["groups"][g] = {"cells": len(cl), "with_result": sum(res["cells"][c]["exists"] for c in cl),
                            "ok": sum(res["cells"][c].get("ok", False) for c in cl),
                            "episodes": sum(res["cells"][c].get("episodes", 0) for c in cl),
                            "versions": sorted({res["cells"][c].get("version") for c in cl} - {None}),
                            "hosts": sorted({res["cells"][c].get("host") for c in cl} - {None})}
    if "e04" in groups:
        res["states_spot_check"] = [states_spot_check(c) for c in C.cells("e04") if C.result_path(c).exists()]
    res["ok"] = all(v.get("ok", False) for v in res["cells"].values()) and all(
        x["ok"] for x in res.get("states_spot_check", []))
    write_json("checks.json", res)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# reproduction checks

def compare_trials(mine: list[dict], ref: list[dict]) -> dict:
    """mine: attempt records by init state; ref: eval_libero trials (init_state, success, steps, num_inferences)."""
    ref_by = {r["init_state"]: r for r in ref}
    rows = []
    for i, a in mine:
        r = ref_by[i]
        rows.append({"init_state": i, "mine": [a["success"], a["steps"], a["num_inferences"]],
                     "ref": [r["success"], r["steps"], r["num_inferences"]], "equal": same_trial(a, r)})
    return {"n": len(rows), "equal": sum(x["equal"] for x in rows), "mine_success": sum(x["mine"][0] for x in rows),
            "ref_success": sum(x["ref"][0] for x in rows), "differ": [x for x in rows if not x["equal"]]}


def repro() -> dict:
    out = {}
    held = {}
    for suite, tid, name in C.HELD:
        cell = f"e04/k4/{suite}/{tid}"
        refp = RELAYOUT_B0 / suite / f"task_{tid:02d}.json"
        if not C.result_path(cell).exists():
            continue
        d, ref = load(C.result_path(cell)), load(refp)
        held[name] = {"result": str(C.result_path(cell).relative_to(LL)), "reference": str(refp),
                      "reference_args": {k: ref["args"].get(k) for k in ("policy", "config", "checkpoint", "seed",
                                                                         "replan_steps", "num_trials", "perturb")},
                      **compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in d["trials"]], ref["trials"])}
    out["e04_held_attempt1_vs_relayout_b0h"] = held
    # E0.4 LIBERO-90: attempt 1 of init states 0-9 is the standard evaluation's trial (K does not change it), so it must
    # equal the screening (K = 1, init states 0-9) of the same task
    scr = {}
    for cell in (C.cells("e04_l90") if C.SELECTION.exists() else []):
        exp, cond, suite, tid = C.parse(cell)
        sp = C.result_path(f"e04_screen/k1/libero_90/{tid}")
        if not C.result_path(cell).exists() or not sp.exists():
            continue
        d, ref = load(C.result_path(cell)), load(sp)
        r = compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in d["trials"] if tr["init_state"] < 10],
                           [{"init_state": tr["init_state"], **tr["attempts"][0]} for tr in ref["trials"]])
        r["same_eef_paths"] = sum(x["attempts"][0]["eef_path"] == y["attempts"][0]["eef_path"]
                                  for x, y in zip(d["trials"][:10], ref["trials"]))
        scr[f"L90-{tid}"] = {"result": str(C.result_path(cell).relative_to(LL)), "reference": str(sp.relative_to(LL)),
                             **r}
    out["e04_l90_attempt1_vs_screen"] = scr
    # the first runs of the two cells hit by the scene bug (latent_m1, kept in outputs/eval_scene_bug/) against the
    # reruns at latent_m1.1
    sb = {}
    for cell in RERUN_SCENE_FIX:
        exp, cond, suite, tid = C.parse(cell)
        old_p = SCENE_BUG_DIR / exp / cond / suite / f"task_{tid:02d}.json"
        new_p, scr_p = C.result_path(cell), C.result_path(f"e04_screen/k1/libero_90/{tid}")
        if not (old_p.exists() and new_p.exists() and scr_p.exists()):
            continue
        do, dn, ds = load(old_p), load(new_p), load(scr_p)

        def same_scenes(d):
            return sum(len({a["scene"] for a in tr["attempts"]}) == 1 for tr in d["trials"])

        def vs_screen(d):
            return compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in d["trials"] if tr["init_state"] < 10],
                                  [{"init_state": tr["init_state"], **tr["attempts"][0]} for tr in ds["trials"]])

        ro, rn = vs_screen(do), vs_screen(dn)
        sb[cell] = {"first_run": str(old_p.relative_to(LL)), "rerun": str(new_p.relative_to(LL)),
                    "versions": [do["libero_latent_version"], dn["libero_latent_version"]],
                    "init_states_with_one_scene": [same_scenes(do), same_scenes(dn)], "n": dn["num_trials"],
                    "attempt1_equal_to_screen": [ro["equal"], rn["equal"]], "screen_n": rn["n"],
                    "success_by_attempt": [do["num_success_by_attempt"], dn["num_success_by_attempt"]],
                    "success_within_4": [do["num_success_within_k"], dn["num_success_within_k"]],
                    "init0_attempt1_identical": do["trials"][0]["attempts"][0]["eef_path"]
                    == dn["trials"][0]["attempts"][0]["eef_path"]}
    out["e04_scene_bug_first_run_vs_rerun"] = sb
    lt = {}
    for suite, tid, name in [("libero_object", 9, "TO1"), ("libero_object", 4, "TO2")]:
        cell = f"e50/l2_t00/{suite}/{tid}"
        refp = ZW / "layout_test/outputs/eval/b0/none" / suite / f"task_{tid:02d}.json"
        if C.result_path(cell).exists() and refp.exists():
            d, ref = load(C.result_path(cell)), load(refp)
            lt[name] = {"result": str(C.result_path(cell).relative_to(LL)), "reference": str(refp),
                        **compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in d["trials"]], ref["trials"])}
    out["e50_l2_theta0_vs_layout_test_b0"] = lt
    a, b = C.result_path("e50/l2_t00/libero_goal/7"), C.result_path("e50/l1_switch_stove/libero_goal/7")
    if a.exists() and b.exists():
        da, db = load(a), load(b)
        out["e50_l2_theta0_goal7_vs_l1_switch_stove"] = {
            "a": str(a.relative_to(LL)), "b": str(b.relative_to(LL)), "prompts": [da["prompt"], db["prompt"]],
            **compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in da["trials"]],
                             [{"init_state": tr["init_state"], **tr["attempts"][0]} for tr in db["trials"]]),
            "same_eef_paths": sum(x["attempts"][0]["eef_path"] == y["attempts"][0]["eef_path"]
                                  for x, y in zip(da["trials"], db["trials"]))}
    a, b = C.result_path("smoke/k2/libero_object/5"), C.result_path("e04/k4/libero_object/5")
    if a.exists() and b.exists():
        da, db = load(a), load(b)
        rows = []
        for x in da["trials"]:
            y = db["trials"][x["init_state"]]
            for k in range(2):
                rows.append({"init_state": x["init_state"], "attempt": k + 1,
                             "equal": x["attempts"][k]["eef_path"] == y["attempts"][k]["eef_path"]
                             and same_trial(x["attempts"][k], y["attempts"][k])})
        out["smoke_O2_vs_e04_O2_attempts_1_2"] = {"n": len(rows), "equal": sum(r["equal"] for r in rows),
                                                  "rows": rows}
    comp = {}
    for th in C.L2_COMP:
        for suite, tid, name in C.L2_TASKS:
            a, b = C.result_path(f"e50/l2_t00/{suite}/{tid}"), C.result_path(f"e50/l2_t{th:02d}c/{suite}/{tid}")
            if a.exists() and b.exists():
                da, db = load(a), load(b)
                r = compare_trials([(tr["init_state"], tr["attempts"][0]) for tr in db["trials"]],
                                   [{"init_state": tr["init_state"], **tr["attempts"][0]} for tr in da["trials"]])
                comp[f"{name} theta {th}"] = {k: r[k] for k in ("n", "equal", "mine_success", "ref_success")}
    out["e50_compensated_vs_theta0"] = comp
    # results recorded as latent_m1-dirty (10:12 incident, PROGRESS.md) against their clean reruns at latent_m1
    rows, cells_n = [], 0
    for f in sorted((LL / "outputs/eval_dirty").glob("*/*/*/task_*.json")):
        clean = LL / "outputs/eval" / f.relative_to(LL / "outputs/eval_dirty")
        if not clean.exists():
            continue
        dd, dc = load(f), load(clean)
        cells_n += 1
        for x, y in zip(dd["trials"], dc["trials"]):
            for a, b in zip(x["attempts"], y["attempts"]):
                rows.append({"result": str(clean.relative_to(LL)), "init_state": x["init_state"],
                             "attempt": a["attempt"], "equal": same_trial(a, b) and a["eef_path"] == b["eef_path"]})
    if rows:
        out["e50_rerun_vs_dirty"] = {"cells": cells_n, "n": len(rows), "equal": sum(r["equal"] for r in rows),
                                     "differ": [r for r in rows if not r["equal"]]}
    write_json("repro.json", out)
    return out


def scene_bug(tasks=(29, 38), attempts: int = 4) -> dict:
    """The scene bug of latent_m1 reproduced on CPU (LIBERO env without cameras, same physics and placement code):
    a new env with env seed 7, init state 0, `attempts` resets with the numpy generator set back to its state before
    the first one, as latent_m1 did (old) and with the property-initializer list truncated as well, as latent_m1.1 does
    (new). Records the fixture positions and the scene hashes, and compares them with the hashes recorded in the GPU
    results (outputs/eval_scene_bug: latent_m1, outputs/eval: latent_m1.1) -> outputs/report/scene_bug.json."""
    import multi_attempt as M
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    b = benchmark.get_benchmark_dict()["libero_90"]()
    out = {"method": scene_bug.__doc__, "tasks": {}}
    for tid in tasks:
        task = b.get_task(tid)
        init = b.get_task_init_states(tid)[0]
        rec = {"task_name": task.name}
        for mode in ("old", "new"):
            np.random.seed(7)  # eval_libero.main: np.random.seed(args.seed); make_env: env.seed(7)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=False, use_camera_obs=False)
            env.seed(7)
            props = env.env.object_property_initializers
            fixtures = sorted(env.env.fixtures_dict)
            st, n0 = np.random.get_state(), len(props)
            hashes, pos, lens = [], [], []
            for k in range(attempts):
                np.random.set_state(st)
                if mode == "new":
                    M.truncate_property_initializers(env, n0)
                lens.append(len(props))
                env.reset()
                env.set_init_state(init)
                hashes.append(M.scene_digest(env))
                m = env.env.sim.model
                pos.append({f: [float(v) for v in m.body_pos[m.body_name2id(env.env.fixtures_dict[f].root_body)]]
                            for f in fixtures})
            env.close()
            shift = {f: [round(100 * float(np.linalg.norm(np.subtract(p[f], pos[0][f]))), 3) for p in pos]
                     for f in fixtures}
            moved = {f: v for f, v in shift.items() if any(v)}
            gpu = (SCENE_BUG_DIR if mode == "old" else LL / "outputs/eval") / f"e04/k4/libero_90/task_{tid:02d}.json"
            recorded = [a["scene"] for a in load(gpu)["trials"][0]["attempts"]] if gpu.exists() else None
            rec[mode] = {"list_length_before_reset": lens, "scene_hashes": hashes,
                         "fixture_shift_from_attempt1_cm": moved, "gpu_result": str(gpu.relative_to(LL)),
                         "gpu_recorded_hashes": recorded, "cpu_equals_gpu": recorded == hashes}
        out["tasks"][f"L90-{tid}"] = rec
    write_json("scene_bug.json", out)
    return out


def main(argv: list[str]) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        if argv[0] == "smoke":
            r = smoke()
        elif argv[0] == "screen":
            r = screen()
        elif argv[0] == "check":
            r = check()
            r = {"ok": r["ok"], "groups": r["groups"], "problems": {c: v["problems"] for c, v in r["cells"].items()
                                                                   if v["problems"]},
                 "states_spot_check": r.get("states_spot_check")}
        elif argv[0] == "repro":
            r = repro()
        elif argv[0] == "scenebug":
            r = scene_bug()
        else:
            raise SystemExit(__doc__)
    print(json.dumps(r, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main(sys.argv[1:])
