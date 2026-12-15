"""E7.1 checks (GOAL_e71.md sections 1.5 and 6, M5).

  python -m e71_checks cells    protocol check of the 30 cells of the e71 group -> outputs/report/e71_checks.json
  python -m e71_checks repro    e71_repro/k1/libero_90/6 (B0, E0.4 task 6, init states 0-4, K = 1, run with the E7.1
                                code) against E0.4's attempt 1 -> outputs/report/e71_repro.json

latent_checks.check_cell is written for the E0.4 / E5.0 cells (B0, init states from 0, no branches; it reports the
branches of --branches 1 as a problem). This module checks the E7.1 cells:
  header    suite and task, 20 init states 30..49, K = 4, env seed 7, replan 5, 10 settle steps, 400 policy steps,
            policy contextflow with the condition's config and checkpoint (h: e71_h step 9999, nh: e71_nh step 9999,
            b0: B0 step 29999), --demo history for h and nh, --branches 1 only for h, --history none for nh and b0,
            save_states on, no L1 / L2 / stop hook, colour fix (file textures linear, none sRGB), prompt = the task's
            instruction, versions of libero_latent and of the model code without -dirty;
  attempts  h: attempt 1 and the branches history / no_history with attempts 2..4; nh, b0: attempts 1..4;
            every attempt of an init state starts from the same scene (scene hash and numpy state before the reset);
            policy seeds: attempt 1 none (the evaluation's own stream), attempt k the runner's formula, so the two
            branches of h use the same seeds; history_len k - 1 in the history branch, 0 elsewhere;
            context (h, nh): attempt 1 and the no_history branch none, attempt k of the history branch the most recent
            failed attempt of its chain (none if there is none), context_steps = that attempt's policy steps; nh always
            none; b0 has no context record; a success ends with ended_by "success", a failure runs 400 steps;
            h: an attempt of the history branch whose context is empty (every earlier attempt succeeded) is identical
            to the same attempt of the no_history branch (same model, seed, scene and empty context);
            the states file exists and holds every attempt;
  across    every cell has the same libero_latent and model code versions; the same (task, init state) has the same
            scene hash in the three cells; the b0 cells have E0.4's settings (checkpoint, config, policy, env seed,
            replan, settle steps, max steps, render, texture colour spaces).
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import cells as C
import multi_attempt as M

LL = C.LL
REP = LL / "outputs/report"
E04 = LL / "outputs/eval/e04/k4/libero_90"
K = 4
MAX_STEPS = 400
CONDS = tuple(C.E71_MODEL)  # h, nh, b0


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def chains(tr: dict, cond: str) -> dict[str, list[dict]]:
    """branch name -> the attempt records of that chain (h: history / no_history with the shared attempt 1)."""
    if cond == "h":
        br = tr.get("branches") or {}
        return {b: [tr["attempts"][0]] + list(br.get(b, [])) for b in ("history", "no_history")}
    return {None: list(tr["attempts"])}


def colour_fix_problems(d: dict) -> list[str]:
    """Every file texture linear (the 2 builtin textures stay "auto", as in E0.4), none sRGB."""
    tc = d["texture_colorspace"] or {}
    if d["render"] != "colorspace_linear" or tc.get("srgb", 0) or not tc.get("linear") or set(tc) - {"linear", "auto"}:
        return [f"render {d['render']} {tc}"]
    return []


def header_problems(d: dict, cond: str, task_id: int) -> list[str]:
    p = []
    config, ckpt = C.E71_MODEL[cond]
    inits = list(range(C.E71_INIT_OFFSET, C.E71_INIT_OFFSET + C.E71_TRIALS))
    if (d["suite"], d["task_id"]) != ("libero_90", task_id):
        p.append(f"task {d['suite']} {d['task_id']}")
    if d["num_trials"] != len(inits) or d["init_states"] != inits or [tr["init_state"] for tr in d["trials"]] != inits:
        p.append(f"init states {d['init_states'][:3]}... ({d['num_trials']}) instead of {inits[0]}..{inits[-1]}")
    if d["attempts"] != K:
        p.append(f"attempts {d['attempts']}")
    if (d["env_seed"], d["replan_steps"], d["num_steps_wait"], d["max_steps"]) != (7, 5, 10, MAX_STEPS):
        p.append("env seed / replan / settle steps / max steps")
    if (d["policy"], d["config"], d["checkpoint"]) != ("contextflow", config, str(ckpt)):
        p.append(f"model {d['policy']} {d['config']} {d['checkpoint']}")
    ma, args = d["multi_attempt"], d["args"]
    want = {"attempts": K, "save_states": True, "branches": cond == "h", "history": "previous" if cond == "h" else "none",
            "stop_hook": None, "l1_group": None, "l1_instruction": None, "theta": None, "compensate": False}
    bad = {k: ma.get(k) for k, v in want.items() if ma.get(k) != v}
    if bad:
        p.append(f"multi_attempt options {bad}")
    if (args["demo"] == "history") != (cond in ("h", "nh")):
        p.append(f"--demo {args['demo']}")
    if (args["init_offset"], args["num_trials"], args["seed"], args["replan_steps"]) != (C.E71_INIT_OFFSET, C.E71_TRIALS, 7, 5):
        p.append("eval_libero arguments")
    if d["latent_l1"] is not None or d["latent_l2"] is not None:
        p.append("L1 / L2 set")
    if d["prompt"] != d["task_language"]:
        p.append(f"prompt {d['prompt']!r} is not the task's instruction")
    p += colour_fix_problems(d)
    for key in ("libero_latent_version", "model_code_version"):
        v = d.get(key) or ""
        if not v or v == "unknown" or v.endswith("-dirty"):
            p.append(f"{key} {v!r}")
    if not d["model_code_version"].startswith("e71"):
        p.append(f"model code {d['model_code_version']} is not the e71 branch")
    return p


def trial_problems(tr: dict, cond: str, suite: str, task_id: int, max_steps: int = MAX_STEPS) -> list[str]:
    """Structure, scenes, seeds, history and context records of one init state (see the module docstring)."""
    p = []
    i = tr["init_state"]
    ch = chains(tr, cond)
    if cond == "h":
        if len(tr["attempts"]) != 1 or set(tr.get("branches") or {}) != {"history", "no_history"}:
            return [f"init {i}: not a shared attempt 1 with the two branches"]
    elif "branches" in tr:
        p.append(f"init {i}: branches in a {cond} cell")
    every = [a for c in ch.values() for a in c]
    every = list({id(a): a for a in every}.values())
    if len({a["scene"] for a in every}) != 1 or len({a["np_rng_before_reset"] for a in every}) != 1:
        p.append(f"init {i}: attempts start from different scenes")
    for b, c in ch.items():
        if [a["attempt"] for a in c] != list(range(1, K + 1)) or [a["branch"] for a in c] != [None] + [b] * (K - 1):
            p.append(f"init {i} {b}: attempts {[(a['attempt'], a['branch']) for a in c]}")
            continue
        if c[0]["policy_seed"] is not None or [a["policy_seed"] for a in c[1:]] != [
                M.attempt_seed(suite, task_id, i, k) for k in range(2, K + 1)]:
            p.append(f"init {i} {b}: policy seeds")
        want_hist = [0] + ([k - 1 for k in range(2, K + 1)] if b == "history" else [0] * (K - 1))
        if [a["history_len"] for a in c] != want_hist:
            p.append(f"init {i} {b}: history_len {[a['history_len'] for a in c]}")
        for k, a in enumerate(c, start=1):
            T = len(a["eef_path"]) - 1
            if a["success"] != (a["ended_by"] == "success") or (not a["success"] and (a["steps"], T) != (max_steps, max_steps)) \
                    or (a["success"] and T != a["steps"] + 1):
                p.append(f"init {i} {b} attempt {k}: success {a['success']} ended_by {a['ended_by']} steps {a['steps']}")
            if cond == "b0":
                if "context" in a:
                    p.append(f"init {i} attempt {k}: context record in a B0 cell")
                continue
            ctx = a.get("context")
            if ctx is None:
                p.append(f"init {i} {b} attempt {k}: no context record")
                continue
            if b == "history":
                fails = [x for x in c[: k - 1] if not x["success"]]
                ref = fails[-1] if fails else None
            else:
                ref = None
            want = (None, None, None) if ref is None else (ref["attempt"], ref["branch"], len(ref["eef_path"]) - 1)
            got = (ctx.get("context_attempt"), ctx.get("context_branch"), ctx.get("context_steps"))
            if got != want:
                p.append(f"init {i} {b} attempt {k}: context {got} instead of {want}")
    if cond == "h" and not p:
        # while every earlier attempt of the H chain succeeded, H's context is empty, so attempt k of H and of R run
        # with the same model, seed, scene and (empty) context: the two records must be identical. This checks in the
        # real run that the R branch does not reuse a cache left by the H branch (GOAL_e71.md section 4).
        for k in range(2, K + 1):
            h, r = ch["history"][k - 1], ch["no_history"][k - 1]
            if (h.get("context") or {}).get("context_attempt") is None:
                same = all(h.get(f) == r.get(f) for f in ("success", "steps", "num_inferences", "eef_path", "first_close"))
                if not same:
                    p.append(f"init {i} attempt {k}: H with an empty context differs from R")
    if not tr.get("states_file"):
        p.append(f"init {i}: no states file")
    return p


def h_equals_r_count(d: dict) -> dict:
    """How many H attempts (k >= 2) ran with an empty context (all earlier attempts succeeded) and were compared with R."""
    n = same = 0
    for tr in d["trials"]:
        ch = chains(tr, "h")
        for k in range(2, K + 1):
            h, r = ch["history"][k - 1], ch["no_history"][k - 1]
            if (h.get("context") or {}).get("context_attempt") is None:
                n += 1
                same += all(h.get(f) == r.get(f) for f in ("success", "steps", "num_inferences", "eef_path", "first_close"))
    return {"compared": n, "identical": same}


def states_problems(path: pathlib.Path, tr: dict, cond: str, min_xml: int = 1000) -> list[str]:
    """The states file holds every attempt of the init state, with one state per policy step plus the last (min_xml:
    smallest plausible model XML in bytes; the tests' fake env has a tiny one)."""
    f = path.parent / tr["states_file"]
    if not f.exists():
        return [f"init {tr['init_state']}: states file {f.name} missing"]
    z = np.load(f)
    p = []
    for b, c in chains(tr, cond).items():
        for a in c:
            tag = f"a{a['attempt']}" if a["branch"] is None else f"a{a['attempt']}_{a['branch']}"
            n = len(a["eef_path"])
            if f"{tag}_states" not in z.files or z[f"{tag}_states"].shape[0] != n or z[f"{tag}_actions_executed"].shape != (n - 1, 7):
                p.append(f"init {tr['init_state']} {tag}: states / actions in the states file")
    if z["model_xml"].size < min_xml or z["np_rng_before_reset"].shape != (624,):
        p.append(f"init {tr['init_state']}: model_xml / numpy state")
    return p


def check_cell(cell: str, states_spot: int = 2) -> dict:
    exp, cond, suite, tid = C.parse(cell)
    path = C.result_path(cell)
    if not path.exists():
        return {"cell": cell, "result": str(path.relative_to(LL)), "exists": False, "problems": ["no result file"], "ok": False}
    d = load(path)
    p = header_problems(d, cond, tid)
    for tr in d["trials"]:
        p += trial_problems(tr, cond, suite, tid)
    for tr in d["trials"][:states_spot]:
        p += states_problems(path, tr, cond)
    n_att = sum(len({id(a): a for c in chains(tr, cond).values() for a in c}) for tr in d["trials"])
    return {"cell": cell, "result": str(path.relative_to(LL)), "exists": True, "num_trials": d["num_trials"],
            "episodes": n_att, "libero_latent_version": d["libero_latent_version"],
            "h_equals_r_with_empty_context": h_equals_r_count(d) if cond == "h" else None,
            "model_code_version": d["model_code_version"], "host": d.get("host"), "gpu": d.get("gpu"),
            "render": d["render"], "texture_colorspace": d["texture_colorspace"],
            "scenes": {str(tr["init_state"]): tr["attempts"][0]["scene"] for tr in d["trials"]},
            "problems": p, "ok": not p}


B0_SAME_AS_E04 = ("policy", "config", "checkpoint", "env_seed", "replan_steps", "num_steps_wait", "max_steps", "render",
                  "texture_colorspace", "suite", "task_id", "prompt")


def cells() -> dict:
    res = {"cells": {}, "across": {}}
    cl = C.cells("e71")
    for c in cl:
        res["cells"][c] = check_cell(c)
    have = [r for r in res["cells"].values() if r["exists"]]
    across = []
    versions = sorted({(r["libero_latent_version"], r["model_code_version"]) for r in have})
    if len(versions) > 1:
        across.append(f"versions differ between cells: {versions}")
    scenes = {}
    for tid in C.selection():
        rows = {cond: res["cells"][f"e71/{cond}/libero_90/{tid}"] for cond in CONDS}
        if not all(r["exists"] for r in rows.values()):
            continue
        same = all(rows[c]["scenes"] == rows["h"]["scenes"] for c in CONDS)
        scenes[str(tid)] = same
        if not same:
            across.append(f"task {tid}: scene hashes differ between h / nh / b0")
        b0 = load(C.result_path(f"e71/b0/libero_90/{tid}"))
        e04 = load(E04 / f"task_{tid:02d}.json")
        diff = {k: (b0.get(k), e04.get(k)) for k in B0_SAME_AS_E04 if b0.get(k) != e04.get(k)}
        if diff:
            across.append(f"task {tid}: b0 cell differs from E0.4 in {diff}")
    gpus = sorted({(r["gpu"] or {}).get("MUJOCO_EGL_DEVICE_ID") for r in have} - {None})
    res["across"] = {"versions": versions, "same_scene_in_three_cells": scenes, "gpus": gpus,
                     "hosts": sorted({r["host"] for r in have} - {None}), "problems": across}
    hr = [r["h_equals_r_with_empty_context"] for r in have if r["h_equals_r_with_empty_context"]]
    res["across"]["h_equals_r_with_empty_context"] = {"compared": sum(x["compared"] for x in hr),
                                                      "identical": sum(x["identical"] for x in hr)}
    res["summary"] = {"cells": len(cl), "with_result": len(have), "ok": sum(r["ok"] for r in have),
                      "episodes": sum(r["episodes"] for r in have),
                      "episodes_by_cond": {c: sum(r["episodes"] for r in have if C.parse(r["cell"])[1] == c) for c in CONDS}}
    res["ok"] = len(have) == len(cl) and all(r["ok"] for r in have) and not across
    write_json("e71_checks.json", res)
    return res


REPRO_FIELDS = ("success", "steps", "num_inferences", "ended_by", "scene", "np_rng_before_reset", "first_close", "eef_path")


def repro(cell: str = "e71_repro/k1/libero_90/6") -> dict:
    """GOAL_e71.md section 6 M5: before the 30 cells, the E7.1 code reruns E0.4 task 6, init states 0-4, K = 1; attempt 1
    must equal E0.4's attempt 1 (success, steps, queries, scene, end-effector path, first close) init state by init
    state."""
    d = load(C.result_path(cell))
    ref = load(E04 / "task_06.json")
    by = {tr["init_state"]: tr for tr in ref["trials"]}
    rows = []
    for tr in d["trials"]:
        a, r = tr["attempts"][0], by[tr["init_state"]]["attempts"][0]
        same = {k: a.get(k) == r.get(k) for k in REPRO_FIELDS}
        rows.append({"init_state": tr["init_state"], "mine": [a["success"], a["steps"], a["num_inferences"]],
                     "e04": [r["success"], r["steps"], r["num_inferences"]], "same": same, "equal": all(same.values())})
    p = []
    if d["init_states"] != [0, 1, 2, 3, 4] or d["attempts"] != 1:
        p.append(f"init states {d['init_states']}, attempts {d['attempts']}")
    diff = {k: (d.get(k), ref.get(k)) for k in B0_SAME_AS_E04 if d.get(k) != ref.get(k)}
    if diff:
        p.append(f"settings differ from E0.4: {diff}")
    for key in ("libero_latent_version", "model_code_version"):
        if (d.get(key) or "").endswith("-dirty"):
            p.append(f"{key} {d[key]}")
    out = {"cell": cell, "result": str(C.result_path(cell).relative_to(LL)), "reference": str((E04 / "task_06.json").relative_to(LL)),
           "libero_latent_version": d["libero_latent_version"], "model_code_version": d["model_code_version"],
           "host": d.get("host"), "gpu": d.get("gpu"), "rows": rows, "equal": sum(x["equal"] for x in rows),
           "n": len(rows), "problems": p}
    out["ok"] = not p and out["equal"] == out["n"] == 5
    write_json("e71_repro.json", out)
    return out


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "cells"
    if cmd == "cells":
        r = cells()
        print(json.dumps({"summary": r["summary"], "across": r["across"], "ok": r["ok"],
                          "problems": {c: v["problems"][:5] for c, v in r["cells"].items() if v["problems"]}}, indent=1))
    elif cmd == "repro":
        r = repro()
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
        for x in r["rows"]:
            print(x["init_state"], x["mine"], x["e04"], x["equal"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
