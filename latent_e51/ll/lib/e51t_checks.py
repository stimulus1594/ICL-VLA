"""E5.1 evaluation checks (latent_e51/GOAL_train.md sections 1.6, 1.7 and 6 M5), after e71_checks.

  python -m e51t_checks          every check -> outputs/report/e51t_checks.json
  python -m e51t_checks repro    only the reproduction (e51t_repro, wine R0 and oracle against E5.0)

cells   every cell of e51t_h, e51t_nh, e51t_b0, e51t_or, e51t_ca, e51t_cb (cell_problems):
        header  suite and task; init states (bowl, switch, L2: 35-49; wine: 0-49) and K of the condition; env seed 7,
                replan 5, 10 settle steps, the suite's max steps; model and checkpoint of the condition (h, ca, cb: e51_h
                step 9999; nh: e51_nh step 9999; b0, or: B0 step 29999); the recorded argv is the cell's arguments;
                multi_attempt options (branches only h, history none for nh / b0, save_states, save_context for h and
                the L1 oracle, context_bank = the cell's bank file for ca / cb, L1 group / instruction (empty, the
                oracle: the hidden goal) / judge hidden / hidden rule fixed:<goal>, L2 theta / compensation (oracle));
                eval_libero arguments (--demo history for h, nh, ca, cb); the instruction given to the policy (L1 "",
                the oracle: the hidden goal's benchmark instruction; L2 the task's); L1 candidates as the benchmark /
                bddl; colour fix; versions without -dirty; host d9r42; GPU: CUDA_VISIBLE_DEVICES = MUJOCO_EGL_DEVICE_ID,
                one that passed the render check, memory 0.18;
        attempts the chains (h: attempt 1 and the branches history / no_history with attempts 2..4; others 1..K); every
                attempt of an init state starts from the same scene (scene and numpy hashes); policy seeds: attempt 1
                none, attempt k the runner's formula (H, R and the controls' attempt 2 the same seeds); history_len;
                ended_by / success / steps consistent with the judge; L1 record (hidden goal, outcome = success iff the
                first completed candidate is the hidden goal, no goal at the start); L2 record (signed theta,
                compensation, compensation error < 1e-6 for the oracle);
                context records: h: attempt 1 and the no_history branch empty, the history branch the most recent
                failure of its chain (attempt, branch, steps); nh always empty; b0 / or none; ca / cb: attempt 1 empty,
                attempt 2 the bank's entry (context_bank = the entry, context attempt / steps / source "bank");
                H with an empty context equals R; the states file holds every attempt; h and the L1 oracle: the
                a1_context arrays (8 frames at uniform_indices(T, 8), state T x 8, commands T x 7 equal to
                a1_actions_policy: the policy's output, before the env's rotation).
across  one (libero_latent, model code) version for every cell; the same (suite, task, init state) has the same scene
        hash in every condition; the controls' attempt 1 equals the H cell's attempt 1 (same hidden goal / angle); L1:
        in the cells of one group and init state with different hidden goals, H's attempt 1, the R branch, NH and R0
        run the same trajectories (the hidden goal is no input of the policy); the B0 cells have E5.0's settings; the
        oracle's q >= 85% in every block (L1 every group; L2 every angle, 6 tasks pooled).
banks   the bank files are what e51_bank's rules give now (rebuilt in memory and compared), and every control attempt 2
        recorded its bank entry.
repro   e51t_repro (K = 1, init states 0-4, E5.0's arguments) against E5.0: L1 bowl empty vs e50/l1_bowl_empty (the
        selected candidate), L2 30 degrees vs e50/l2_t30 (success); wine (init offset 0 like E5.0): R0's attempt 1 vs
        e50/l1_wine_empty (selected candidate), the oracle vs e50/l1_wine_{cabinet,rack} (selected candidate: the
        expert's own when it succeeded, judge instructed there and hidden here); plus steps,
        queries, end-effector path, scene hash; every one must be equal.
"""

from __future__ import annotations

import collections
import json
import math
import pathlib
import sys
import time

import numpy as np

import cells as C
import e51_bank as BK
import e51_checks as E51C
import e71_checks as E7C
import latent
import latent_checks as LC
import multi_attempt as M

LL = C.LL
REP = LL / "outputs/report"
ORACLE_MIN = 0.85
TRAJ_FIELDS = ("steps", "num_inferences", "ended_by", "scene", "np_rng_before_reset", "first_close", "eef_path")
SAME_FIELDS = ("success",) + TRAJ_FIELDS  # an attempt "identical" to another (plus the L1 / L2 record)
B0_SAME_AS_E50 = ("policy", "config", "checkpoint", "env_seed", "replan_steps", "num_steps_wait", "max_steps", "render",
                  "texture_colorspace", "suite", "task_id")


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def spec(cell: str) -> dict:
    exp, cond, suite, tid = C.parse(cell)
    c = exp[len("e51t_"):]
    off, n = C.e51t_inits(cond)
    s = {"cell": cell, "cond": c, "scene_cond": cond, "suite": suite, "task_id": tid, "inits": list(range(off, off + n)),
         "K": C.E51T_K[c], "model": C.E51T_MODEL[c], "l1": None, "theta": None}
    if cond.startswith("l1h_"):
        _, g, h = cond.split("_")
        s["l1"] = (g, h)
    else:
        s["theta"] = int(cond[4:])
    return s


def chains(tr: dict, c: str) -> dict:
    return E7C.chains(tr, "h" if c == "h" else "other")


L1_TRAJ_FIELDS = tuple(f for f in TRAJ_FIELDS if f != "ended_by")


def l1_same(a: dict, b: dict) -> bool:
    """Same trajectory and judge record of two L1 attempts of cells with different hidden goals: everything but what
    depends on the hidden goal (success, ended_by success / wrong_goal, outcome, hidden)."""
    if not all(a.get(f) == b.get(f) for f in L1_TRAJ_FIELDS):
        return False
    ra, rb = a.get("l1") or {}, b.get("l1") or {}
    return all(ra.get(k) == rb.get(k) for k in ("goal_first_step", "goal_at_start", "selected", "selected_tie",
                                                 "env_done_first_step", "satisfied_at_end"))


def identical(a: dict, b: dict) -> bool:
    return all(a.get(f) == b.get(f) for f in SAME_FIELDS + ("l1", "l2"))


# ----------------------------------------------------------------------------------------------------------------------
# one cell

def header_problems(d: dict, s: dict) -> list[str]:
    p = []
    cell, c = s["cell"], s["cond"]
    config, ckpt = s["model"]
    if (d["suite"], d["task_id"]) != (s["suite"], s["task_id"]):
        p.append(f"task {d['suite']} {d['task_id']}")
    if d["num_trials"] != len(s["inits"]) or d["init_states"] != s["inits"] or \
            [tr["init_state"] for tr in d["trials"]] != s["inits"]:
        p.append(f"init states {d['init_states'][:3]}... ({d['num_trials']})")
    if d["attempts"] != s["K"]:
        p.append(f"attempts {d['attempts']}")
    if (d["env_seed"], d["replan_steps"], d["num_steps_wait"], d["max_steps"]) != (7, 5, 10, LC.MAX_STEPS[s["suite"]]):
        p.append("env seed / replan / settle steps / max steps")
    if (d["policy"], d["config"], d["checkpoint"]) != ("contextflow", config, str(ckpt)):
        p.append(f"model {d['policy']} {d['config']} {d['checkpoint']}")
    if d.get("argv", [None])[1:] != C.cell_args(cell):
        p.append("argv is not the cell's arguments")
    ma, args = d["multi_attempt"], d["args"]
    want = {"attempts": s["K"], "save_states": True, "branches": c == "h",
            "history": "none" if c in ("nh", "b0") else "previous", "stop_hook": None}
    if s["l1"]:
        g, h = s["l1"]
        want.update(l1_group=g, l1_instruction=h if c == "or" else "empty", l1_judge="hidden", l1_hidden=f"fixed:{h}",
                    theta=None, compensate=False)
    else:
        want.update(l1_group=None, l1_instruction=None, theta=float(s["theta"]), compensate=c == "or")
    bad = {k: ma.get(k) for k, v in want.items() if ma.get(k) != v}
    if bool(ma.get("save_context")) != (c == "h" or (c == "or" and bool(s["l1"]))):
        bad["save_context"] = ma.get("save_context")
    want_bank = str(C.bank_path(cell)) if c in ("ca", "cb") else None
    if ma.get("context_bank") != want_bank:
        bad["context_bank"] = ma.get("context_bank")
    if bad:
        p.append(f"multi_attempt options {bad}")
    if c in ("ca", "cb"):
        import hashlib

        if d.get("context_bank_sha1") != hashlib.sha1(C.bank_path(cell).read_bytes()).hexdigest():
            p.append("context bank file changed since the run")
    want_args = {"init_offset": s["inits"][0], "num_trials": len(s["inits"]), "seed": 7, "replan_steps": 5,
                 "exclude": "", "demo": "history" if c in ("h", "nh", "ca", "cb") else "task", "no_prompt": 0,
                 "task_ids": str(s["task_id"]), "suite": s["suite"]}
    bad = {k: args.get(k) for k, v in want_args.items() if args.get(k) != v}
    if bad:
        p.append(f"eval_libero arguments {bad}")
    if s["l1"]:
        g, h = s["l1"]
        grp = latent.resolve_group(g)
        info = d["latent_l1"] or {}
        prompt = next(x["language"] for x in grp["candidates"] if x["key"] == h) if c == "or" else ""
        if (info.get("group"), info.get("judge"), info.get("hidden_rule"), d["prompt"]) != (g, "hidden", f"fixed:{h}", prompt):
            p.append(f"L1 condition {info.get('group')} {info.get('judge')} {info.get('hidden_rule')} {d['prompt']!r}")
        if info.get("candidates") != [{k: x[k] for k in ("key", "language", "task_id", "task_name", "goal")}
                                      for x in grp["candidates"]] or s["task_id"] != grp["scene_task_id"]:
            p.append("L1 candidates / scene differ from the benchmark / bddl")
        if d["latent_l2"] is not None:
            p.append("L2 set in an L1 cell")
    else:
        info = d["latent_l2"] or {}
        if (info.get("theta_abs_deg"), info.get("compensate")) != (float(s["theta"]), c == "or"):
            p.append(f"L2 condition {info.get('theta_abs_deg')} {info.get('compensate')}")
        if d["latent_l1"] is not None or d["prompt"] != d["task_language"]:
            p.append(f"L1 set / prompt {d['prompt']!r} is not the task's instruction")
    p += E7C.colour_fix_problems(d)
    for key in ("libero_latent_version", "model_code_version"):
        v = d.get(key) or ""
        if not v or v == "unknown" or v.endswith("-dirty"):
            p.append(f"{key} {v!r}")
    gpu = d.get("gpu") or {}
    if d.get("host") != E51C.HOST:
        p.append(f"host {d.get('host')}")
    if gpu.get("CUDA_VISIBLE_DEVICES") != gpu.get("MUJOCO_EGL_DEVICE_ID") or gpu.get("CUDA_VISIBLE_DEVICES") not in \
            E51C.good_gpus() or gpu.get("XLA_PYTHON_CLIENT_MEM_FRACTION") != E51C.MEM_FRACTION:
        p.append(f"GPU {gpu}")
    return p


def attempt_problems(a: dict, s: dict, i: int, max_steps: int) -> list[str]:
    p = []
    tag = f"init {i} attempt {a['attempt']} {a['branch']}"
    ex = a["steps"] + 1 if a["success"] or a["ended_by"] == "wrong_goal" else a["steps"]
    if a["success"]:
        if a["ended_by"] != "success" or not 0 <= a["steps"] < max_steps:
            p.append(f"{tag}: success with ended_by {a['ended_by']} steps {a['steps']}")
    elif a["ended_by"] == "wrong_goal":
        if not s["l1"] or not 0 <= a["steps"] < max_steps:
            p.append(f"{tag}: wrong_goal ended_by in an L2 cell / steps {a['steps']}")
    elif a["ended_by"] != "max_steps" or a["steps"] != max_steps:
        p.append(f"{tag}: failure with ended_by {a['ended_by']} steps {a['steps']}")
    if len(a["eef_path"]) != ex + 1 or a["num_inferences"] != math.ceil(ex / 5) or a.get("num_saved_states") != ex + 1:
        p.append(f"{tag}: path / queries / saved states for {ex} policy steps")
    if s["l1"]:
        g, h = s["l1"]
        r = a.get("l1") or {}
        if r.get("hidden") != h or any((r.get("goal_at_start") or {"x": True}).values()):
            p.append(f"{tag}: L1 hidden {r.get('hidden')} / goal at the start")
        sel = r.get("selected")
        want = "none" if sel is None else ("success" if sel == h else "wrong_goal")
        if r.get("outcome") != want or a["success"] != (want == "success") or (
                sel is not None and r["goal_first_step"].get(sel) != a["steps"]):
            p.append(f"{tag}: outcome {r.get('outcome')} selected {sel} success {a['success']}")
        if "l2" in a:
            p.append(f"{tag}: L2 record in an L1 cell")
    else:
        r = a.get("l2") or {}
        th = latent.scene_theta(s["theta"], i)
        if r.get("theta_deg") != th or r.get("compensate") != (s["cond"] == "or"):
            p.append(f"{tag}: theta {r.get('theta_deg')} compensate {r.get('compensate')}")
        err = r.get("max_compensation_error")
        if (s["cond"] == "or") != (err is not None) or (err is not None and not err < 1e-6):
            p.append(f"{tag}: compensation error {err}")
        if "l1" in a:
            p.append(f"{tag}: L1 record in an L2 cell")
    return p


def context_problems(tr: dict, s: dict, bank: dict | None) -> list[str]:
    """The context records (module docstring)."""
    p = []
    i, c = tr["init_state"], s["cond"]
    for b, ch in chains(tr, c).items():
        for k, a in enumerate(ch, start=1):
            ctx = a.get("context")
            if c in ("b0", "or"):
                if ctx is not None or "context_bank" in a:
                    p.append(f"init {i} attempt {k}: context record in a B0 cell")
                continue
            if ctx is None:
                p.append(f"init {i} {b} attempt {k}: no context record")
                continue
            got = (ctx.get("context_attempt"), ctx.get("context_branch"), ctx.get("context_steps"))
            if c in ("ca", "cb") and k >= 2:
                e = bank.get(str(i)) if bank else None
                if e is None or a.get("context_bank") != e:
                    p.append(f"init {i} attempt {k}: context_bank record is not the bank's entry")
                    continue
                want = (None, None, None) if e["npz"] is None else (e["attempt"], e["branch"], None)
                if (got[0], got[1]) != want[:2] or ctx.get("context_source") != "bank" or (
                        e["npz"] is not None and got[2] != bank_steps(e)):
                    p.append(f"init {i} attempt {k}: context {got} {ctx.get('context_source')} for bank entry")
                continue
            if "context_bank" in a:
                p.append(f"init {i} {b} attempt {k}: context_bank record outside a control attempt 2")
            if c == "h" and b == "history":
                fails = [x for x in ch[: k - 1] if not x["success"]]
                ref = fails[-1] if fails else None
            else:
                ref = None
            want = (None, None, None) if ref is None else (ref["attempt"], ref["branch"], len(ref["eef_path"]) - 1)
            if got != want:
                p.append(f"init {i} {b} attempt {k}: context {got} instead of {want}")
    return p


_STEPS: dict[tuple, int] = {}


def bank_steps(e: dict) -> int:
    key = (e["npz"], e["prefix"])
    if key not in _STEPS:
        with np.load(LL / e["npz"]) as z:
            _STEPS[key] = int(len(z[f"{e['prefix']}_state"]))
    return _STEPS[key]


def states_problems(path: pathlib.Path, tr: dict, s: dict) -> list[str]:
    from contextflow.data import uniform_indices

    f = path.parent / tr.get("states_file", "missing")
    if not f.exists():
        return [f"init {tr['init_state']}: states file {tr.get('states_file')} missing"]
    p = []
    with np.load(f) as z:
        for b, ch in chains(tr, s["cond"]).items():
            for a in ch:
                tag = f"a{a['attempt']}" if a["branch"] is None else f"a{a['attempt']}_{a['branch']}"
                n = len(a["eef_path"])
                if f"{tag}_states" not in z.files or z[f"{tag}_states"].shape[0] != n or \
                        z[f"{tag}_actions_executed"].shape != (n - 1, 7):
                    p.append(f"init {tr['init_state']} {tag}: states / actions in the states file")
        want_ctx = s["cond"] == "h" or (s["cond"] == "or" and s["l1"])
        have = [k for k in z.files if k.startswith("a1_context_")]
        if bool(have) != bool(want_ctx):
            p.append(f"init {tr['init_state']}: a1_context arrays {have}")
        elif want_ctx:
            T = len(tr["attempts"][0]["eef_path"]) - 1
            fi = z["a1_context_frame_index"]
            if not np.array_equal(fi, uniform_indices(T, 8)) or z["a1_context_top"].shape != (8, 224, 224, 3) or \
                    z["a1_context_wrist"].shape != (8, 224, 224, 3) or z["a1_context_state"].shape != (T, 8) or \
                    z["a1_context_actions"].shape != (T, 7):
                p.append(f"init {tr['init_state']}: a1_context shapes")
            elif not np.array_equal(z["a1_context_actions"], z["a1_actions_policy"]):
                # the commands handed to env.step: the policy's own output (no compensation in h / the L1 oracle)
                p.append(f"init {tr['init_state']}: a1_context_actions differ from a1_actions_policy")
            elif s["theta"] is not None and np.array_equal(z["a1_actions_executed"], z["a1_context_actions"]):
                p.append(f"init {tr['init_state']}: a1_context_actions are the rotated (executed) actions")
    return p


def trial_problems(tr: dict, s: dict, bank: dict | None, path: pathlib.Path | None, max_steps: int) -> list[str]:
    """Structure, scenes, seeds, history, judge records, contexts and states file of one init state (module
    docstring); s: spec(cell) (or the same keys for a test run), bank: the cell's bank entries (ca / cb)."""
    p = []
    i = tr["init_state"]
    ch = chains(tr, s["cond"])
    if s["cond"] == "h":
        if len(tr["attempts"]) != 1 or set(tr.get("branches") or {}) != {"history", "no_history"}:
            return [f"init {i}: not a shared attempt 1 with the two branches"]
    elif "branches" in tr:
        return [f"init {i}: branches"]
    every = list({id(a): a for v in ch.values() for a in v}.values())
    if len({a["scene"] for a in every}) != 1 or len({a["np_rng_before_reset"] for a in every}) != 1:
        p.append(f"init {i}: attempts start from different scenes")
    K = s["K"]
    for b, v in ch.items():
        if [a["attempt"] for a in v] != list(range(1, K + 1)) or [a["branch"] for a in v] != [None] + [b] * (K - 1):
            p.append(f"init {i} {b}: attempts {[(a['attempt'], a['branch']) for a in v]}")
            continue
        if v[0]["policy_seed"] is not None or [a["policy_seed"] for a in v[1:]] != [
                M.attempt_seed(s["suite"], s["task_id"], i, k) for k in range(2, K + 1)]:
            p.append(f"init {i} {b}: policy seeds")
        hist = [0] + ([k - 1 for k in range(2, K + 1)] if (s["cond"] == "h" and b == "history") or
                      s["cond"] in ("ca", "cb") else [0] * (K - 1))
        if [a["history_len"] for a in v] != hist:
            p.append(f"init {i} {b}: history_len {[a['history_len'] for a in v]}")
        for a in v:
            p += attempt_problems(a, s, i, max_steps)
    p += context_problems(tr, s, bank)
    if s["cond"] == "h" and not p:
        for k in range(2, K + 1):  # H with an empty context (every earlier attempt succeeded) must equal R
            h, r = ch["history"][k - 1], ch["no_history"][k - 1]
            if (h.get("context") or {}).get("context_attempt") is None and not identical(h, r):
                p.append(f"init {i} attempt {k}: H with an empty context differs from R")
    if not tr.get("states_file"):
        p.append(f"init {i}: no states file")
    elif path is not None:
        p += states_problems(path, tr, s)
    return p


def check_cell(cell: str) -> dict:
    s = spec(cell)
    path = C.result_path(cell)
    if not path.exists():
        return {"cell": cell, "exists": False, "problems": ["no result file"], "ok": False}
    d = load(path)
    p = header_problems(d, s)
    bank = load(C.bank_path(cell))["entries"] if s["cond"] in ("ca", "cb") and C.bank_path(cell).exists() else None
    for tr in d["trials"]:
        p += trial_problems(tr, s, bank, path, d["max_steps"])
    hr = E7C.h_equals_r_count(d) if s["cond"] == "h" else None
    n_att = sum(len({id(a): a for v in chains(tr, s["cond"]).values() for a in v}) for tr in d["trials"])
    return {"cell": cell, "result": str(path.relative_to(LL)), "exists": True, "num_trials": d["num_trials"],
            "episodes": n_att, "libero_latent_version": d["libero_latent_version"],
            "model_code_version": d["model_code_version"], "host": d.get("host"), "gpu": d.get("gpu"),
            "h_equals_r_with_empty_context": hr, "seconds": d["seconds"], "time_utc": d["time_utc"],
            "scenes": {str(tr["init_state"]): tr["attempts"][0]["scene"] for tr in d["trials"]},
            "problems": p, "ok": not p}


# ----------------------------------------------------------------------------------------------------------------------
# across cells

def oracle_blocks(res: dict) -> dict:
    """q of the oracle (attempt 1 success) per block: L1 every group, L2 every angle (6 tasks pooled)."""
    out = {}
    for cell in C.e51t_cells("or"):
        if cell not in res:
            continue
        s = spec(cell)
        key = f"l1_{s['l1'][0]}" if s["l1"] else f"l2_t{s['theta']:02d}"
        z = out.setdefault(key, {"successes": 0, "n": 0, "cells": []})
        z["successes"] += sum(tr["attempts"][0]["success"] for tr in res[cell]["trials"])
        z["n"] += len(res[cell]["trials"])
        z["cells"].append(cell)
    for z in out.values():
        z["q"] = z["successes"] / z["n"]
        z["ok"] = z["q"] >= ORACLE_MIN
    return out


def across(res: dict) -> dict:
    p = []
    out = {}
    # versions
    vers = sorted({(d["libero_latent_version"], d["model_code_version"]) for d in res.values()})
    out["versions"] = vers
    if len(vers) != 1:
        p.append(f"versions differ between cells: {vers}")
    # scenes
    scenes: dict[tuple, set] = {}
    for cell, d in res.items():
        s = spec(cell)
        for tr in d["trials"]:
            scenes.setdefault((s["suite"], s["task_id"], tr["init_state"]), set()).add(tr["attempts"][0]["scene"])
    bad = [k for k, v in scenes.items() if len(v) != 1]
    out["scenes"] = {"keys": len(scenes), "with_one_hash": len(scenes) - len(bad), "records": sum(len(d["trials"]) for d in res.values())}
    if bad:
        p.append(f"scene hashes differ between conditions: {bad[:5]} ({len(bad)})")
    # controls' attempt 1 == H's attempt 1
    cmp = {"compared": 0, "identical": 0}
    for cell in res:
        s = spec(cell)
        if s["cond"] not in ("ca", "cb"):
            continue
        hcell = f"e51t_h/{s['scene_cond']}/{s['suite']}/{s['task_id']}"
        if hcell not in res:
            continue
        hb = {tr["init_state"]: tr["attempts"][0] for tr in res[hcell]["trials"]}
        for tr in res[cell]["trials"]:
            cmp["compared"] += 1
            if identical(tr["attempts"][0], hb[tr["init_state"]]):
                cmp["identical"] += 1
            else:
                p.append(f"{cell} init {tr['init_state']}: attempt 1 differs from the H cell's")
    out["controls_attempt1_equal_h"] = cmp
    # L1: hidden goal is no input
    l1 = {"compared": 0, "identical": 0}
    for g in C.E51T_L1:
        keys = [k for k, _ in latent.GROUPS[g]["candidates"]]
        for c in ("h", "nh", "b0"):
            cl = [f"e51t_{c}/l1h_{g}_{h}/{latent.L1_SUITE}/{latent.resolve_group(g)['scene_task_id']}" for h in keys]
            if not all(x in res for x in cl):
                continue
            ref = {tr["init_state"]: tr for tr in res[cl[0]]["trials"]}
            for x in cl[1:]:
                for tr in res[x]["trials"]:
                    r = ref[tr["init_state"]]
                    if c == "h":
                        pairs = [(tr["attempts"][0], r["attempts"][0])] + list(zip(tr["branches"]["no_history"],
                                                                                   r["branches"]["no_history"]))
                    else:
                        pairs = list(zip(tr["attempts"], r["attempts"]))
                    for a, b in pairs:
                        l1["compared"] += 1
                        if l1_same(a, b):
                            l1["identical"] += 1
                        else:
                            p.append(f"{x} init {tr['init_state']} attempt {a['attempt']} {a['branch']}: trajectory "
                                     f"differs from {cl[0]}")
    out["l1_hidden_goal_not_an_input"] = l1
    # B0 settings as E5.0
    diffs = []
    for cell in res:
        s = spec(cell)
        if s["cond"] not in ("b0", "or"):
            continue
        ref = E51C.e50_l1_path(s["l1"][0], "empty", s["task_id"]) if s["l1"] else E51C.e50_l2_path(30, s["suite"], s["task_id"])
        e = load(ref)
        dd = {k: (res[cell].get(k), e.get(k)) for k in B0_SAME_AS_E50 if res[cell].get(k) != e.get(k)}
        if dd:
            diffs.append(cell)
            p.append(f"{cell}: settings differ from E5.0 ({E51C.rel(ref)}): {dd}")
    out["b0_settings_as_e50"] = {"cells": sum(spec(c)["cond"] in ("b0", "or") for c in res), "differ": diffs}
    out["oracle"] = oracle_blocks(res)
    for k, v in out["oracle"].items():
        if not v["ok"]:
            p.append(f"oracle q {v['q']:.3f} < {ORACLE_MIN} in block {k}")
    gpus = sorted({(d.get("gpu") or {}).get("MUJOCO_EGL_DEVICE_ID") for d in res.values()} - {None})
    out["gpus"], out["hosts"] = gpus, sorted({d.get("host") for d in res.values()})
    out["problems"] = p
    return out


def banks(res: dict) -> dict:
    """The bank files against e51_bank's rules applied now (only the banks whose sources have results)."""
    p, n = [], 0
    l1 = {}
    for cell in C.e51t_cells("ca") + C.e51t_cells("cb"):
        bp = C.bank_path(cell)
        if not bp.exists():
            p.append(f"{cell}: no bank file")
            continue
        s = spec(cell)
        try:
            if s["cond"] == "cb":
                want = BK.bank_b(cell)
            elif s["l1"]:
                g = s["l1"][0]
                want = l1[g] if g in l1 else l1.setdefault(g, BK.bank_a_l1(g))
            else:
                want = BK.bank_a_l2(s["suite"], s["task_id"])
        except FileNotFoundError as e:
            p.append(f"{cell}: sources missing ({e})")
            continue
        got = load(bp)["entries"]
        n += 1
        if got != {str(i): v for i, v in want.items()}:
            p.append(f"{cell}: bank file differs from the rule")
    return {"banks_checked": n, "problems": p}


# ----------------------------------------------------------------------------------------------------------------------
# reproduction

def compare(mine: list[tuple[int, dict]], ref: list[tuple[int, dict]], first: str) -> dict:
    """first: 'selected' (L1: the candidate the attempt completed) or 'success'; then steps, queries, eef path, scene."""
    rb = dict(ref)
    rows = []
    for i, a in mine:
        r = rb.get(i)
        if r is None:
            rows.append({"init_state": i, "equal": False, "differ": ["missing in the reference"]})
            continue
        fa = (a.get("l1") or {}).get("selected") if first == "selected" else a["success"]
        fr = (r.get("l1") or {}).get("selected") if first == "selected" else r["success"]
        diff = ([first] if fa != fr else []) + [f for f in ("steps", "num_inferences", "eef_path", "scene") if a.get(f) != r.get(f)]
        rows.append({"init_state": i, "equal": not diff, "differ": diff, "mine": [fa, a["steps"], a["num_inferences"]],
                     "ref": [fr, r["steps"], r["num_inferences"]]})
    return {"n": len(rows), "equal": sum(x["equal"] for x in rows), "differ": [x for x in rows if not x["equal"]]}


def repro() -> dict:
    out = {"rows": {}, "problems": []}
    jobs = []
    for cell in C.cells("e51t_repro"):
        exp, cond, suite, tid = C.parse(cell)
        if cond == "l1_bowl_empty":
            jobs.append((cell, E51C.e50_l1_path("bowl", "empty", tid), "selected", None))
        else:
            jobs.append((cell, E51C.e50_l2_path(30, suite, tid), "success", None))
    scene = latent.resolve_group("wine")["scene_task_id"]
    for h in ("cabinet", "rack"):
        jobs.append((f"e51t_b0/l1h_wine_{h}/libero_goal/{scene}", E51C.e50_l1_path("wine", "empty", scene), "selected", None))
        jobs.append((f"e51t_or/l1h_wine_{h}/libero_goal/{scene}", E51C.e50_l1_path("wine", h, scene), "selected", None))
    for cell, ref, first, _ in jobs:
        if not C.result_path(cell).exists():
            out["rows"][cell] = {"exists": False}
            out["problems"].append(f"{cell}: no result")
            continue
        d, e = load(C.result_path(cell)), load(ref)
        r = compare(E51C.first_attempts(d), E51C.first_attempts(e), first)
        settings = {k: (d.get(k), e.get(k)) for k in B0_SAME_AS_E50 if d.get(k) != e.get(k)}
        out["rows"][cell] = {"exists": True, "result": str(C.result_path(cell).relative_to(LL)), "reference": E51C.rel(ref),
                             "compared_on": first, **r, "settings_differ": settings,
                             "version": (d["libero_latent_version"], d["model_code_version"])}
        if r["equal"] != r["n"] or settings:
            out["problems"].append(f"{cell}: {r['n'] - r['equal']} of {r['n']} differ from {E51C.rel(ref)} {settings}")
        if C.parse(cell)[0] == "e51t_repro" and d["init_states"] != [0, 1, 2, 3, 4]:
            out["problems"].append(f"{cell}: init states {d['init_states']}")
    have = [v for v in out["rows"].values() if v.get("exists")]
    out["n"], out["equal"] = sum(v["n"] for v in have), sum(v["equal"] for v in have)
    out["repro_cells"] = {"n": sum(v["n"] for c, v in out["rows"].items() if c.startswith("e51t_repro/") and v.get("exists")),
                          "equal": sum(v["equal"] for c, v in out["rows"].items() if c.startswith("e51t_repro/") and v.get("exists"))}
    out["ok"] = not out["problems"] and out["n"] == out["equal"] == 35 + 4 * 50
    return out


# ----------------------------------------------------------------------------------------------------------------------

def check() -> dict:
    cl = [c for g in C.E51T_GROUPS for c in C.cells(g)]
    res = {c: load(C.result_path(c)) for c in cl if C.result_path(c).exists()}
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "code": M.VERSION, "cells": {}}
    for c in cl:
        out["cells"][c] = check_cell(c)
    out["across"] = across(res)
    out["banks"] = banks(res)
    out["repro"] = repro()
    have = [r for r in out["cells"].values() if r["exists"]]
    hr = [r["h_equals_r_with_empty_context"] for r in have if r["h_equals_r_with_empty_context"]]
    out["summary"] = {"cells": len(cl), "with_result": len(have), "ok": sum(r["ok"] for r in have),
                      "episodes": sum(r["episodes"] for r in have),
                      "episodes_by_cond": {c: sum(r["episodes"] for r in have if C.parse(r["cell"])[0] == f"e51t_{c}")
                                           for c in C.E51T_CONDS},
                      "h_equals_r_with_empty_context": {"compared": sum(x["compared"] for x in hr),
                                                        "identical": sum(x["identical"] for x in hr)},
                      "repro_cells": len(C.cells("e51t_repro"))}
    out["ok"] = (len(have) == len(cl) and all(r["ok"] for r in have) and not out["across"]["problems"]
                 and not out["banks"]["problems"] and out["repro"]["ok"])
    write_json("e51t_checks.json", out)
    return out


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "all"
    if cmd == "repro":
        r = repro()
        write_json("e51t_repro.json", r)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
        for c, v in r["rows"].items():
            print(c, v.get("n"), v.get("equal"), v.get("differ", [])[:2])
        return
    r = check()
    print(json.dumps({"summary": r["summary"], "ok": r["ok"], "across": {k: v for k, v in r["across"].items()
                                                                        if k != "problems"},
                      "across_problems": r["across"]["problems"][:10], "banks": r["banks"],
                      "repro": {k: v for k, v in r["repro"].items() if k != "rows"},
                      "problems": {c: v["problems"][:5] for c, v in r["cells"].items() if v["problems"]}}, indent=1,
                     default=str)[:20000])
    print(collections.Counter(len(v["problems"]) for v in r["cells"].values()))


if __name__ == "__main__":
    main(sys.argv[1:])
