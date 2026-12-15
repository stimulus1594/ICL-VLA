"""E5.1 checks (latent_e51/GOAL.md sections 1.5 and 6, M2).

  python -m e51_checks               every check -> outputs/report/e51_checks.json
  python -m e51_checks cells GROUP   protocol check of one group's cells (printed only)

cells     every cell of e51_curve, e51_repro, e51_l1, e51_l2 (check_cell):
          header  suite and task of the cell; init states 0..n-1 (cells.E51_TRIALS) and K attempts (cells.E51_K) in every
                  trial; env seed 7, replan 5, 10 settle steps, max steps of the suite (220 / 280 / 300); B0 (contextflow,
                  config b0, checkpoint b0/run/29999); the recorded argv is the cell's arguments (cells.cell_args);
                  multi_attempt options (K, save_states on, no branches / stop hook, history previous, L1 group /
                  instruction / judge instructed or L2 theta / compensation as the cell says); eval_libero arguments
                  (init offset 0, seed 7, replan 5, exclude "", demo task, no_prompt 0); colour fix (file textures
                  linear, none sRGB, render colorspace_linear); prompt (L1: the candidate's benchmark instruction, else
                  the task's); libero_latent version exactly e51_m1 and model code demo_swap_m1 (no -dirty); host d9r42;
                  GPU: CUDA_VISIBLE_DEVICES = MUJOCO_EGL_DEVICE_ID, one that passed the render check, memory 0.18;
          attempts every attempt of an init state starts from attempt 1's scene (scene hash and numpy state before the
                  reset; latent_checks.header_problems), policy seed none for attempt 1 and the runner's formula after;
                  ended_by / success / steps / queries / end-effector path / saved states consistent; L1: goal records of
                  every candidate, no goal at the start, success = the instructed candidate's goal at the last step;
                  L2: +theta for even and -theta for odd init states, compensation flag, compensation error < 1e-6;
          states  the npz of every init state: arrays of every attempt (states = policy steps + 1, actions = policy steps
                  x 7), executed = policy (L1), R_z(theta) policy translation (L2 without compensation), policy to 1e-6
                  (compensated); the first state (first policy step) equal in all attempts; init state = LIBERO's;
                  numpy state before the reset and model XML present.
scenes    the same (suite, task, init state) has the same scene hash in every E5.1 cell and in E5.0's cells of that
          task ($LL/outputs/eval/e50, read only)
repro     attempt 1 against E5.0, init state by init state, fields REPRO_FIELDS (success, steps, queries, end-effector
          path, scene hash; EXTRA_FIELDS are compared and reported too): e51_l1 init states 0-34 against
          $LL/outputs/eval/e50/l1_<group>_<candidate>/libero_goal (5 x 35 = 175), e51_repro init states 0-9 against
          $LL/outputs/eval/e50/l2_t30/<suite> (6 x 10 = 60)
curve_vs_l2  at a training angle that is also a curve angle: attempt 1 of the e51_l2 B0 cell equals attempt 1 of
          the e51_curve cell on init states 0-34 (REPRO_FIELDS; same code and machine, so this checks that K = 3 and
          the later attempts leave attempt 1 of every init state unchanged)
experts   success rate over all attempts of every L1 candidate on init states 0-34 (2 x 35) and of the compensated
          expert at every training angle, 6 tasks pooled (6 x 35 x 2), >= 85%; the rate of every single attempt index
          is reported as well
versions  every result: libero_latent e51_m1, model code demo_swap_m1
test_inits init states 35-49 (test scenes) occur only in the e51_curve cells
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import sys
import time

import numpy as np

import cells as C
import latent
import latent_checks as LC
import multi_attempt as M

LL = C.LL
REP = LL / "outputs/report"
VERSION = "e51_m1"
MODEL_CODE = "demo_swap_m1"
HOST = "t-20261129233922-d9r42-worker-0"
MEM_FRACTION = "0.18"
EXPERT_MIN = 0.85
REPRO_FIELDS = ("success", "steps", "num_inferences", "eef_path", "scene")
EXTRA_FIELDS = ("ended_by", "np_rng_before_reset", "first_close", "l1", "l2")
PHASES = {"phase1": ("e51_l1", "e51_repro", "e51_curve"), "phase2": ("e51_l2",)}


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def rel(p) -> str:
    p = pathlib.Path(p)
    try:
        return str(p.relative_to(LL))
    except ValueError:
        return "$LL/" + str(p.relative_to(C.LL_SRC))


def good_gpus() -> list[str]:
    f = LL / "logs/m0/egl_good_gpus.txt"
    return f.read_text().split() if f.exists() else []


def spec(cell: str) -> dict:
    """What a cell must be (cells.py's arguments, GOAL.md section 1.3)."""
    exp, cond, suite, tid = C.parse(cell)
    if exp not in C.E51_GROUPS:
        raise ValueError(f"not an E5.1 cell: {cell}")
    s = {"cell": cell, "group": exp, "cond": cond, "suite": suite, "task_id": tid, "n": C.E51_TRIALS[exp],
         "l1": None, "theta": None, "compensate": False}
    if exp == "e51_l1":
        g, key = cond[3:].split("_")
        s["l1"] = (g, key)
        s["K"] = C.E51_K[exp]
    else:
        th = cond[4:]
        s["compensate"] = th.endswith("c")
        s["theta"] = int(th.rstrip("c"))
        s["K"] = C.E51_K["e51_l2c" if s["compensate"] else exp]
    return s


@functools.lru_cache(maxsize=None)
def libero_init_states(suite: str, tid: int) -> np.ndarray:
    from libero.libero import benchmark

    return np.asarray(benchmark.get_benchmark_dict()[suite]().get_task_init_states(tid), dtype=np.float64)


def executed_steps(a: dict) -> int:
    """Policy steps run (eval_libero's `steps` is the index of the last step for a success)."""
    return a["steps"] + 1 if a["success"] else a["steps"]


def attempt_problems(a: dict, s: dict, i: int, max_steps: int, grp: dict | None) -> list[str]:
    p = []
    tag = f"init {i} attempt {a['attempt']}"
    ex = executed_steps(a)
    if a["success"]:
        if a["ended_by"] != "success" or not 0 <= a["steps"] < max_steps:
            p.append(f"{tag}: success with ended_by {a['ended_by']} steps {a['steps']}")
    elif a["ended_by"] != "max_steps" or a["steps"] != max_steps:
        p.append(f"{tag}: failure with ended_by {a['ended_by']} steps {a['steps']}")
    if len(a["eef_path"]) != ex + 1 or a["num_inferences"] != math.ceil(ex / 5) or a.get("num_saved_states") != ex + 1:
        p.append(f"{tag}: path {len(a['eef_path'])} / queries {a['num_inferences']} / saved states "
                 f"{a.get('num_saved_states')} for {ex} policy steps")
    if a["branch"] is not None or a["history_len"] != a["attempt"] - 1:
        p.append(f"{tag}: branch {a['branch']} history_len {a['history_len']}")
    if s["l1"] is not None:
        g, key = s["l1"]
        r = a.get("l1") or {}
        keys = [c["key"] for c in grp["candidates"]]
        if set(r.get("goal_first_step") or {}) != set(keys) or set(r.get("goal_at_start") or {}) != set(keys):
            p.append(f"{tag}: L1 goal records")
        elif any(r["goal_at_start"].values()):
            p.append(f"{tag}: a goal holds at the start {r['goal_at_start']}")
        want = "success" if a["success"] else "none"
        if r.get("outcome") != want or (r.get("selected") == key) != a["success"] or (
                a["success"] and r["goal_first_step"][key] != a["steps"]) or (
                not a["success"] and r["goal_first_step"].get(key) is not None):
            p.append(f"{tag}: success / outcome / selection / goal step disagree")
        if "l2" in a:
            p.append(f"{tag}: L2 record in an L1 cell")
    else:
        r = a.get("l2") or {}
        th = latent.scene_theta(s["theta"], i)
        if r.get("theta_deg") != th or r.get("compensate") != s["compensate"]:
            p.append(f"{tag}: theta {r.get('theta_deg')} compensate {r.get('compensate')} (want {th} {s['compensate']})")
        err = r.get("max_compensation_error")
        if s["compensate"] and not (err is not None and err < 1e-6):
            p.append(f"{tag}: compensation error {err}")
        if not s["compensate"] and err is not None:
            p.append(f"{tag}: compensation error recorded without compensation")
        if "l1" in a:
            p.append(f"{tag}: L1 record in an L2 cell")
    return p


def states_problems(path: pathlib.Path, tr: dict, s: dict) -> tuple[list[str], int]:
    """The npz of one init state (see the module docstring) -> problems, file size."""
    i = tr["init_state"]
    f = path.parent / tr.get("states_file", "missing")
    if not f.exists() or f.stat().st_size == 0 or tr["states_file"] != f"task_{s['task_id']:02d}_states/init_{i:02d}.npz":
        return [f"init {i}: states file {tr.get('states_file')}"], 0
    p = []
    z = np.load(f)
    want = {"model_xml", "np_rng_before_reset", "np_rng_pos_gauss", "init_state"} | {
        f"a{a['attempt']}_{x}" for a in tr["attempts"] for x in ("states", "actions_policy", "actions_executed")}
    if set(z.files) != want:
        return [f"init {i}: npz arrays {sorted(set(z.files) ^ want)}"], f.stat().st_size
    if z["np_rng_before_reset"].shape != (624,) or z["np_rng_pos_gauss"].shape != (3,) or z["model_xml"].size < 1000:
        p.append(f"init {i}: numpy state / model XML")
    if not np.array_equal(z["init_state"], libero_init_states(s["suite"], s["task_id"])[i]):
        p.append(f"init {i}: saved init state is not LIBERO's")
    first = None
    for a in tr["attempts"]:
        k, ex = a["attempt"], executed_steps(a)
        st, ap, ae = z[f"a{k}_states"], z[f"a{k}_actions_policy"], z[f"a{k}_actions_executed"]
        if st.ndim != 2 or st.shape[0] != ex + 1 or ap.shape != (ex, 7) or ae.shape != (ex, 7):
            p.append(f"init {i} attempt {k}: shapes {st.shape} {ap.shape} {ae.shape} for {ex} policy steps")
            continue
        if first is None:
            first = st[0]
        elif not np.array_equal(st[0], first):
            p.append(f"init {i} attempt {k}: first state differs from attempt 1")
        if s["l1"] is not None:
            ok = np.array_equal(ae, ap)
        elif s["compensate"]:
            ok = bool(np.max(np.abs(ae - ap), initial=0.0) < 1e-6)
        else:
            R = latent.rot_z(latent.scene_theta(s["theta"], i))
            ok = np.allclose(ae[:, :3], ap[:, :3] @ R.T, rtol=0, atol=1e-12) and np.array_equal(ae[:, 3:], ap[:, 3:])
        if not ok:
            p.append(f"init {i} attempt {k}: executed actions do not follow from the policy's and theta")
    return p, f.stat().st_size


def check_cell(cell: str, states: bool = True) -> dict:
    s = spec(cell)
    path = C.result_path(cell)
    if not path.exists():
        return {"cell": cell, "result": rel(path), "exists": False, "problems": ["no result file"], "ok": False}
    d = load(path)
    n, K, suite, tid = s["n"], s["K"], s["suite"], s["task_id"]
    p = LC.header_problems(d, n, K)  # init states 0..n-1, K, seeds 7 / 5 / 10, B0, colour fix, scenes, policy seeds
    if (d["suite"], d["task_id"]) != (suite, tid):
        p.append(f"task {d['suite']} {d['task_id']}")
    if [tr["init_state"] for tr in d["trials"]] != list(range(n)):
        p.append("trials are not init states 0..n-1 in order")
    if d["libero_latent_version"] != VERSION or d["model_code_version"] != MODEL_CODE:
        p.append(f"versions {d['libero_latent_version']} / {d['model_code_version']} (not {VERSION} / {MODEL_CODE})")
    if d["max_steps"] != LC.MAX_STEPS[suite]:
        p.append(f"max steps {d['max_steps']} instead of {LC.MAX_STEPS[suite]}")
    if d.get("argv", [None])[1:] != C.cell_args(cell):
        p.append("argv is not the cell's arguments")
    ma, args = d["multi_attempt"], d["args"]
    want = {"attempts": K, "save_states": True, "branches": False, "history": "previous", "stop_hook": None,
            "l1_group": s["l1"][0] if s["l1"] else None, "l1_instruction": s["l1"][1] if s["l1"] else None,
            "l1_judge": "instructed" if s["l1"] else "auto",
            "theta": None if s["l1"] else float(s["theta"]), "compensate": s["compensate"]}
    bad = {k: ma.get(k) for k, v in want.items() if ma.get(k) != v}
    if bad:
        p.append(f"multi_attempt options {bad}")
    want_args = {"init_offset": 0, "num_trials": n, "seed": 7, "replan_steps": 5, "exclude": "", "demo": "task",
                 "no_prompt": 0, "task_ids": str(tid), "suite": suite, "out_dir": str(path.parent)}
    bad = {k: args.get(k) for k, v in want_args.items() if args.get(k) != v}
    if bad:
        p.append(f"eval_libero arguments {bad}")
    gpu = d.get("gpu") or {}
    if d.get("host") != HOST:
        p.append(f"host {d.get('host')}")
    if gpu.get("CUDA_VISIBLE_DEVICES") != gpu.get("MUJOCO_EGL_DEVICE_ID") or gpu.get("CUDA_VISIBLE_DEVICES") not in \
            good_gpus() or gpu.get("XLA_PYTHON_CLIENT_MEM_FRACTION") != MEM_FRACTION:
        p.append(f"GPU {gpu}")
    grp = None
    if s["l1"] is not None:
        g, key = s["l1"]
        grp = latent.resolve_group(g)
        info = d["latent_l1"] or {}
        prompt = next(c["language"] for c in grp["candidates"] if c["key"] == key)
        if (info.get("group"), info.get("instruction"), info.get("judge"), d["prompt"]) != (g, key, "instructed", prompt):
            p.append(f"L1 condition {info.get('group')} {info.get('instruction')} {info.get('judge')} {d['prompt']!r}")
        if info.get("candidates") != [{k: c[k] for k in ("key", "language", "task_id", "task_name", "goal")}
                                      for c in grp["candidates"]] or tid != grp["scene_task_id"]:
            p.append("L1 candidates / scene differ from the benchmark / bddl")
        if d["latent_l2"] is not None:
            p.append("L2 set in an L1 cell")
    else:
        info = d["latent_l2"] or {}
        if (info.get("theta_abs_deg"), info.get("compensate")) != (float(s["theta"]), s["compensate"]):
            p.append(f"L2 condition {info.get('theta_abs_deg')} {info.get('compensate')}")
        if d["latent_l1"] is not None:
            p.append("L1 set in an L2 cell")
        if d["prompt"] != d["task_language"]:
            p.append(f"prompt {d['prompt']!r} is not the task's instruction")
    size = 0
    for tr in d["trials"]:
        att = tr["attempts"]
        if "branches" in tr:
            p.append(f"init {tr['init_state']}: branches")
        if [a["attempt"] for a in att] != list(range(1, K + 1)):
            p.append(f"init {tr['init_state']}: attempts {[a['attempt'] for a in att]}")
            continue
        for a in att:
            p += attempt_problems(a, s, tr["init_state"], d["max_steps"], grp)
        if states:
            sp, sz = states_problems(path, tr, s)
            p += sp
            size += sz
    by_k = [sum(tr["attempts"][k]["success"] for tr in d["trials"]) for k in range(K)]
    if by_k != d["num_success_by_attempt"]:
        p.append(f"num_success_by_attempt {d['num_success_by_attempt']} != {by_k}")
    return {"cell": cell, "result": rel(path), "exists": True, "num_trials": d["num_trials"], "attempts": K,
            "episodes": sum(len(tr["attempts"]) for tr in d["trials"]), "num_success_by_attempt": by_k,
            "successes": sum(by_k), "version": d["libero_latent_version"], "model_code": d["model_code_version"],
            "host": d.get("host"), "gpu": gpu.get("CUDA_VISIBLE_DEVICES"), "seconds": d["seconds"],
            "time_utc": d["time_utc"], "states_bytes": size if states else None, "problems": p, "ok": not p}


# ----------------------------------------------------------------------------------------------------------------------
# reproduction of E5.0 and scenes across cells

def e50_l1_path(group: str, key: str, scene_task: int) -> pathlib.Path:
    return C.LL_SRC / f"outputs/eval/e50/l1_{group}_{key}/libero_goal/task_{scene_task:02d}.json"


def e50_l2_path(theta: int, suite: str, tid: int, comp: bool = False) -> pathlib.Path:
    return C.LL_SRC / f"outputs/eval/e50/l2_t{theta:02d}{'c' if comp else ''}/{suite}/task_{tid:02d}.json"


def first_attempts(d: dict, max_init: int | None = None) -> list[tuple[int, dict]]:
    return [(tr["init_state"], tr["attempts"][0]) for tr in d["trials"]
            if max_init is None or tr["init_state"] <= max_init]


def compare_first_attempts(mine: list[tuple[int, dict]], ref: list[tuple[int, dict]]) -> dict:
    """Attempt records init state by init state: equal iff every REPRO_FIELDS field is equal (latent_checks.same_trial
    for success / steps / queries, plus the end-effector path and the scene hash); EXTRA_FIELDS are reported."""
    ref_by = dict(ref)
    rows = []
    for i, a in mine:
        r = ref_by.get(i)
        if r is None:
            rows.append({"init_state": i, "equal": False, "differ_fields": ["missing in the reference"]})
            continue
        diff = [] if LC.same_trial(a, r) else [f for f in ("success", "steps", "num_inferences") if a[f] != r[f]]
        diff += [f for f in ("eef_path", "scene") if a.get(f) != r.get(f)]
        extra = [f for f in EXTRA_FIELDS if (f in a or f in r) and a.get(f) != r.get(f)]
        rows.append({"init_state": i, "equal": not diff, "differ_fields": diff, "extra_differ": extra,
                     "mine": [a["success"], a["steps"], a["num_inferences"]],
                     "ref": [r["success"], r["steps"], r["num_inferences"]]})
    return {"n": len(rows), "equal": sum(x["equal"] for x in rows),
            "mine_success": sum(x["mine"][0] for x in rows if "mine" in x),
            "ref_success": sum(x["ref"][0] for x in rows if "ref" in x),
            "extra_equal": sum(not x.get("extra_differ", [1]) for x in rows),
            "differ": [x for x in rows if not x["equal"]],
            "extra_differ": [x for x in rows if x.get("extra_differ")]}


def repro() -> dict:
    out = {"l1": {}, "repro_t30": {}}
    for cell in C.cells("e51_l1"):
        s = spec(cell)
        ref = e50_l1_path(*s["l1"], s["task_id"])
        if not C.result_path(cell).exists():
            continue
        r = compare_first_attempts(first_attempts(load(C.result_path(cell))), first_attempts(load(ref), 34))
        out["l1"][cell] = {"result": rel(C.result_path(cell)), "reference": rel(ref), **r}
    for cell in C.cells("e51_repro"):
        s = spec(cell)
        ref = e50_l2_path(C.E51_REPRO_THETA, s["suite"], s["task_id"])
        if not C.result_path(cell).exists():
            continue
        r = compare_first_attempts(first_attempts(load(C.result_path(cell))), first_attempts(load(ref), 9))
        out["repro_t30"][cell] = {"result": rel(C.result_path(cell)), "reference": rel(ref), **r}
    rows = list(out["l1"].values()) + list(out["repro_t30"].values())
    out["n"] = sum(r["n"] for r in rows)
    out["equal"] = sum(r["equal"] for r in rows)
    out["n_l1"], out["equal_l1"] = sum(r["n"] for r in out["l1"].values()), sum(r["equal"] for r in out["l1"].values())
    out["n_repro"] = sum(r["n"] for r in out["repro_t30"].values())
    out["equal_repro"] = sum(r["equal"] for r in out["repro_t30"].values())
    out["extra_equal"] = sum(r["extra_equal"] for r in rows)
    out["expected"] = 5 * 35 + 6 * 10
    out["ok"] = out["n"] == out["equal"] == out["expected"]
    return out


def curve_vs_l2() -> dict:
    """e51_l2/l2_t<theta> (B0, K = 3, init states 0-34) against e51_curve/l2_t<theta> (K = 1, init states 0-49) at the
    training angles that are curve angles, attempt 1 of init states 0-34."""
    out = {"cells": {}}
    try:
        thetas = C.e51_train_thetas()
    except FileNotFoundError:
        thetas = []
    for th in [t for t in thetas if t in C.E51_CURVE_THETAS]:
        for suite, tid, _ in C.L2_TASKS:
            a, b = f"e51_l2/l2_t{th:02d}/{suite}/{tid}", f"e51_curve/l2_t{th:02d}/{suite}/{tid}"
            if C.result_path(a).exists() and C.result_path(b).exists():
                r = compare_first_attempts(first_attempts(load(C.result_path(a))),
                                           first_attempts(load(C.result_path(b)), 34))
                out["cells"][a] = {"reference": b, **{k: r[k] for k in ("n", "equal", "extra_equal", "differ")}}
    out["n"] = sum(v["n"] for v in out["cells"].values())
    out["equal"] = sum(v["equal"] for v in out["cells"].values())
    out["thetas"] = [t for t in thetas if t in C.E51_CURVE_THETAS]
    out["ok"] = out["n"] == out["equal"] == 35 * len(C.L2_TASKS) * len(out["thetas"])
    return out


def scenes_across_cells(e51_cells: list[str]) -> dict:
    """(suite, task, init state) -> the scene hashes of attempt 1 in every E5.1 cell and in E5.0's cells of the same
    task (L1 cells of the group's scene, L2 cells of the task); one hash each."""
    seen: dict[tuple, dict[str, str]] = {}

    def add(path, label):
        d = load(path)
        for tr in d["trials"]:
            seen.setdefault((d["suite"], d["task_id"], tr["init_state"]), {})[label] = tr["attempts"][0]["scene"]

    for cell in e51_cells:
        if C.result_path(cell).exists():
            add(C.result_path(cell), cell)
    tasks = {(s, i) for s, i, _ in C.L2_TASKS}
    for f in sorted((C.LL_SRC / "outputs/eval/e50").glob("*/*/task_*.json")):
        suite, tid = f.parent.name, int(f.stem.split("_")[1])
        cond = f.parent.parent.name
        if (suite, tid) in tasks or (cond.startswith("l1_") and cond.split("_")[1] in C.E51_L1_GROUPS):
            add(f, rel(f))
    differ = [{"suite": k[0], "task_id": k[1], "init_state": k[2], "hashes": v} for k, v in sorted(seen.items())
              if len(set(v.values())) != 1]
    return {"keys": len(seen), "hash_records": sum(len(v) for v in seen.values()), "differ": differ,
            "ok": not differ}


# ----------------------------------------------------------------------------------------------------------------------
# experts

def rate(k: int, n: int) -> dict:
    import retry_stats as R

    return {"successes": k, "n": n, "rate": k / n if n else None, "wilson95": R.wilson(k, n)}


def experts() -> dict:
    out = {"l1": {}, "l2c": {}, "min_rate": EXPERT_MIN}
    for cell in C.cells("e51_l1"):
        if not C.result_path(cell).exists():
            continue
        d = load(C.result_path(cell))
        att = [a for tr in d["trials"] for a in tr["attempts"]]
        K = d["attempts"]
        by_k = [rate(sum(tr["attempts"][k]["success"] for tr in d["trials"]), len(d["trials"])) for k in range(K)]
        r = rate(sum(a["success"] for a in att), len(att))
        out["l1"][C.parse(cell)[1]] = {"cell": cell, **r, "by_attempt": by_k, "ok": r["rate"] >= EXPERT_MIN,
                                       "every_attempt_index_ok": all(x["rate"] >= EXPERT_MIN for x in by_k)}
    try:
        thetas = C.e51_train_thetas()
    except FileNotFoundError:
        thetas = []
    for th in thetas:
        k = n = 0
        per_task, by_k = {}, None
        for suite, tid, name in C.L2_TASKS:
            p = C.result_path(f"e51_l2/l2_t{th:02d}c/{suite}/{tid}")
            if not p.exists():
                continue
            d = load(p)
            kk = sum(a["success"] for tr in d["trials"] for a in tr["attempts"])
            nn = sum(len(tr["attempts"]) for tr in d["trials"])
            per_task[name] = rate(kk, nn)
            k, n = k + kk, n + nn
            bk = [sum(tr["attempts"][j]["success"] for tr in d["trials"]) for j in range(d["attempts"])]
            by_k = bk if by_k is None else [x + y for x, y in zip(by_k, bk)]
        if n:
            r = rate(k, n)
            out["l2c"][str(th)] = {**r, "tasks": per_task, "complete": len(per_task) == len(C.L2_TASKS),
                                   "by_attempt": [rate(x, n // len(by_k)) for x in by_k],
                                   "ok": r["rate"] >= EXPERT_MIN and len(per_task) == len(C.L2_TASKS)}
    out["ok"] = (len(out["l1"]) == 5 and all(v["ok"] for v in out["l1"].values()) and bool(thetas)
                 and len(out["l2c"]) == len(thetas) and all(v["ok"] for v in out["l2c"].values()))
    return out


# ----------------------------------------------------------------------------------------------------------------------

def all_cells() -> dict[str, list[str]]:
    out = {g: C.cells(g) for g in PHASES["phase1"]}
    try:
        out["e51_l2"] = C.cells("e51_l2")
    except FileNotFoundError:
        out["e51_l2"] = []
    return out


def check() -> dict:
    t0 = time.time()
    groups = all_cells()
    res = {"time_utc": time.strftime("%F %T", time.gmtime()), "code": {"libero_latent_version": M.VERSION},
           "cells": {}, "groups": {}, "phases": {}}
    for g, cl in groups.items():
        for c in cl:
            res["cells"][c] = check_cell(c)
        rows = [res["cells"][c] for c in cl]
        res["groups"][g] = {"cells": len(cl), "with_result": sum(r["exists"] for r in rows),
                            "ok": sum(r["ok"] for r in rows), "episodes": sum(r.get("episodes", 0) for r in rows),
                            "successes": sum(r.get("successes", 0) for r in rows),
                            "states_bytes": sum(r.get("states_bytes") or 0 for r in rows),
                            "versions": sorted({r.get("version") for r in rows} - {None}),
                            "model_code": sorted({r.get("model_code") for r in rows} - {None}),
                            "hosts": sorted({r.get("host") for r in rows} - {None}),
                            "gpus": sorted({r.get("gpu") for r in rows} - {None})}
    for ph, gs in PHASES.items():
        cl = [c for g in gs for c in groups[g]]
        res["phases"][ph] = {"groups": list(gs), "cells": len(cl), "with_result": sum(res["cells"][c]["exists"] for c in cl),
                             "ok": sum(res["cells"][c]["ok"] for c in cl)}
    flat = [c for cl in groups.values() for c in cl]
    res["scenes_across_cells"] = scenes_across_cells(flat)
    res["repro"] = repro()
    res["curve_vs_l2"] = curve_vs_l2()
    res["experts"] = experts()
    test_cells = sorted(c for c in flat if C.result_path(c).exists()
                        and max(tr["init_state"] for tr in load(C.result_path(c))["trials"]) >= 35)
    res["test_inits"] = {"cells_with_init_35_or_more": len(test_cells),
                         "only_curve": all(C.parse(c)[0] == "e51_curve" for c in test_cells),
                         "curve_cells": len(groups["e51_curve"]),
                         "ok": all(C.parse(c)[0] == "e51_curve" for c in test_cells)}
    vers = {(r.get("version"), r.get("model_code")) for r in res["cells"].values() if r["exists"]}
    res["versions"] = {"pairs": sorted(map(list, vers)), "ok": vers == {(VERSION, MODEL_CODE)}}
    n_l2 = 2 * len(C.L2_TASKS) * len(C.e51_train_thetas()) if groups["e51_l2"] else 0
    res["expected_cells"] = {"phase1": 35, "phase2": n_l2}
    res["ok"] = (all(r["ok"] for r in res["cells"].values()) and res["phases"]["phase1"]["ok"] == 35
                 and n_l2 > 0 and res["phases"]["phase2"]["ok"] == n_l2 and res["scenes_across_cells"]["ok"]
                 and res["repro"]["ok"] and res["curve_vs_l2"]["ok"] and res["experts"]["ok"] and res["versions"]["ok"]
                 and res["test_inits"]["ok"])
    res["seconds"] = round(time.time() - t0, 1)
    write_json("e51_checks.json", res)
    return res


def main(argv: list[str]) -> None:
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        if argv and argv[0] == "cells":
            r = {c: {k: v for k, v in check_cell(c).items() if k in ("ok", "problems", "num_success_by_attempt")}
                 for g in argv[1:] for c in C.cells(g)}
        elif not argv:
            full = check()
            r = {"ok": full["ok"], "groups": full["groups"], "phases": full["phases"],
                 "problems": {c: v["problems"][:10] for c, v in full["cells"].items() if v["problems"]},
                 "scenes_across_cells": {k: full["scenes_across_cells"][k] for k in ("keys", "hash_records", "ok")},
                 "repro": {k: full["repro"][k] for k in ("n", "equal", "n_l1", "equal_l1", "n_repro", "equal_repro",
                                                         "extra_equal", "ok")},
                 "curve_vs_l2": {k: full["curve_vs_l2"][k] for k in ("thetas", "n", "equal", "ok")},
                 "experts": {"l1": {k: (v["successes"], v["n"]) for k, v in full["experts"]["l1"].items()},
                             "l2c": {k: (v["successes"], v["n"]) for k, v in full["experts"]["l2c"].items()},
                             "ok": full["experts"]["ok"]},
                 "versions": full["versions"], "test_inits": full["test_inits"], "seconds": full["seconds"]}
        else:
            raise SystemExit(__doc__)
    print(json.dumps(r, indent=1, default=str)[:30000])


if __name__ == "__main__":
    main(sys.argv[1:])
