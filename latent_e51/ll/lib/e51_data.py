"""E5.1 training data (latent_e51/GOAL_train.md sections 1.2 and 5, M2): replay every attempt of the 41 e51_l1 /
e51_l2 cells (init states 0-34) open loop with E7.1's method, render what the policy saw, check every attempt against
the saved states bit for bit, write data/e51.

  python -m e51_data run [--cells C1,C2] [--gpus "0 1 ..."] [--per_gpu 3]   one process per cell (at most per_gpu
                                  per GPU, GPUs of logs/m0/egl_good_gpus.txt), logs logs/train/m2/data/<cell>.log
  python -m e51_data cell --cell CELL [--render 1] [--write 1] [--out DIR] [--max_inits N]   one cell (what run starts)
  python -m e51_data index        data/e51/index.json (scenes, splits, roles, signed theta, files)
  python -m e51_data check        outputs/report/e51_data_check.json (replay checks, counts vs e51_counts.json, size)
  python -m e51_data policycheck --cell CELL --init I --attempt K [--summary FILE]   B0 on the replayed frames of one
                                  attempt k >= 2 gives the saved aK_actions_policy (one GPU; see policy_check)
  python -m e51_data thumbs       outputs/report/e51_thumbs/*.png (frames of 2 L1 and 2 L2 target trajectories)

Source: outputs/report/e51_index.json (lib/e51_index.py: every scene's attempts, their roles under each hidden goal,
npz path and array prefix) and the result files of the e51_l1 / e51_l2 cells. The roles are taken from the index, not
redetermined. Curve and reproduction cells are not used.

Replay (as e71_data, $LL/PROGRESS.md E7.1 M1 "重建场景的方式"): the evaluation's env (common.make_env, 256 x 256,
texture colour fix, env seed 7); per attempt the global numpy generator is set to the npz's state before the reset
(np_rng_before_reset, np_rng_pos_gauss), LIBERO's object_property_initializers list is truncated to its length at that
reset in the evaluation (n0 + c * i for init state i; TS2 = libero_spatial 4 is the only E5.1 scene with entries), then
env.reset(), set_init_state(init state), 10 settle steps with the dummy action and the saved aK_actions_executed step
by step; the policy's input before policy step s is the observation env.step returned (common.obs_to_images /
obs_to_state). Each cell is one process that replays every attempt in the evaluation's order (init states 0-34, K
attempts each; the truncation length depends on it) and writes only what is used.

Checks per attempt: scene hash and numpy hash before the reset equal to the result's, number of steps; the simulation
state before every policy step and after the last equal to the saved aK_states bit for bit (max |diff| = 0; E7.1's
tolerance STATE_TOL = 1e-8 is reported next to it); end effector = eef_path; L2: the env's `done` exactly at
the last step of a success and never in a failure; L1 (judge instructed, the env's done does not count): the first
policy step at which every candidate's goal holds (latent.goal_holds after every env.step in candidate order, as the
runner's L1Judge evaluates them) equal to l1.goal_first_step, and goal_at_start, satisfied_at_end,
env_done_first_step equal to the record.

Actions written = the command the policy side hands to env.step (section 1.1): L1 and B0 without compensation
aK_actions_policy; the compensated expert latent.rotate_translation(aK_actions_policy[s], -theta) for every step
(RotatedActions.compensate; theta = latent.scene_theta, signed). Checked: L1 command == aK_actions_executed exactly;
L2 max |rotate_translation(command, theta) - aK_actions_executed| < 1e-12. Stored as float32; the rounding error is
recorded (E7.1's "executed actions are not exactly float32" assertion does not apply to compensated commands).

Written (data/e51/<exp>/<cond>/<suite>/task_XX/init_YY/aK/, E7.1's data/e71 format):
  kind "target"   every L1 expert success (the target under its own candidate, and a "completed, wrong goal" failure
                  under the other hidden goals; as context 8 of its frames are used) and every success of the L2
                  compensated expert: top_image.npy, wrist_image.npy [T, 224, 224, 3] uint8, state.npy [T, 8] float32,
                  actions.npy [T, 7] float32 (the commands), meta.json
  kind "context"  the failures of L2 B0 without compensation and the L1 attempts that completed no candidate:
                  top_image.npy, wrist_image.npy [8, ...] at uniform_indices(T, 8), state.npy, actions.npy (whole
                  attempt), meta.json with frame_index
  nothing         the other attempts (L2 B0 successes, compensated expert failures) are replayed and checked only.
T = number of policy steps (settle steps not included). Per cell: <cell dir>/replay_check.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

import cells as C
import e51_index as EI
import e71_data as E7
import latent

LL = C.LL
OUT = LL / "data/e51"
REP = LL / "outputs/report"
INDEX = REP / "e51_index.json"
COUNTS = REP / "e51_counts.json"
STATE_TOL = E7.STATE_TOL
CMD_TOL = 1e-12
LOGS = LL / "logs/train/m2/data"


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def data_cells() -> list[str]:
    return C.cells("e51_l1") + C.cells("e51_l2")


def cell_spec(cell: str) -> dict:
    exp, cond, suite, tid = C.parse(cell)
    if exp == "e51_l1":
        g, key = cond[3:].split("_")
        return {"cell": cell, "kind": "l1", "group": g, "instruction": key, "suite": suite, "task_id": tid,
                "theta": None, "compensate": False}
    if exp == "e51_l2":
        th = cond[4:]
        return {"cell": cell, "kind": "l2", "suite": suite, "task_id": tid, "theta": int(th.rstrip("c")),
                "compensate": th.endswith("c")}
    raise ValueError(f"not an E5.1 data cell: {cell}")


def cell_dir(cell: str, out: pathlib.Path = OUT) -> pathlib.Path:
    exp, cond, suite, tid = C.parse(cell)
    return out / exp / cond / suite / f"task_{tid:02d}"


def attempt_rel(cell: str, init_state: int, attempt: int) -> str:
    exp, cond, suite, tid = C.parse(cell)
    return f"{exp}/{cond}/{suite}/task_{tid:02d}/init_{init_state:02d}/a{attempt}"


def roles_by_attempt(index: dict) -> dict[tuple[str, int, int], str | None]:
    """(cell, init state, attempt) -> "target" / "context" / None (written or not), from the index's roles."""
    out = {}
    for e in index["scenes"]:
        if e["kind"] == "l1":
            tgt = {j for h in e["hidden"].values() for j in h["targets"]}
            fail = {f["attempt"] for h in e["hidden"].values() for f in h["failures"]}
        else:
            tgt, fail = set(e["targets"]), set(e["failures"])
        for j, a in enumerate(e["attempts"]):
            key = (a["cell"], e["init_state"], a["attempt"])
            if key in out:
                raise ValueError(f"attempt {key} twice in the index")
            # an L1 expert success is a target (its own candidate) and a failure of the other hidden goals: target
            out[key] = "target" if j in tgt else ("context" if j in fail else None)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# replay

def commands(z, k: int, spec: dict, init_state: int) -> tuple[np.ndarray, dict]:
    """The commands of attempt k (module docstring) and the checks of the executed actions against them."""
    ap = np.asarray(z[f"a{k}_actions_policy"], dtype=np.float64)
    ae = np.asarray(z[f"a{k}_actions_executed"], dtype=np.float64)
    if spec["kind"] == "l1":
        cmd = ap.copy()
        info = {"source": "actions_policy", "theta_deg": None, "executed_equal": bool(np.array_equal(cmd, ae)),
                "max_rotated_minus_executed": None}
        info["ok"] = info["executed_equal"]
    else:
        th = latent.scene_theta(spec["theta"], init_state)
        if spec["compensate"]:
            cmd = np.stack([latent.rotate_translation(x, -th) for x in ap]) if len(ap) else ap.copy()
        else:
            cmd = ap.copy()
        back = np.stack([latent.rotate_translation(x, th) for x in cmd]) if len(cmd) else cmd
        diff = float(np.max(np.abs(back - ae), initial=0.0))
        info = {"source": "rotate_translation(actions_policy, -theta)" if spec["compensate"] else "actions_policy",
                "theta_deg": th, "executed_equal": None, "max_rotated_minus_executed": diff, "ok": diff < CMD_TOL}
    info["float32_rounding_max"] = float(np.max(np.abs(cmd.astype(np.float32).astype(np.float64) - cmd), initial=0.0))
    return cmd, info


def replay_attempt(env, z, a: dict, init_state, n_props: int | None, render: bool, goals: dict | None = None
                   ) -> tuple[dict, dict | None]:
    """e71_data.replay_attempt with E5.1's checks (module docstring): goals (L1: candidate -> goal predicates) replace
    the check of the env's done. -> (check record, arrays top / wrist / state or None without rendering)."""
    import multi_attempt as M
    from libero_icl import common

    k = a["attempt"]
    states = z[f"a{k}_states"]
    acts = z[f"a{k}_actions_executed"]
    T = len(acts)
    np.random.set_state(E7.np_state(z))
    rng_ok = M.np_state_digest(np.random.get_state()) == a["np_rng_before_reset"]
    M.truncate_property_initializers(env, n_props)
    env.reset()
    obs = env.set_init_state(init_state)
    scene = M.scene_digest(env)
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, done, _ = env.step(common.DUMMY_ACTION)
    keys = list(goals) if goals is not None else []
    at_start = {g: latent.goal_holds(env, goals[g]) for g in keys} if goals is not None else None
    first = dict.fromkeys(keys)
    tops, wrists, st, eef = [], [], [], [M.eef_pos(obs)]
    diffs, done_at = [], []
    for s in range(T):
        diffs.append(float(np.max(np.abs(env.env.sim.get_state().flatten() - states[s]))))
        if render:
            top, wrist = common.obs_to_images(obs)
            if s % 50 == 0 and min(top.std(), wrist.std()) < 2.0:  # the runner's guard against broken EGL rendering
                raise RuntimeError(f"blank camera image at step {s} (std {top.std():.1f}, wrist {wrist.std():.1f})")
            tops.append(top)
            wrists.append(wrist)
        st.append(common.obs_to_state(obs))
        obs, _, done, _ = env.step(acts[s].tolist())
        eef.append(M.eef_pos(obs))
        if done:
            done_at.append(s)
        if goals is not None:  # L1Judge.check: every candidate after every env.step, in candidate order
            for g in keys:
                if latent.goal_holds(env, goals[g]) and first[g] is None:
                    first[g] = s
    final = float(np.max(np.abs(env.env.sim.get_state().flatten() - states[T])))
    rec_eef = np.asarray(a["eef_path"], dtype=float)
    mine = np.asarray([M._r(p) for p in eef], dtype=float)
    eef_ok = mine.shape == rec_eef.shape and bool(np.array_equal(mine, rec_eef))
    smax = max(diffs + [final])
    rec = {"attempt": k, "success": bool(a["success"]), "steps": a["steps"], "T": T,
           "T_ok": T == (a["steps"] + 1 if a["success"] else a["steps"]) and len(states) == T + 1,
           "np_rng_ok": rng_ok, "scene": scene, "scene_ok": scene == a["scene"],
           "state_max_diff": smax, "state_ok": smax == 0.0, "within_e71_tolerance": smax < STATE_TOL,
           "eef_ok": eef_ok, "eef_max_diff": float(np.max(np.abs(mine - rec_eef))) if mine.shape == rec_eef.shape else None,
           "done_steps": done_at[:5]}
    if goals is None:
        rec["done_ok"] = done_at == ([T - 1] if a["success"] else [])
        rec["goal_ok"] = None
        need = ("T_ok", "np_rng_ok", "scene_ok", "state_ok", "eef_ok", "done_ok")
    else:
        r = a["l1"]
        at_end = {g: latent.goal_holds(env, goals[g]) for g in keys}
        rec.update({"goal_first_step": first, "goal_first_step_ok": first == r["goal_first_step"],
                    "goal_at_start_ok": at_start == r["goal_at_start"], "satisfied_at_end_ok": at_end == r["satisfied_at_end"],
                    "env_done_first_step_ok": (done_at[0] if done_at else None) == r["env_done_first_step"],
                    "done_ok": None})
        rec["goal_ok"] = all(rec[x] for x in ("goal_first_step_ok", "goal_at_start_ok", "satisfied_at_end_ok",
                                              "env_done_first_step_ok"))
        need = ("T_ok", "np_rng_ok", "scene_ok", "state_ok", "eef_ok", "goal_ok")
    rec["ok"] = all(rec[x] for x in need)
    arrays = None
    if render:
        arrays = {"top": np.stack(tops), "wrist": np.stack(wrists), "state": np.stack(st).astype(np.float32)}
    return rec, arrays


def write_attempt(cell: str, res: dict, spec: dict, i: int, a: dict, kind: str, arrays: dict, cmd: np.ndarray,
                  cmd_info: dict, npz: str, out: pathlib.Path) -> dict:
    from contextflow.data import uniform_indices

    T = len(cmd)
    if len(arrays["top"]) != T or len(arrays["state"]) != T:
        raise RuntimeError(f"{cell} init {i} a{a['attempt']}: {len(arrays['top'])} frames for {T} commands")
    rel = attempt_rel(cell, i, a["attempt"])
    prompt = "" if spec["kind"] == "l1" else res["prompt"]  # the training instruction (L1: empty, section 1.3)
    meta = {"kind": kind, "cell": cell, "suite": res["suite"], "task_id": res["task_id"], "task_name": res["task_name"],
            "prompt": prompt, "run_prompt": res["prompt"], "init_state": i, "attempt": a["attempt"],
            "success": bool(a["success"]), "steps": a["steps"], "length": T, "scene": a["scene"],
            "split": EI.split_of(i), "theta_deg": cmd_info["theta_deg"],
            "compensate": spec["compensate"], "actions": cmd_info["source"],
            "actions_float32_rounding_max": cmd_info["float32_rounding_max"], "source_states": npz,
            "source_result": str(C.result_path(cell).relative_to(LL))}
    if spec["kind"] == "l1":
        meta["l1"] = {x: a["l1"][x] for x in ("goal_first_step", "selected", "outcome")}
    files = {"state": arrays["state"], "actions": cmd.astype(np.float32)}
    if kind == "target":
        files.update(top_image=arrays["top"], wrist_image=arrays["wrist"])
    else:
        fi = uniform_indices(T, 8)
        meta["frame_index"] = [int(x) for x in fi]
        files.update(top_image=arrays["top"][fi], wrist_image=arrays["wrist"][fi])
    size = E7._save_dir(out / rel, files, meta)
    return {"dir": rel, "bytes": size, "kind": kind}


def replay_cell(cell: str, *, render: bool, write: bool, out: pathlib.Path = OUT, max_inits: int | None = None) -> dict:
    """Every attempt of the cell's init states 0..34 (0..max_inits-1) in the evaluation's order."""
    import multi_attempt as M
    from libero_icl import common

    if render:
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    spec = cell_spec(cell)
    res = load(C.result_path(cell))
    roles = roles_by_attempt(load(INDEX))
    suite = common.get_suite(res["suite"])
    task = suite.get_task(res["task_id"])
    bench_inits = suite.get_task_init_states(res["task_id"])
    goals = None
    if spec["kind"] == "l1":
        grp = latent.resolve_group(spec["group"])
        if grp["scene_task_id"] != res["task_id"]:
            raise RuntimeError(f"{cell}: scene task {res['task_id']} is not group {spec['group']}'s")
        goals = {c["key"]: c["goal"] for c in grp["candidates"]}
        if [c["key"] for c in res["latent_l1"]["candidates"]] != list(goals):
            raise RuntimeError(f"{cell}: candidates differ from the result's")
    env = E7.make_env(task, render, seed=res["env_seed"])
    n0 = M.n_property_initializers(env)
    per_reset = None
    t0 = time.time()
    checks, files = [], []
    trials = res["trials"] if max_inits is None else res["trials"][:max_inits]
    if [tr["init_state"] for tr in trials] != list(range(len(trials))):
        raise RuntimeError(f"{cell}: init states are not 0, 1, ... in order")
    npz_dir = C.result_path(cell).parent
    for tr in trials:
        i = tr["init_state"]
        if i >= 35:
            raise RuntimeError(f"{cell}: init state {i} is a test scene")
        z = np.load(npz_dir / tr["states_file"])
        npz = str((npz_dir / tr["states_file"]).relative_to(LL))
        if not np.array_equal(z["init_state"], np.asarray(bench_inits[i], dtype=np.float64)):
            raise RuntimeError(f"{cell} init {i}: saved init_state differs from the benchmark's")
        for a in tr["attempts"]:
            n_props = None if n0 is None else n0 + (per_reset or 0) * i
            rec, arrays = replay_attempt(env, z, a, bench_inits[i], n_props, render, goals)
            if n0 is not None and per_reset is None:
                per_reset = M.n_property_initializers(env) - n0
            cmd, cmd_info = commands(z, a["attempt"], spec, i)
            kind = roles[(cell, i, a["attempt"])]
            rec.update({"cell": cell, "init_state": i, "n_property_initializers": n_props, "role_kind": kind,
                        "commands": cmd_info, "npz": npz})
            rec["ok"] = rec["ok"] and cmd_info["ok"] and len(cmd) == rec["T"]
            if write and arrays is not None and kind is not None:
                f = write_attempt(cell, res, spec, i, a, kind, arrays, cmd, cmd_info, npz, out)
                rec.update(f)
                files.append(f)
            checks.append(rec)
            print(f"{cell} init {i:02d} a{a['attempt']} {'S' if a['success'] else 'F'} T={rec['T']} {kind or '-'} "
                  f"scene {rec['scene_ok']} state {rec['state_max_diff']:.1e} eef {rec['eef_ok']} "
                  f"{'goal ' + str(rec['goal_ok']) if goals is not None else 'done ' + str(rec['done_ok'])} "
                  f"cmd {cmd_info['ok']} ({time.time() - t0:.0f}s)", flush=True)
    colour = None
    if render:  # the evaluation's colour fix (multi_attempt records the same two items in every result header)
        from libero_icl.eval_libero import render_mode

        colour = {"render": render_mode(), "texture_colorspace": M.texture_colorspaces(env)}
    env.close()
    summary = {"cell": cell, "spec": spec, "render": render, "attempts": len(checks), "ok": all(c["ok"] for c in checks),
               "max_state_diff": max(c["state_max_diff"] for c in checks),
               "n_property_initializers_after_construction": n0, "per_reset": per_reset,
               "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
               "gpu": os.environ.get("MUJOCO_EGL_DEVICE_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "libero_latent_version": M.VERSION, "model_code_version": M.git_describe(LL / "code_cf"),
               "colour": colour, "result_colour": {k: res[k] for k in ("render", "texture_colorspace")},
               "bytes": sum(f["bytes"] for f in files), "written": {k: sum(f["kind"] == k for f in files)
                                                                   for k in ("target", "context")},
               "checks": checks}
    if write:
        d = cell_dir(cell, out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "replay_check.json").write_text(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# index, check, thumbnails

def build_index(out: pathlib.Path = OUT) -> dict:
    """data/e51/index.json: the scenes of e51_index.json with the written directory (or None) of every attempt."""
    src = load(INDEX)
    replay = {c: load(cell_dir(c, out) / "replay_check.json") for c in data_cells()}
    written = {(r["cell"], r["init_state"], r["attempt"]): r for v in replay.values() for r in v["checks"]}
    prompts = {c: load(C.result_path(c))["prompt"] for c in data_cells()}
    scenes = []
    for e in src["scenes"]:
        if e["init_state"] >= 35 or e["split"] not in ("train", "val"):
            raise RuntimeError(f"{e['scene_id']}: not a training or validation scene")
        att = []
        for a in e["attempts"]:
            r = written[(a["cell"], e["init_state"], a["attempt"])]
            d = r.get("dir")
            if d is not None:
                meta = load(out / d / "meta.json")
                if (meta["success"], meta["scene"], meta["init_state"], meta["cell"]) != (a["success"], e["scene"],
                                                                                         e["init_state"], a["cell"]):
                    raise RuntimeError(f"{d}: meta disagrees with the index")
            row = {k: a[k] for k in a if k not in ("npz", "prefix")}
            row.update({"dir": d, "kind": r.get("kind"), "length": r["T"]})
            att.append(row)
        x = {k: v for k, v in e.items() if k != "attempts"}
        x["attempts"] = att
        x["prompt"] = "" if e["kind"] == "l1" else prompts[e["attempts"][0]["cell"]]
        scenes.append(x)
    idx = {"source": str(INDEX.relative_to(LL)), "splits": src["splits"], "train_thetas": src["train_thetas"],
           "time_utc": time.strftime("%F %T", time.gmtime()), "scenes": scenes,
           "note": "init states 0-29 train, 30-34 val (probes only); test init states 35-49 are never in this data. "
                   "L1: hidden.<g>.targets are attempt positions, failures {attempt, kind, completed, end_step}; "
                   "L2: targets / failures are attempt positions; theta_deg is the signed scene angle."}
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(idx, indent=1))
    return idx


def check(out: pathlib.Path = OUT) -> dict:
    """outputs/report/e51_data_check.json"""
    idx = load(out / "index.json")
    cnt = load(COUNTS)
    replay = {c: load(cell_dir(c, out) / "replay_check.json") for c in data_cells()}
    checks = [r for v in replay.values() for r in v["checks"]]
    # written data, counted from the index
    mine: dict = {}
    for sp in ("train", "val"):
        sc = [e for e in idx["scenes"] if e["split"] == sp]
        l1 = [e for e in sc if e["kind"] == "l1"]
        l2 = [e for e in sc if e["kind"] == "l2"]
        l1t = [a for e in l1 for a in e["attempts"] if a["kind"] == "target"]
        l2t = [a for e in l2 for a in e["attempts"] if a["kind"] == "target"]
        l2c = [a for e in l2 for a in e["attempts"] if a["kind"] == "context"]
        l1c = [a for e in l1 for a in e["attempts"] if a["kind"] == "context"]
        l2h = [e["attempts"][j] for e in l2 if e["failures"] for j in e["targets"]]
        mine[sp] = {"l1_target_attempts": len(l1t), "l1_target_frames": sum(a["length"] for a in l1t),
                    "l2_target_attempts": len(l2t), "l2_target_frames": sum(a["length"] for a in l2t),
                    "l2_b0_failures": len(l2c), "l1_none_attempts": len(l1c),
                    "l2_scenes_with_failure": sum(bool(e["failures"]) for e in l2),
                    "l2_history_target_frames": sum(a["length"] for a in l2h),
                    "init_states": [min(e["init_state"] for e in sc), max(e["init_state"] for e in sc)]}
    # the same from e51_counts.json (python -m e51_index)
    ref = {}
    for sp in ("train", "val"):
        l1 = [z for g in cnt["l1"][sp].values() for z in g.values()]
        l2 = [v["pooled"] for v in cnt["l2"][sp].values()]
        ref[sp] = {"l1_target_attempts": sum(z["target_attempts"] for z in l1),
                   "l1_target_frames": sum(z["target_policy_steps"] for z in l1),
                   "l2_target_attempts": sum(z["target_attempts"] for z in l2),
                   "l2_target_frames": sum(z["target_policy_steps"] for z in l2),
                   "l2_b0_failures": sum(z["failure_attempts"] for z in l2),
                   "l2_scenes_with_failure": sum(z["with_failure"] for z in l2)}
    agree = {sp: {k: mine[sp][k] == v for k, v in ref[sp].items()} for sp in ref}
    att_ref = sum(cnt["attempts"][sp][k] for sp in ("train", "val") for k in ("l1", "l2"))
    steps_ref = sum(cnt["attempts"][sp][k] for sp in ("train", "val") for k in ("l1_policy_steps", "l2_policy_steps"))
    all_att = [a for e in idx["scenes"] for a in e["attempts"] if a["kind"] is not None]
    size = {"total_bytes": E7.du(out),
            "target_bytes": sum(E7.du(out / a["dir"]) for a in all_att if a["kind"] == "target"),
            "context_bytes": sum(E7.du(out / a["dir"]) for a in all_att if a["kind"] == "context")}
    size["total_GB"] = round(size["total_bytes"] / 1e9, 2)
    colour_ok = all(v["colour"] == v["result_colour"] and v["colour"]["render"] == "colorspace_linear"
                    for v in replay.values())
    good = (LL / "logs/m0/egl_good_gpus.txt").read_text().split()
    gpus = {c: (v["gpu"], v["cuda_visible_devices"]) for c, v in replay.items()}
    cmd = [r["commands"] for r in checks]
    l2_rot = [x["max_rotated_minus_executed"] for x in cmd if x["max_rotated_minus_executed"] is not None]
    rep = {
        "time_utc": time.strftime("%F %T", time.gmtime()),
        "method": "numpy generator state of the npz + property-initializer list length, env.reset(), set_init_state; "
                  "settle steps; saved executed actions; L1 goal steps instead of done (lib/e51_data.py docstring)",
        "replay": {"attempts": len(checks), "expected": att_ref, "ok": sum(c["ok"] for c in checks),
                   "policy_steps": sum(c["T"] for c in checks), "policy_steps_expected": steps_ref,
                   "scene_ok": sum(c["scene_ok"] for c in checks), "np_rng_ok": sum(c["np_rng_ok"] for c in checks),
                   "T_ok": sum(c["T_ok"] for c in checks), "state_ok": sum(c["state_ok"] for c in checks),
                   "within_e71_tolerance": sum(c["within_e71_tolerance"] for c in checks),
                   "max_state_diff": max(c["state_max_diff"] for c in checks), "tolerance": STATE_TOL,
                   "eef_ok": sum(c["eef_ok"] for c in checks),
                   "l2_attempts": sum(c["done_ok"] is not None for c in checks),
                   "l2_done_ok": sum(bool(c["done_ok"]) for c in checks if c["done_ok"] is not None),
                   "l1_attempts": sum(c["goal_ok"] is not None for c in checks),
                   "l1_goal_ok": sum(bool(c["goal_ok"]) for c in checks if c["goal_ok"] is not None),
                   "l1_goal_first_step_ok": sum(bool(c.get("goal_first_step_ok")) for c in checks),
                   "rendered": all(v["render"] for v in replay.values()),
                   "hosts": sorted({v["host"] for v in replay.values()}),
                   "gpus": gpus, "gpus_render_checked": all(g == cv and g in good for g, cv in gpus.values()),
                   "colour_fix_same_as_results": colour_ok,
                   "versions": sorted({(v["libero_latent_version"], v["model_code_version"]) for v in replay.values()}),
                   "per_cell": {c: {k: v[k] for k in ("attempts", "ok", "max_state_diff", "seconds", "per_reset",
                                                      "n_property_initializers_after_construction", "written", "bytes")}
                                for c, v in replay.items()},
                   "failed": [{k: c.get(k) for k in ("cell", "init_state", "attempt", "scene_ok", "state_max_diff",
                                                     "eef_ok", "done_ok", "goal_ok")} for c in checks if not c["ok"]]},
        "commands": {"l1_equal_executed": sum(bool(x["executed_equal"]) for x in cmd if x["executed_equal"] is not None),
                     "l1_attempts": sum(x["executed_equal"] is not None for x in cmd),
                     "l2_attempts": len(l2_rot), "l2_max_rotated_minus_executed": max(l2_rot, default=None),
                     "l2_within_tolerance": sum(x < CMD_TOL for x in l2_rot), "tolerance": CMD_TOL,
                     "float32_rounding_max": max(x["float32_rounding_max"] for x in cmd),
                     "float32_rounding_max_compensated": max((x["float32_rounding_max"] for x in cmd
                                                              if x["source"].startswith("rotate")), default=None),
                     "float32_rounding_max_uncompensated": max((x["float32_rounding_max"] for x in cmd
                                                                if not x["source"].startswith("rotate")), default=None)},
        "counts": mine, "expected_from_e51_counts": ref, "agree": agree,
        "max_init_state": max(e["init_state"] for e in idx["scenes"]),
        "size": size, "within_70GB": size["total_bytes"] <= 70e9,
    }
    rep["ok"] = (rep["replay"]["ok"] == rep["replay"]["attempts"] == att_ref
                 and rep["replay"]["policy_steps"] == steps_ref
                 and all(all(v.values()) for v in agree.values()) and rep["within_70GB"] and colour_ok
                 and rep["replay"]["rendered"] and rep["replay"]["gpus_render_checked"] and rep["max_init_state"] < 35
                 and rep["commands"]["l1_equal_executed"] == rep["commands"]["l1_attempts"]
                 and rep["commands"]["l2_within_tolerance"] == rep["commands"]["l2_attempts"]
                 and not any(v.endswith("-dirty") for pair in rep["replay"]["versions"] for v in pair))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "e51_data_check.json").write_text(json.dumps(rep, indent=1))
    return rep


def thumbs(out: pathlib.Path = OUT, picks=(("l1", "bowl", "stove"), ("l1", "switch", "drawer"), ("l2", "TS1", 25),
                                           ("l2", "TO2", 31))) -> list[str]:
    """Frames 0, 1/4, 1/2, 3/4 and the last of the first training target trajectory of each pick (L1 group / hidden
    goal, L2 task / angle), top row the agent view, bottom row the wrist view -> outputs/report/e51_thumbs/."""
    from PIL import Image

    idx = load(out / "index.json")
    dest = REP / "e51_thumbs"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for kind, a, b in picks:
        if kind == "l1":
            e = next(e for e in idx["scenes"] if e["kind"] == "l1" and e["group"] == a and e["split"] == "train")
            att = e["attempts"][e["hidden"][b]["targets"][0]]
        else:
            e = next(e for e in idx["scenes"] if e["kind"] == "l2" and e["task"] == a and e["theta_abs"] == b
                     and e["split"] == "train")
            att = e["attempts"][e["targets"][0]]
        d = out / att["dir"]
        top, wrist = np.load(d / "top_image.npy", mmap_mode="r"), np.load(d / "wrist_image.npy", mmap_mode="r")
        T = len(top)
        sel = sorted({0, T // 4, T // 2, 3 * T // 4, T - 1})
        sheet = Image.new("RGB", (224 * len(sel), 448), "white")
        for c, s in enumerate(sel):
            sheet.paste(Image.fromarray(np.asarray(top[s])), (224 * c, 0))
            sheet.paste(Image.fromarray(np.asarray(wrist[s])), (224 * c, 224))
        name = dest / f"{att['dir'].replace('/', '_')}_steps_{'_'.join(map(str, sel))}.png"
        sheet.save(name)
        written.append(str(name.relative_to(LL)))
    return written


def policy_check(cell: str, init_state: int, attempt: int) -> dict:
    """The rendered frames are what B0 saw (e71_data.policy_check for an E5.1 cell): replay attempt k >= 2 (its policy
    key is known: attempt_seed), give B0 (config b0, checkpoint 29999, bf16, as in the evaluation) the replayed inputs
    and the run's prompt at every query step (every 5 steps) and compare its 5 actions with the saved
    aK_actions_policy (the policy's output before any compensation). Equal actions at every query mean equal inputs.
    One GPU (EGL rendering + model). Scenes with open / close / turnon / turnoff init conditions (TS2): init state 0
    only, as e71_data.policy_check."""
    import jax

    import multi_attempt as M
    from contextflow.policy import ContextFlowPolicy
    from eicl.cf_colorspace_eval import patch_texture_colorspace
    from libero_icl import common

    if attempt < 2:
        raise ValueError("attempt 1 draws from the evaluation's running policy stream; use k >= 2")
    patch_texture_colorspace()
    spec = cell_spec(cell)
    res = load(C.result_path(cell))
    suite = common.get_suite(res["suite"])
    task = suite.get_task(res["task_id"])
    tr = res["trials"][init_state]
    a = tr["attempts"][attempt - 1]
    assert (tr["init_state"], a["attempt"]) == (init_state, attempt)
    z = np.load(C.result_path(cell).parent / tr["states_file"])
    env = E7.make_env(task, True, seed=res["env_seed"])
    n0 = M.n_property_initializers(env)
    if n0 and init_state != 0:
        raise ValueError(f"{cell} has open / close / turnon / turnoff init conditions: use init state 0")
    goals = None
    if spec["kind"] == "l1":
        goals = {c["key"]: c["goal"] for c in latent.resolve_group(spec["group"])["candidates"]}
    pol = ContextFlowPolicy(res["config"], res["checkpoint"], seed=res["env_seed"])
    pol._rng = jax.random.key(M.attempt_seed(res["suite"], res["task_id"], init_state, attempt))
    rec, arrays = replay_attempt(env, z, a, suite.get_task_init_states(res["task_id"])[init_state], n0, True, goals)
    saved = z[f"a{attempt}_actions_policy"]
    rows = []
    for s in range(0, len(saved), 5):
        acts, _ = pol.infer(arrays["top"][s], arrays["wrist"][s], arrays["state"][s], res["prompt"])
        got = np.asarray(acts[:5], dtype=np.float64)
        want = saved[s: s + 5]
        rows.append(float(np.max(np.abs(got[: len(want)] - want))))
    env.close()
    out = {"cell": cell, "init_state": init_state, "attempt": attempt, "success": bool(a["success"]),
           "steps": a["steps"], "prompt": res["prompt"], "replay_ok": rec["ok"], "queries": len(rows),
           "queries_equal": sum(r == 0.0 for r in rows), "max_abs_action_diff": max(rows),
           "host": os.uname().nodename, "gpu": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
           "libero_latent_version": M.VERSION, "model_code_version": M.git_describe(LL / "code_cf")}
    out["ok"] = rec["ok"] and out["queries_equal"] == out["queries"]
    return out


# ----------------------------------------------------------------------------------------------------------------------

def run(cells: list[str], gpus: list[str], per_gpu: int, render: bool) -> None:
    """One process per cell, at most per_gpu per GPU; a cell with a replay_check.json is done."""
    LOGS.mkdir(parents=True, exist_ok=True)
    todo = []
    for c in cells:
        if (cell_dir(c) / "replay_check.json").exists():
            print(f"{c}: done, skipped", flush=True)
            continue
        shutil.rmtree(cell_dir(c), ignore_errors=True)  # partial output of an interrupted run
        todo.append(c)
    slots = {(g, s): None for s in range(per_gpu) for g in gpus}
    while todo or any(v is not None for v in slots.values()):
        for key, v in slots.items():
            if v is not None and v[1].poll() is not None:
                print(f"{time.strftime('%F %T', time.gmtime())} {v[0]} exited {v[1].returncode} (GPU {key[0]})", flush=True)
                slots[key] = None
        for key in sorted(slots, key=lambda k: (k[1], k[0])):
            if slots[key] is None and todo:
                c = todo.pop(0)
                g = key[0]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g, PYTHONDONTWRITEBYTECODE="1")
                log = open(LOGS / f"{c.replace('/', '_')}.log", "a")
                p = subprocess.Popen([sys.executable, "-m", "e51_data", "cell", "--cell", c, "--render", str(int(render))],
                                     env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     cwd=str(LL / "code_cf"))
                slots[key] = (c, p)
                print(f"{time.strftime('%F %T', time.gmtime())} {c} -> GPU {g} slot {key[1]} (pid {p.pid})", flush=True)
        time.sleep(5)
    print(f"{time.strftime('%F %T', time.gmtime())} all cells done", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "cell", "index", "check", "thumbs", "policycheck"])
    p.add_argument("--cell", default=None)
    p.add_argument("--cells", default=None)
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--attempt", type=int, default=2)
    p.add_argument("--gpus", default=None, help="default: logs/m0/egl_good_gpus.txt")
    p.add_argument("--per_gpu", type=int, default=3)
    p.add_argument("--render", type=int, default=1)
    p.add_argument("--write", type=int, default=1)
    p.add_argument("--summary", default=None, help="cell / policycheck: also write the result here")
    p.add_argument("--out", default=None, help="cell: data directory (default data/e51); for smoke tests")
    p.add_argument("--max_inits", type=int, default=None, help="cell: only init states 0..max_inits-1 (smoke tests)")
    a = p.parse_args(argv)
    if a.cmd == "cell":
        s = replay_cell(a.cell, render=bool(a.render), write=bool(a.write) and bool(a.render),
                        out=pathlib.Path(a.out) if a.out else OUT, max_inits=a.max_inits)
        if a.summary:
            pathlib.Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.summary).write_text(json.dumps(s, indent=1))
        print(json.dumps({k: v for k, v in s.items() if k != "checks"}), flush=True)
        sys.exit(0 if s["ok"] else 1)
    if a.cmd == "run":
        cells = a.cells.split(",") if a.cells else data_cells()
        gpus = (a.gpus or (LL / "logs/m0/egl_good_gpus.txt").read_text()).split()
        run(cells, gpus, a.per_gpu, bool(a.render))
    elif a.cmd == "index":
        idx = build_index()
        print(f"{len(idx['scenes'])} scenes", flush=True)
    elif a.cmd == "check":
        r = check()
        print(json.dumps(r, indent=1, default=str)[:6000], flush=True)
        sys.exit(0 if r["ok"] else 1)
    elif a.cmd == "thumbs":
        print("\n".join(thumbs()))
    elif a.cmd == "policycheck":
        r = policy_check(a.cell, a.init, a.attempt)
        if a.summary:
            pathlib.Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.summary).write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
