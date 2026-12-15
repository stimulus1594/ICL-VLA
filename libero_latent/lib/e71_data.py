"""E7.1 data (GOAL_e71.md sections 1.1 and 4): replay B0's E0.4 attempts on the 10 LIBERO-90 tasks (init states 0-29)
open loop, render what the policy saw, check the replay against the saved states, write the training data.

  python -m e71_data run [--tasks 6,11,...] [--gpus "0 1 2 3 4 5 7"] [--render 1]   one process per task (in parallel)
  python -m e71_data task --task 6 [--render 1] [--write 1] [--out DIR] [--max_inits N]   one task (what `run` starts)
  python -m e71_data index        data/e71/index.json (scenes, classes, splits, attempts, files)
  python -m e71_data check        outputs/report/e71_data_check.json (replay checks, counts vs the E0.4 results, sizes)
  python -m e71_data thumbs       outputs/report/e71_thumbs/*.png (frames of 2 target trajectories)
  python -m e71_data xmlcheck --task 6 --init 0 --attempt 1   the task book's model_xml rebuild vs the saved states
                                  (CPU) -> outputs/report/e71_xml_reset_check.json
  python -m e71_data policycheck --task 6 [--init 0] [--attempt 2] [--summary FILE]   B0 on the replayed frames of one
                                  attempt gives the saved policy actions (one GPU; see policy_check)

Scene rebuild. The evaluation's env is rebuilt as in the evaluation (common.make_env: 256 x 256, texture colour fix,
env seed 7). The task book's way, env.reset_from_xml_string(model_xml), does not give the same scene: MuJoCo writes the
XML with 6 significant digits, so the fixtures move by up to ~5e-7 m (task 6 init 0: scene hash differs, state 3.4e-5
off after the settle steps, 3.4 after 400 steps). Instead every attempt's reset is redone exactly as the runner did it
(lib/multi_attempt.py run_scene): the global numpy generator is set to the state saved in the npz
(np_rng_before_reset, np_rng_pos_gauss; the same for all attempts of an init state) and LIBERO's
object_property_initializers list is truncated to the length it had at that reset in the evaluation (n0 + c * i for init
state i: n0 after the env's construction, c entries added per reset; scenes without open / close / turnon / turnoff init
conditions have none), then env.reset() and set_init_state(init_state). The init states of each task are replayed in
order 0..29, attempts 1..4, in one env, like the evaluation.
Then the 10 settle steps with the dummy action and the saved executed actions step by step; the observation before
policy step s is the one env.step returned (the policy's input at that step: common.obs_to_images, obs_to_state).
Checks per attempt: scene hash == the result file's; simulation state before every policy step and after the last ==
the saved aK_states (max |diff| < 1e-8); end effector == eef_path (rounded to 5 decimals as recorded); `done` exactly at
the last step of a success and never in a failure.

Written per attempt (data/e71/task_XX/init_YY/aK/, LIBERO-90 task ids):
  success (kind "target"):  top_image.npy, wrist_image.npy [T, 224, 224, 3] uint8, state.npy [T, 8] float32,
                            actions.npy [T, 7] float32 (executed), meta.json
  failure (kind "context"): top_image.npy, wrist_image.npy [8, ...] at uniform_indices(T, 8), state.npy, actions.npy
                            (whole attempt), meta.json with frame_index
T = number of policy steps (settle steps not included). Per task: task_XX/replay_check.json.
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

LL = pathlib.Path(os.environ.get("LL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/libero_latent"))
E04_DIR = LL / "outputs/eval/e04/k4/libero_90"
OUT = LL / "data/e71"
REP = LL / "outputs/report"
SPLITS = {"train": list(range(0, 27)), "val": list(range(27, 30)), "test": list(range(30, 50))}
STATE_TOL = 1e-8


def split_of(init_state: int) -> str:
    return next(k for k, v in SPLITS.items() if init_state in v)


def selected_tasks() -> list[int]:
    return [int(t) for t in json.loads((REP / "e04_selection.json").read_text())["selected"]]


def load_result(task_id: int) -> dict:
    return json.loads((E04_DIR / f"task_{task_id:02d}.json").read_text())


def scene_class(attempts: list[dict]) -> str:
    n = sum(a["success"] for a in attempts)
    return "always_fail" if n == 0 else ("always_success" if n == len(attempts) else "mixed")


def np_state(z) -> tuple:
    pg = z["np_rng_pos_gauss"]
    return ("MT19937", np.asarray(z["np_rng_before_reset"], dtype=np.uint32), int(pg[0]), int(pg[1]), float(pg[2]))


def make_env(task, render: bool, seed: int = 7):
    from libero_icl import common

    if render:
        return common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=seed)
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(seed)
    return env


def _save_dir(final: pathlib.Path, arrays: dict, meta: dict) -> int:
    """Write the arrays as .npy and meta.json into final (via a temporary directory); returns the bytes written."""
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k, v in arrays.items():
        np.save(tmp / f"{k}.npy", v)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    size = sum(f.stat().st_size for f in tmp.iterdir())
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return size


def replay_attempt(env, z, a: dict, init_state, n_props: int | None, render: bool) -> tuple[dict, dict | None]:
    """Redo one attempt (see the module docstring) -> (check record, arrays or None without rendering)."""
    import multi_attempt as M
    from libero_icl import common

    k = a["attempt"]
    states = z[f"a{k}_states"]
    acts = z[f"a{k}_actions_executed"]
    T = len(acts)
    np.random.set_state(np_state(z))
    rng_ok = M.np_state_digest(np.random.get_state()) == a["np_rng_before_reset"]
    M.truncate_property_initializers(env, n_props)
    env.reset()
    obs = env.set_init_state(init_state)
    scene = M.scene_digest(env)
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, done, _ = env.step(common.DUMMY_ACTION)
    tops, wrists, st, eef = [], [], [], [M.eef_pos(obs)]
    diffs = []
    done_at = []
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
    final = float(np.max(np.abs(env.env.sim.get_state().flatten() - states[T])))
    rec_eef = np.asarray(a["eef_path"], dtype=float)
    mine = np.asarray([M._r(p) for p in eef], dtype=float)
    eef_ok = mine.shape == rec_eef.shape and bool(np.array_equal(mine, rec_eef))
    want_done = [T - 1] if a["success"] else []
    rec = {"attempt": k, "success": bool(a["success"]), "steps": a["steps"], "T": T,
           "T_ok": T == (a["steps"] + 1 if a["success"] else a["steps"]) and len(states) == T + 1,
           "np_rng_ok": rng_ok, "scene": scene, "scene_ok": scene == a["scene"],
           "state_max_diff": max(diffs + [final]), "state_ok": max(diffs + [final]) < STATE_TOL,
           "eef_ok": eef_ok, "eef_max_diff": float(np.max(np.abs(mine - rec_eef))) if mine.shape == rec_eef.shape else None,
           "done_steps": done_at[:5], "done_ok": done_at == want_done}
    rec["ok"] = all(rec[x] for x in ("T_ok", "np_rng_ok", "scene_ok", "state_ok", "eef_ok", "done_ok"))
    arrays = None
    if render:
        arrays = {"top": np.stack(tops), "wrist": np.stack(wrists), "state": np.stack(st).astype(np.float32),
                  "actions": np.asarray(acts, dtype=np.float32)}
        if not np.array_equal(arrays["actions"].astype(np.float64), acts):
            raise RuntimeError("executed actions are not exactly float32")
    return rec, arrays


def write_attempt(out_task: pathlib.Path, res: dict, init_state: int, a: dict, arrays: dict, npz_rel: str) -> dict:
    from contextflow.data import uniform_indices

    T = len(arrays["actions"])
    d = out_task / f"init_{init_state:02d}" / f"a{a['attempt']}"
    meta = {"kind": "target" if a["success"] else "context", "suite": res["suite"], "task_id": res["task_id"],
            "task_name": res["task_name"], "prompt": res["prompt"], "init_state": init_state, "attempt": a["attempt"],
            "success": bool(a["success"]), "steps": a["steps"], "length": T, "scene": a["scene"],
            "split": split_of(init_state), "source_states": npz_rel,
            "source_result": str((E04_DIR / f"task_{res['task_id']:02d}.json").relative_to(LL))}
    if a["success"]:
        files = {"top_image": arrays["top"], "wrist_image": arrays["wrist"], "state": arrays["state"],
                 "actions": arrays["actions"]}
    else:
        fi = uniform_indices(T, 8)
        meta["frame_index"] = [int(x) for x in fi]
        files = {"top_image": arrays["top"][fi], "wrist_image": arrays["wrist"][fi], "state": arrays["state"],
                 "actions": arrays["actions"]}
    size = _save_dir(d, files, meta)
    return {"dir": str(d.relative_to(out_task.parent)), "bytes": size, "kind": meta["kind"]}


def replay_task(task_id: int, *, render: bool, write: bool, out: pathlib.Path = OUT, max_inits: int | None = None) -> dict:
    """Every attempt of init states 0..29 (0..max_inits-1) of one task, in the evaluation's order."""
    import multi_attempt as M
    from libero_icl import common

    if render:
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    res = load_result(task_id)
    suite = common.get_suite(res["suite"])
    task = suite.get_task(task_id)
    bench_inits = suite.get_task_init_states(task_id)
    env = make_env(task, render, seed=res["env_seed"])
    n0 = M.n_property_initializers(env)
    per_reset = None
    out_task = out / f"task_{task_id:02d}"
    t0 = time.time()
    checks, files = [], []
    trials = res["trials"] if max_inits is None else res["trials"][:max_inits]
    if [tr["init_state"] for tr in trials] != list(range(len(trials))):
        raise RuntimeError(f"task {task_id}: init states are not 0, 1, ... in order")
    for tr in trials:
        i = tr["init_state"]
        z = np.load(E04_DIR / tr["states_file"])
        if not np.array_equal(z["init_state"], np.asarray(bench_inits[i], dtype=np.float64)):
            raise RuntimeError(f"task {task_id} init {i}: saved init_state differs from the benchmark's")
        for a in tr["attempts"]:
            n_props = None if n0 is None else n0 + (per_reset or 0) * i
            rec, arrays = replay_attempt(env, z, a, bench_inits[i], n_props, render)
            if n0 is not None and per_reset is None:
                per_reset = M.n_property_initializers(env) - n0
            rec.update({"task": task_id, "init_state": i, "n_property_initializers": n_props})
            if write and arrays is not None:
                f = write_attempt(out_task, res, i, a, arrays, tr["states_file"])
                rec.update(f)
                files.append(f)
            checks.append(rec)
            print(f"task {task_id:02d} init {i:02d} a{a['attempt']} {'S' if a['success'] else 'F'} T={rec['T']} "
                  f"scene {rec['scene_ok']} state {rec['state_max_diff']:.1e} eef {rec['eef_ok']} done {rec['done_ok']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    colour = None
    if render:  # the evaluation's colour fix (multi_attempt records the same two items in every result header)
        from libero_icl.eval_libero import render_mode

        colour = {"render": render_mode(), "texture_colorspace": M.texture_colorspaces(env)}
    env.close()
    summary = {"task": task_id, "task_name": res["task_name"], "render": render, "attempts": len(checks),
               "ok": all(c["ok"] for c in checks), "max_state_diff": max(c["state_max_diff"] for c in checks),
               "n_property_initializers_after_construction": n0, "per_reset": per_reset,
               "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
               "gpu": os.environ.get("MUJOCO_EGL_DEVICE_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "libero_latent_version": M.VERSION, "colour": colour,
               "bytes": sum(f["bytes"] for f in files), "checks": checks}
    if write:
        out_task.mkdir(parents=True, exist_ok=True)
        (out_task / "replay_check.json").write_text(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# index, check, thumbnails

def build_index(out: pathlib.Path = OUT) -> dict:
    scenes = []
    tasks = selected_tasks()
    for t in tasks:
        res = load_result(t)
        for tr in res["trials"]:
            i = tr["init_state"]
            att = []
            for a in tr["attempts"]:
                d = out / f"task_{t:02d}" / f"init_{i:02d}" / f"a{a['attempt']}"
                meta = json.loads((d / "meta.json").read_text())
                if (meta["success"], meta["scene"], meta["init_state"]) != (a["success"], a["scene"], i):
                    raise RuntimeError(f"{d}: meta disagrees with the result file")
                att.append({"attempt": a["attempt"], "success": bool(a["success"]), "kind": meta["kind"],
                            "length": meta["length"], "steps": a["steps"], "dir": str(d.relative_to(out))})
            scenes.append({"task": t, "init_state": i, "split": split_of(i), "class": scene_class(tr["attempts"]),
                           "scene": tr["attempts"][0]["scene"], "prompt": res["prompt"], "task_name": res["task_name"],
                           "attempts": att})
    idx = {"source": str(E04_DIR.relative_to(LL)), "tasks": tasks,
           "splits": {k: [v[0], v[-1]] for k, v in SPLITS.items()}, "scenes": scenes,
           "note": "test split (init states 30-49) is not part of E0.4 and never in this data"}
    (out / "index.json").write_text(json.dumps(idx, indent=1))
    return idx


def du(path: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def check(out: pathlib.Path = OUT) -> dict:
    """outputs/report/e71_data_check.json"""
    idx = json.loads((out / "index.json").read_text())
    tasks = idx["tasks"]
    replay = {t: json.loads((out / f"task_{t:02d}" / "replay_check.json").read_text()) for t in tasks}
    # counts recomputed from the E0.4 result files
    e04 = {"scenes": 0, "classes": {"always_fail": 0, "mixed": 0, "always_success": 0}, "successes": 0, "failures": 0,
           "success_steps": 0, "mixed_successes": 0, "mixed_failures": 0, "cum4": 0}
    for t in tasks:
        for tr in load_result(t)["trials"]:
            a = tr["attempts"]
            c = scene_class(a)
            e04["scenes"] += 1
            e04["classes"][c] += 1
            e04["cum4"] += any(x["success"] for x in a)
            for x in a:
                if x["success"]:
                    e04["successes"] += 1
                    e04["success_steps"] += x["steps"] + 1
                    e04["mixed_successes"] += c == "mixed"
                else:
                    e04["failures"] += 1
                    e04["mixed_failures"] += c == "mixed"
    e04["cumulative_4"] = e04["cum4"] / e04["scenes"]
    # counts of the written data
    by_split = {}
    for s in ("train", "val"):
        sc = [x for x in idx["scenes"] if x["split"] == s]
        att = [a for x in sc for a in x["attempts"]]
        by_split[s] = {"scenes": len(sc), "init_states": sorted({x["init_state"] for x in sc}),
                       "classes": {c: sum(x["class"] == c for x in sc) for c in e04["classes"]},
                       "targets": sum(a["kind"] == "target" for a in att),
                       "target_frames": sum(a["length"] for a in att if a["kind"] == "target"),
                       "contexts": sum(a["kind"] == "context" for a in att),
                       "context_frames_stored": 8 * sum(a["kind"] == "context" for a in att),
                       "targets_in_mixed": sum(a["kind"] == "target" for x in sc if x["class"] == "mixed"
                                               for a in x["attempts"]),
                       "contexts_in_mixed": sum(a["kind"] == "context" for x in sc if x["class"] == "mixed"
                                                for a in x["attempts"])}
    all_att = [a for x in idx["scenes"] for a in x["attempts"]]
    data = {"scenes": len(idx["scenes"]),
            "classes": {c: sum(x["class"] == c for x in idx["scenes"]) for c in e04["classes"]},
            "successes": sum(a["kind"] == "target" for a in all_att), "failures": sum(a["kind"] == "context" for a in all_att),
            "success_frames": sum(a["length"] for a in all_att if a["kind"] == "target"),
            "mixed_successes": sum(a["kind"] == "target" for x in idx["scenes"] if x["class"] == "mixed" for a in x["attempts"]),
            "mixed_failures": sum(a["kind"] == "context" for x in idx["scenes"] if x["class"] == "mixed" for a in x["attempts"])}
    size = {"total_bytes": du(out),
            "target_bytes": sum(du(out / a["dir"]) for a in all_att if a["kind"] == "target"),
            "context_bytes": sum(du(out / a["dir"]) for a in all_att if a["kind"] == "context")}
    size["total_GB"] = round(size["total_bytes"] / 1e9, 2)
    agree = {"scenes": data["scenes"] == e04["scenes"], "classes": data["classes"] == e04["classes"],
             "successes": data["successes"] == e04["successes"], "failures": data["failures"] == e04["failures"],
             "success_frames": data["success_frames"] == e04["success_steps"],
             "mixed": (data["mixed_successes"], data["mixed_failures"]) == (e04["mixed_successes"], e04["mixed_failures"])}
    checks = [c for r in replay.values() for c in r["checks"]]
    # colour fix as in the evaluation: render mode and texture colour spaces equal to the E0.4 result header's
    colour = {str(t): {"replay": r["colour"], "e04": {k: load_result(t)[k] for k in ("render", "texture_colorspace")}}
              for t, r in replay.items()}
    colour_ok = all(v["replay"] == v["e04"] and v["e04"]["render"] == "colorspace_linear" for v in colour.values())
    gpus = {str(t): r["gpu"] for t, r in replay.items()}
    rep = {
        "time_utc": time.strftime("%F %T", time.gmtime()),
        "method": "numpy generator state of the npz + property-initializer list length, env.reset(), set_init_state; "
                  "settle steps; saved executed actions (lib/e71_data.py docstring)",
        "replay": {"attempts": len(checks), "ok": sum(c["ok"] for c in checks),
                   "scene_ok": sum(c["scene_ok"] for c in checks), "state_ok": sum(c["state_ok"] for c in checks),
                   "eef_ok": sum(c["eef_ok"] for c in checks), "done_ok": sum(c["done_ok"] for c in checks),
                   "np_rng_ok": sum(c["np_rng_ok"] for c in checks), "T_ok": sum(c["T_ok"] for c in checks),
                   "max_state_diff": max(c["state_max_diff"] for c in checks), "tolerance": STATE_TOL,
                   "rendered": all(r["render"] for r in replay.values()),
                   "hosts": sorted({r["host"] for r in replay.values()}),
                   "gpus": gpus, "no_render_on_gpu_6": "6" not in gpus.values(),
                   "colour": colour, "colour_fix_same_as_e04": colour_ok,
                   "versions": sorted({r["libero_latent_version"] for r in replay.values()}),
                   "per_task": {str(t): {k: r[k] for k in ("attempts", "ok", "max_state_diff", "seconds", "per_reset",
                                                           "n_property_initializers_after_construction")}
                                for t, r in replay.items()},
                   "failed": [{k: c[k] for k in ("task", "init_state", "attempt", "scene_ok", "state_max_diff", "eef_ok",
                                                 "done_ok")} for c in checks if not c["ok"]]},
        "e04_counts": e04, "data_counts": data, "agree_with_e04": agree, "by_split": by_split, "size": size,
        "within_40GB": size["total_bytes"] < 40e9,
    }
    rep["ok"] = (rep["replay"]["ok"] == rep["replay"]["attempts"] == 1200 and all(agree.values()) and rep["within_40GB"]
                 and colour_ok and rep["replay"]["no_render_on_gpu_6"] and rep["replay"]["rendered"]
                 and not any(v.endswith("-dirty") for v in rep["replay"]["versions"]))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "e71_data_check.json").write_text(json.dumps(rep, indent=1))
    return rep


def thumbs(picks=((6, None), (49, None)), out: pathlib.Path = OUT) -> list[str]:
    """Frames 0, 1/4, 1/2, 3/4 and the last of one target trajectory of each picked task (first training success),
    top row the agent view, bottom row the wrist view -> outputs/report/e71_thumbs/."""
    from PIL import Image

    idx = json.loads((out / "index.json").read_text())
    dest = REP / "e71_thumbs"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for t, _ in picks:
        a = next(a for x in idx["scenes"] if x["task"] == t and x["split"] == "train" for a in x["attempts"]
                 if a["kind"] == "target")
        d = out / a["dir"]
        top, wrist = np.load(d / "top_image.npy", mmap_mode="r"), np.load(d / "wrist_image.npy", mmap_mode="r")
        T = len(top)
        sel = sorted({0, T // 4, T // 2, 3 * T // 4, T - 1})
        sheet = Image.new("RGB", (224 * len(sel), 448), "white")
        for c, s in enumerate(sel):
            sheet.paste(Image.fromarray(np.asarray(top[s])), (224 * c, 0))
            sheet.paste(Image.fromarray(np.asarray(wrist[s])), (224 * c, 224))
        name = dest / f"task_{t:02d}_{a['dir'].replace('/', '_')}_steps_{'_'.join(map(str, sel))}.png"
        sheet.save(name)
        written.append(str(name.relative_to(LL)))
    return written


def xml_check(task_id: int = 6, init_state: int = 0, attempt: int = 1) -> dict:
    """The task book's rebuild (GOAL_e71.md section 1.1: reset from the saved model_xml, set_init_state, settle steps,
    the saved executed actions) against the saved states, next to the runner's reset used here (replay_attempt). CPU
    env without cameras (same physics). -> outputs/report/e71_xml_reset_check.json"""
    import multi_attempt as M
    from libero_icl import common

    res = load_result(task_id)
    suite = common.get_suite(res["suite"])
    task = suite.get_task(task_id)
    init = suite.get_task_init_states(task_id)[init_state]
    tr = res["trials"][init_state]
    a = tr["attempts"][attempt - 1]
    z = np.load(E04_DIR / tr["states_file"])
    states, acts = z[f"a{attempt}_states"], z[f"a{attempt}_actions_executed"]
    out = {"task": task_id, "init_state": init_state, "attempt": attempt, "saved_scene": a["scene"]}
    # 1. model_xml: env.reset(), reset_from_xml_string(model_xml), set_init_state, settle, actions
    env = make_env(task, False, seed=res["env_seed"])
    env.reset()
    ref_body_pos = None
    env.env.reset_from_xml_string(bytes(z["model_xml"]).decode())
    obs = env.set_init_state(init)
    xml_body_pos = np.array(env.env.sim.model.body_pos)
    scene = M.scene_digest(env)
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, done, _ = env.step(common.DUMMY_ACTION)
    diffs = []
    for s_ in range(len(acts)):
        diffs.append(float(np.max(np.abs(env.env.sim.get_state().flatten() - states[s_]))))
        obs, _, done, _ = env.step(acts[s_].tolist())
    diffs.append(float(np.max(np.abs(env.env.sim.get_state().flatten() - states[len(acts)]))))
    env.close()
    out["model_xml"] = {"scene": scene, "scene_ok": scene == a["scene"], "state_diff_first_policy_step": diffs[0],
                        "state_diff_max": max(diffs), "state_diff_last": diffs[-1],
                        "first_step_over_1e-8": next((i for i, x in enumerate(diffs) if x >= STATE_TOL), None)}
    # 2. the runner's reset (numpy state of the npz, property-initializer list as in the evaluation): replay_attempt
    env = make_env(task, False, seed=res["env_seed"])
    n0 = M.n_property_initializers(env)
    if n0 and init_state != 0:
        raise ValueError("use init state 0 for scenes with open / close / turnon / turnoff init conditions")
    rec, _ = replay_attempt(env, z, a, init, n0, False)
    ref_body_pos = np.array(env.env.sim.model.body_pos)
    env.close()
    out["runner_reset"] = {k: rec[k] for k in ("scene", "scene_ok", "state_max_diff", "state_ok", "eef_ok", "done_ok", "ok")}
    out["body_pos_max_abs_diff_m"] = float(np.max(np.abs(xml_body_pos - ref_body_pos)))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "e71_xml_reset_check.json").write_text(json.dumps(out, indent=1))
    return out


def policy_check(task_id: int, init_state: int, attempt: int) -> dict:
    """The rendered frames are what B0 saw: replay one attempt k >= 2 of E0.4 (its policy key is known:
    attempt_seed), give B0 (as in the evaluation: config b0, checkpoint 29999, bf16) the replayed inputs at every query
    step (every --replan_steps 5 steps, with the key reset to attempt_seed before the attempt) and compare its 5 actions
    with the saved aK_actions_policy. Equal actions at every query mean equal inputs. One GPU (EGL rendering + model)."""
    import jax

    import multi_attempt as M
    from contextflow.policy import ContextFlowPolicy
    from eicl.cf_colorspace_eval import patch_texture_colorspace
    from libero_icl import common

    if attempt < 2:
        raise ValueError("attempt 1 draws from the evaluation's running policy stream; use k >= 2")
    patch_texture_colorspace()
    res = load_result(task_id)
    suite = common.get_suite(res["suite"])
    task = suite.get_task(task_id)
    tr = res["trials"][init_state]
    a = tr["attempts"][attempt - 1]
    assert (tr["init_state"], a["attempt"]) == (init_state, attempt)
    z = np.load(E04_DIR / tr["states_file"])
    env = make_env(task, True, seed=res["env_seed"])
    n0 = M.n_property_initializers(env)
    if n0 and init_state != 0:  # the list would have to grow as in the evaluation (replay_task does that)
        raise ValueError(f"task {task_id} has open / close / turnon / turnoff init conditions: use init state 0")
    pol = ContextFlowPolicy(res["config"], res["checkpoint"], seed=res["env_seed"])
    pol._rng = jax.random.key(M.attempt_seed(res["suite"], task_id, init_state, attempt))
    rec, arrays = replay_attempt(env, z, a, suite.get_task_init_states(task_id)[init_state], n0, True)
    saved = z[f"a{attempt}_actions_policy"]
    rows = []
    for s in range(0, len(saved), 5):
        acts, _ = pol.infer(arrays["top"][s], arrays["wrist"][s], arrays["state"][s], res["prompt"])
        got = np.asarray(acts[:5], dtype=np.float64)
        want = saved[s: s + 5]
        rows.append(float(np.max(np.abs(got[: len(want)] - want))))
    env.close()
    out = {"task": task_id, "init_state": init_state, "attempt": attempt, "replay_ok": rec["ok"], "queries": len(rows),
           "queries_equal": sum(r == 0.0 for r in rows), "max_abs_action_diff": max(rows),
           "host": os.uname().nodename, "gpu": os.environ.get("MUJOCO_EGL_DEVICE_ID")}
    out["ok"] = rec["ok"] and out["queries_equal"] == out["queries"]
    return out


# ----------------------------------------------------------------------------------------------------------------------

def run(tasks: list[int], gpus: list[str], render: bool) -> None:
    logs = LL / "logs/e71/data"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for n, t in enumerate(tasks):
        if (OUT / f"task_{t:02d}" / "replay_check.json").exists():
            print(f"task {t:02d}: done, skipped", flush=True)
            continue
        shutil.rmtree(OUT / f"task_{t:02d}", ignore_errors=True)  # partial output of an interrupted run
        g = gpus[n % len(gpus)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g)
        log = open(logs / f"task_{t:02d}.log", "a")
        procs.append((t, g, subprocess.Popen([sys.executable, "-m", "e71_data", "task", "--task", str(t), "--render",
                                              str(int(render))], env=env, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, cwd=str(LL / "code_cf"))))
        print(f"{time.strftime('%F %T', time.gmtime())} task {t:02d} -> GPU {g} (pid {procs[-1][2].pid})", flush=True)
    for t, g, p in procs:
        rc = p.wait()
        print(f"{time.strftime('%F %T', time.gmtime())} task {t:02d} exited {rc}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "task", "index", "check", "thumbs", "policycheck", "xmlcheck"])
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--attempt", type=int, default=2)
    p.add_argument("--task", type=int)
    p.add_argument("--tasks", default=None)
    p.add_argument("--gpus", default=None, help="default: logs/m0/egl_good_gpus.txt")
    p.add_argument("--render", type=int, default=1)
    p.add_argument("--write", type=int, default=1)
    p.add_argument("--summary", default=None, help="task: also write the replay summary (with every check) here")
    p.add_argument("--out", default=None, help="task: data directory (default data/e71); for smoke tests")
    p.add_argument("--max_inits", type=int, default=None, help="task: only init states 0..max_inits-1 (smoke tests)")
    a = p.parse_args(argv)
    if a.cmd == "task":
        s = replay_task(a.task, render=bool(a.render), write=bool(a.write) and bool(a.render),
                        out=pathlib.Path(a.out) if a.out else OUT, max_inits=a.max_inits)
        if a.summary:
            pathlib.Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.summary).write_text(json.dumps(s, indent=1))
        print(json.dumps({k: v for k, v in s.items() if k != "checks"}), flush=True)
        sys.exit(0 if s["ok"] else 1)
    if a.cmd == "run":
        tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else selected_tasks()
        gpus = (a.gpus or (LL / "logs/m0/egl_good_gpus.txt").read_text()).split()
        run(tasks, gpus, bool(a.render))
    elif a.cmd == "index":
        idx = build_index()
        print(f"{len(idx['scenes'])} scenes", flush=True)
    elif a.cmd == "check":
        r = check()
        print(json.dumps({k: v for k, v in r.items() if k not in ("by_split",)}, indent=1)[:4000], flush=True)
    elif a.cmd == "thumbs":
        print("\n".join(thumbs()))
    elif a.cmd == "xmlcheck":
        print(json.dumps(xml_check(a.task if a.task is not None else 6, a.init, a.attempt if a.attempt else 1), indent=1))
    elif a.cmd == "policycheck":
        r = policy_check(a.task, a.init, a.attempt)
        if a.summary:
            pathlib.Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.summary).write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
