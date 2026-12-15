"""Simulator-verified re-arranged LIBERO demonstrations ("relayout" data).

Every source is one demonstration of a training task from the original LIBERO HDF5 files, replayed with the protocol of
libero_icl/regenerate.py (OpenVLA's regeneration, which produced the LeRobot data the models are trained on): env seed 0,
reset, set_init_state(states[0]), 10 settle steps, the raw actions without no-ops. The texture colour fix of
eicl.cf_colorspace_eval is applied, so frames match the training data (checked: mean |pixel difference| 1.4 / 255 to the
converted LeRobot episode of the same demonstration).

A layout mode moves objects horizontally right after set_init_state, with layout_test's code (layout_eval at tag
layout_m1: apply_moves, the spacing rule and the settle check), so the generated scenes obey the same rules as the
evaluation perturbations. Kinds (relayout/specs.py says which objects each task may move):
  shift  the target and the objects its description refers to move by d in one of 8 directions;
  place  the place object (plate, basket) moves alone;
  swap   the target and another object exchange their xy (each keeps its height and orientation).
A mode is fixed per task (same displacement, or same swap partner, for every source), so that two episodes of one mode
share a layout up to LIBERO's own init-state variation: this is what the "coupled" pairing control needs.

The executed trajectory is the source's, translated with the objects (MimicGen-style, translation only since no object
turns): the end-effector target is p_src(t) + o(t), where p_src is the source's EE path in the native replay and the
offset o(t) goes 0 -> d_T (target displacement) over the approach, stays d_T through grasp and lift, goes d_T -> d_P
(place displacement) during transport and stays d_P after release; lateral ramps get a small upward bump for clearance.
Action: a(t) = a_src(t) + (o(t+1) - o(t)) / G + KAPPA (p_src(t) + o(t) - p(t)) / G on the position part (G: measured
steady-state EE motion per unit action and step), rotation and gripper as in the source. With no move this reproduces
the native replay exactly. An episode is kept only if LIBERO reports success at its last step.

  python -m relayout.gen plan --tasks 120,121 --out_dir $RL_ROOT/data/relayout_v1
  python -m relayout.gen generate --tasks 120 --modes 0,1 --out_dir $RL_ROOT/data/relayout_v1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import socket
import time

import numpy as np

RAW_ROOT = "/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5"
G_STEADY = 0.0125  # m of EE motion per step per unit of position action, steady state (OSC_POSE kp 150, 20 Hz; measured 0.0127)
KAPPA = 0.25  # fraction of the EE position error corrected per step
LIFT = 0.04  # m above the grasp height that ends the lift phase
PRE_GRASP = 8  # the approach ramp is complete this many steps before the first close
Z_BUMP_MAX = 0.04  # m, upward clearance bump during a lateral ramp (0.4 x ramp length, at most this)
SHIFT_DISTANCES = (0.13, 0.10, 0.07)
PLACE_DISTANCES = (0.12, 0.08)
N_DIR = 8
MIN_PASS = 0.5  # a mode is used only if at least this fraction of the sources can take it


def _patch_render():
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()


def make_env(spec: dict):
    from libero_icl import common

    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    return task, common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=0)


def load_sources(task) -> list[dict]:
    import h5py

    from libero_icl.regenerate import is_noop

    suite_dir = task.problem_folder
    raw = h5py.File(pathlib.Path(RAW_ROOT) / suite_dir / f"{task.name}_demo.hdf5", "r")["data"]
    out = []
    for i, k in enumerate(sorted(raw.keys(), key=lambda k: int(k.split("_")[1]))):
        kept = []
        for a in raw[k]["actions"][()]:
            if is_noop(a, kept[-1] if kept else None):
                continue
            kept.append(a)
        out.append({"index": i, "key": k, "actions": np.asarray(kept, dtype=np.float64),
                    "init_state": np.asarray(raw[k]["states"][0], dtype=np.float64)})
    return out


def body_xy(env, name: str) -> np.ndarray:
    e = env.env
    return np.array(e.sim.data.body_xpos[e.obj_body_id[name]][:2], dtype=float)


def regen_obs(env):
    """The rest of LIBERO's regenerate_obs_from_state after sim.forward() (as layout_eval does after a move)."""
    env.check_success()
    env._post_process()
    env._update_observables(force=True)
    return env.env._get_observations()


def settle_steps(env, obs):
    from libero_icl import common

    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(common.DUMMY_ACTION)
    return obs


def phases(actions: np.ndarray, P: np.ndarray) -> dict | None:
    """Gripper phases of a source: first close tc, release tr, end of lift tl, end of the approach ramp ta, end of the
    transport ramp tp (indices into the action sequence; P[t] is the EE position before action t)."""
    g = actions[:, 6]
    close = [t for t in range(len(g)) if g[t] > 0 and (t == 0 or g[t - 1] <= 0)]
    if not close:
        return None
    tc = close[0]
    rel = [t for t in range(tc + 1, len(g)) if g[t] < 0 and g[t - 1] > 0]
    tr = rel[0] if rel else len(g) - 1
    zc = P[tc, 2]
    lift = [t for t in range(tc, tr) if P[t, 2] > zc + LIFT]
    tl = lift[0] if lift else min(tc + 15, tr)
    ta = max(1, tc - PRE_GRASP)
    tp = tl + max(1, int(round(0.75 * (tr - tl))))
    return {"tc": tc, "tr": tr, "tl": tl, "ta": ta, "tp": tp}


def _smooth(r: float) -> float:
    r = min(max(r, 0.0), 1.0)
    return r * r * (3 - 2 * r)


def offset_schedule(T: int, ph: dict, d_t, d_p) -> np.ndarray:
    """o[t], t = 0..T: EE offset from the source path (see the module docstring)."""
    d_t3 = np.array([d_t[0], d_t[1], 0.0])
    d_p3 = np.array([d_p[0], d_p[1], 0.0])
    h_a = min(Z_BUMP_MAX, 0.4 * float(np.linalg.norm(d_t)))
    h_p = min(Z_BUMP_MAX, 0.4 * float(np.linalg.norm(np.asarray(d_p) - np.asarray(d_t))))
    o = np.zeros((T + 1, 3))
    for t in range(T + 1):
        if t <= ph["tl"]:
            r = _smooth(t / ph["ta"])
            o[t] = d_t3 * r
            o[t, 2] = h_a * 4 * r * (1 - r)
        else:
            r = _smooth((t - ph["tl"]) / max(1, ph["tp"] - ph["tl"]))
            o[t] = d_t3 + (d_p3 - d_t3) * r
            o[t, 2] = h_p * 4 * r * (1 - r)
    return o


def run(env, src: dict, *, moves: dict | None = None, P_src: np.ndarray | None = None, ph: dict | None = None,
        spec: dict | None = None, record: bool = False) -> dict:
    """One execution of a source. Without moves / P_src: the native replay (records the EE path). With them: the
    translated trajectory. record=True also returns the training arrays (images, state, executed actions)."""
    from libero_icl import common

    env.reset()
    obs = env.set_init_state(src["init_state"])
    if moves:
        import layout_eval as le

        le.apply_moves(env, moves)
        obs = regen_obs(env)
    obs = settle_steps(env, obs)
    names = list(env.env.objects_dict)
    settled = {n: body_xy(env, n) for n in names}
    T = len(src["actions"])
    if moves:
        o = offset_schedule(T, ph, moves.get(spec["target"], np.zeros(2)), moves.get(spec["place"], np.zeros(2)))
    P, errs, tops, wrists, states, acts = [], [], [], [], [], []
    done = False
    for t in range(T):
        p = np.array(obs["robot0_eef_pos"], dtype=np.float64)
        P.append(p)
        a = np.array(src["actions"][t], dtype=np.float64)
        if moves:
            e = P_src[t] + o[t] - p
            errs.append(float(np.linalg.norm(e)))
            a[:3] = np.clip(a[:3] + (o[t + 1] - o[t]) / G_STEADY + KAPPA * e / G_STEADY, -1.0, 1.0)
        if record:
            top, wrist = common.obs_to_images(obs)
            tops.append(top)
            wrists.append(wrist)
            states.append(common.obs_to_state(obs))
        acts.append(a)
        obs, _, done, _ = env.step(a.tolist())
    P.append(np.array(obs["robot0_eef_pos"], dtype=np.float64))
    final = {n: body_xy(env, n) for n in names}
    out = {"success": bool(done), "P": np.array(P), "actions": np.array(acts), "settled_xy": settled, "final_xy": final}
    if moves:
        errs = np.array(errs)
        out["track_err"] = {"max": float(errs.max()), "mean": float(errs.mean()),
                            "at_close": float(errs[ph["tc"]]) if ph["tc"] < len(errs) else None,
                            "at_release": float(errs[ph["tr"]]) if ph["tr"] < len(errs) else None}
    if record:
        out["top_image"], out["wrist_image"] = np.stack(tops), np.stack(wrists)
        out["state"] = np.stack(states).astype(np.float32)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# layout modes

def candidate_modes(spec: dict, objects: list[str]) -> list[dict]:
    modes = []
    if spec["group"]:
        for d in SHIFT_DISTANCES:
            for k in range(N_DIR):
                modes.append({"kind": "shift", "objects": list(spec["group"]), "direction": k, "distance": d})
    if spec["place_movable"] and spec["place"] not in (spec["group"] or []):
        for d in PLACE_DISTANCES:
            for k in range(N_DIR):
                modes.append({"kind": "place", "objects": [spec["place"]], "direction": k, "distance": d})
    if spec["swap"]:
        for o in objects:
            if o not in (spec["target"], spec["place"]):
                modes.append({"kind": "swap", "objects": [spec["target"], o], "partner": o})
    return modes


def mode_moves(mode: dict, sc: dict) -> dict[str, np.ndarray]:
    if mode["kind"] == "swap":
        t, o = mode["objects"]
        d = sc["pos"][o][:2] - sc["pos"][t][:2]
        return {t: d, o: -d}
    a = 2 * math.pi * mode["direction"] / N_DIR
    dv = mode["distance"] * np.array([math.cos(a), math.sin(a)])
    return {n: dv.copy() for n in mode["objects"]}


def check_moves(env, sc: dict, moves: dict) -> tuple[bool, dict]:
    """layout_eval's spacing rule and settle check (call right after set_init_state, before the settle steps)."""
    import layout_eval as le
    from libero_icl import common

    sp = le.spacing(sc, moves)
    info = {"min_center_dist": sp["min_center_dist"], "min_footprint_gap": sp["min_footprint_gap"],
            "in_range": sp["in_range"], "on_table": sp["on_table"], "spacing_ok": sp["ok"], "settle_ok": None}
    if not sp["ok"]:
        return False, info
    base = le.settle(env, {}, common.NUM_STEPS_WAIT)
    st = le.settle_check(sc, base, le.settle(env, moves, common.NUM_STEPS_WAIT), moves)
    info.update(settle_ok=st["ok"], settle_err_xy=st["err_xy"], settle_err_unmoved=st["err_unmoved"],
                rotation_deg=st["rotation_deg"])
    return st["ok"], info


def _sep(k1: int, k2: int) -> int:
    d = abs(k1 - k2) % N_DIR
    return min(d, N_DIR - d)


def select_modes(spec: dict, cands: list[dict], passes: np.ndarray) -> list[int]:
    """Indices of the chosen candidates: up to 3 shift modes (one per distance 13/10/7 cm, directions at least 90
    degrees apart), up to 2 swap partners, place modes (1 when the task also has shift modes, else up to 4), all with
    pass rate >= MIN_PASS. passes[i] = fraction of sources that can take candidate i."""
    chosen: list[int] = []

    def pick(kind, distances, n, min_sep):
        got = []
        for d in distances:
            if len(got) >= n:
                break
            best = None
            for i, c in enumerate(cands):
                if c["kind"] != kind or c.get("distance") != d or passes[i] < MIN_PASS:
                    continue
                if any(_sep(c["direction"], cands[j]["direction"]) < min_sep for j in got):
                    continue
                if best is None or passes[i] > passes[best]:
                    best = i
            if best is not None:
                got.append(best)
        return got

    has_shift = bool(spec["group"])
    if has_shift:
        chosen += pick("shift", SHIFT_DISTANCES, 3, 2)
        if len(chosen) < 3:  # relax the separation
            chosen += [i for i in pick("shift", SHIFT_DISTANCES * 2, 3 - len(chosen), 1) if i not in chosen]
    n_place = 1 if has_shift else 4
    if spec["place_movable"] and spec["place"] not in (spec["group"] or []):
        place = pick("place", PLACE_DISTANCES * 2, n_place, 2)
        if len(place) < n_place:
            place += [i for i in pick("place", PLACE_DISTANCES * 2, n_place - len(place), 1) if i not in place]
        chosen += place
    if spec["swap"]:
        sw = sorted([i for i, c in enumerate(cands) if c["kind"] == "swap" and passes[i] >= MIN_PASS],
                    key=lambda i: -passes[i])[:2]
        chosen += sw
    if not spec["group"] and not spec["place_movable"]:
        raise ValueError("task has no movable target or place")
    if spec["group"] and not spec["place_movable"] and len(chosen) < 4:  # e.g. 134: only shift modes
        chosen += [i for i in pick("shift", SHIFT_DISTANCES * 3, 4 - len(chosen), 1) if i not in chosen]
    return chosen


# ----------------------------------------------------------------------------------------------------------------------
# phases of the pipeline

def plan_task(tid: int, out_dir: pathlib.Path) -> dict:
    """Native replays of all sources (EE paths, gripper phases) and the choice of the task's layout modes."""
    import layout_eval as le

    from relayout.specs import TRAIN_SPECS

    spec = TRAIN_SPECS[tid]
    task_dir = out_dir / f"task_{tid}"
    task_dir.mkdir(parents=True, exist_ok=True)
    if (task_dir / "plan.json").exists():
        return json.loads((task_dir / "plan.json").read_text())
    t0 = time.time()
    task, env = make_env(spec)
    sources = load_sources(task)
    nat = {}
    for src in sources:
        r = run(env, src)
        ph = phases(src["actions"], r["P"])
        nat[src["index"]] = {"success": r["success"], "P": r["P"], "phases": ph, "settled_xy": r["settled_xy"]}
    objects = list(env.env.objects_dict)
    cands = candidate_modes(spec, objects)
    ok_src = [s for s in sources if nat[s["index"]]["success"] and nat[s["index"]]["phases"] is not None]
    table = np.zeros((len(cands), len(sources)), dtype=bool)
    for src in ok_src:
        env.reset()
        env.set_init_state(src["init_state"])
        sc = le.scene(env)
        for i, c in enumerate(cands):
            table[i, src["index"]] = check_moves(env, sc, mode_moves(c, sc))[0]
    passes = table[:, [s["index"] for s in ok_src]].mean(axis=1) if ok_src else np.zeros(len(cands))
    chosen = select_modes(spec, cands, passes)
    env.close()
    np.savez_compressed(task_dir / "native.npz", **{f"P_{i}": v["P"] for i, v in nat.items()})
    plan = {
        "task_id": tid, "suite": spec["suite"], "suite_task_id": spec["suite_task_id"], "task_name": task.name,
        "prompt": task.language, "spec": spec, "objects": objects, "layout_eval": le.VERSION,
        "constants": {"G_STEADY": G_STEADY, "KAPPA": KAPPA, "LIFT": LIFT, "PRE_GRASP": PRE_GRASP, "Z_BUMP_MAX": Z_BUMP_MAX,
                      "MIN_PASS": MIN_PASS},
        "sources": [{"index": s["index"], "key": s["key"], "length": len(s["actions"]),
                     "native_success": nat[s["index"]]["success"], "phases": nat[s["index"]]["phases"],
                     "settled_xy": {n: [round(float(x), 5) for x in v] for n, v in nat[s["index"]]["settled_xy"].items()}}
                    for s in sources],
        "candidates": [{**c, "pass_rate": round(float(passes[i]), 3)} for i, c in enumerate(cands)],
        "modes": [{"mode": m + 1, **cands[i], "pass_rate": round(float(passes[i]), 3),
                   "sources": [int(j) for j in np.nonzero(table[i])[0]]} for m, i in enumerate(chosen)],
        "seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
    }
    (task_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    return plan


def generate_mode(tid: int, mode_id: int, out_dir: pathlib.Path, *, dry: bool = False, max_sources: int | None = None) -> dict:
    """Generate (and keep the successful) episodes of one layout mode of one task."""
    import layout_eval as le

    task_dir = out_dir / f"task_{tid}"
    plan = json.loads((task_dir / "plan.json").read_text())
    spec = plan["spec"]
    mode = next(m for m in plan["modes"] if m["mode"] == mode_id)
    mdir = task_dir / f"mode_{mode_id:02d}"
    summary_path = mdir / ("summary_dry.json" if dry else "summary.json")
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    mdir.mkdir(exist_ok=True)
    native = np.load(task_dir / "native.npz")
    task, env = make_env(spec)
    sources = {s["index"]: s for s in load_sources(task)}
    src_meta = {s["index"]: s for s in plan["sources"]}
    t0 = time.time()
    rows = []
    for i in mode["sources"][:max_sources]:
        src, sm = sources[i], src_meta[i]
        env.reset()
        env.set_init_state(src["init_state"])
        sc = le.scene(env)
        moves = mode_moves(mode, sc)
        ok, chk = check_moves(env, sc, moves)
        row = {"source": i, "key": src["key"], "moves": {n: [round(float(x), 5) for x in v] for n, v in moves.items()},
               "check": {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in chk.items()}}
        if not ok:
            row["status"] = "check_failed"
            rows.append(row)
            continue
        r = run(env, src, moves=moves, P_src=native[f"P_{i}"], ph=sm["phases"], spec=spec, record=not dry)
        row.update(status="success" if r["success"] else "failure", track_err=r["track_err"], length=len(r["actions"]),
                   settled_xy={n: [round(float(x), 5) for x in v] for n, v in r["settled_xy"].items()},
                   final_xy={n: [round(float(x), 5) for x in v] for n, v in r["final_xy"].items()})
        tgt, plc = spec["target"], spec["place"]
        row["target_old_xy"] = sm["settled_xy"][tgt]
        row["target_new_xy"] = row["settled_xy"][tgt]
        row["place_old_xy"] = sm["settled_xy"][plc]
        row["place_new_xy"] = row["settled_xy"][plc]
        if r["success"] and not dry:
            ep_dir = mdir / f"ep_s{i:02d}"
            tmp = mdir / f".tmp_ep_s{i:02d}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            np.save(tmp / "top_image.npy", r["top_image"])
            np.save(tmp / "wrist_image.npy", r["wrist_image"])
            np.save(tmp / "state.npy", r["state"])
            np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
            meta = {"suite": spec["suite"], "task_id": tid, "task_name": plan["task_name"], "prompt": plan["prompt"],
                    "length": len(r["actions"]), "layout": mode_id, "mode": {k: v for k, v in mode.items() if k != "sources"},
                    **{k: row[k] for k in ("source", "key", "moves", "track_err", "settled_xy", "target_old_xy",
                                           "target_new_xy", "place_old_xy", "place_new_xy")}}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
            if ep_dir.exists():
                shutil.rmtree(ep_dir)
            tmp.rename(ep_dir)
        rows.append(row)
    env.close()
    n_ok = sum(r["status"] == "success" for r in rows)
    summary = {"task_id": tid, "mode": mode_id, "kind": mode["kind"], "mode_spec": {k: v for k, v in mode.items() if k != "sources"},
               "dry": dry, "num_sources": len(rows), "num_success": n_ok,
               "num_failure": sum(r["status"] == "failure" for r in rows),
               "num_check_failed": sum(r["status"] == "check_failed" for r in rows),
               "seconds": round(time.time() - t0, 1), "host": socket.gethostname(), "rows": rows}
    summary_path.write_text(json.dumps(summary, indent=1))
    return summary


def mode_label(m: dict) -> str:
    if m["kind"] == "swap":
        return f"swap/{m['partner']}"
    return f"{m['kind']}/dir{m['direction']}/{m['distance'] * 100:.0f}cm"


def _worker(job):
    phase, tid, mode_id, out_dir, gpu, dry, max_sources = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _patch_render()
    out_dir = pathlib.Path(out_dir)
    if phase == "plan":
        p = plan_task(tid, out_dir)
        modes = ", ".join(f"{m['mode']}:{mode_label(m)}({m['pass_rate']:.2f})" for m in p["modes"])
        n_ok = sum(s["native_success"] for s in p["sources"])
        return f"plan task {tid}: {n_ok}/{len(p['sources'])} native ok, modes {modes} ({p['seconds']}s)"
    s = generate_mode(tid, mode_id, out_dir, dry=dry, max_sources=max_sources)
    return (f"generate task {tid} mode {mode_id} ({s['kind']}): {s['num_success']} ok, {s['num_failure']} failed, "
            f"{s['num_check_failed']} check failed ({s['seconds']}s)")


def main():
    import concurrent.futures as cf
    import multiprocessing as mp

    from libero_icl.regenerate import parse_ids

    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["plan", "generate"])
    p.add_argument("--tasks", required=True)
    p.add_argument("--modes", default=None, help="generate: mode ids (default: all modes of each task's plan)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--dry", action="store_true", help="generate without saving episodes (success rates only)")
    p.add_argument("--max_sources", type=int, default=None)
    args = p.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(",")]
    tids = parse_ids(args.tasks)
    jobs = []
    for tid in tids:
        if args.phase == "plan":
            jobs.append(("plan", tid, None))
        else:
            plan = json.loads((out_dir / f"task_{tid}" / "plan.json").read_text())
            mids = [m["mode"] for m in plan["modes"]] if args.modes is None else parse_ids(args.modes)
            jobs += [("generate", tid, m) for m in mids]
    jobs = [(ph, tid, m, str(out_dir), gpus[i % len(gpus)], args.dry, args.max_sources) for i, (ph, tid, m) in enumerate(jobs)]
    print(f"{len(jobs)} jobs, {args.workers} workers", flush=True)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(_worker, j): j for j in jobs}
        for f in cf.as_completed(futs):
            j = futs[f]
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"ERROR {j[:3]}: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
