"""Offline stage signals of every episode (GOAL.md 4.2 item 2, 4.3).

  python -m psr.signals --workers 40       # data/signals/ep_<lerobot>.npz, data/signals/tasks.json, data/signals_report.json

For LeRobot frame f the simulator is set to the recorded HDF5 state states[h[f]] (psr.framemap; the state before the
same original action), sim.forward(), and eicl.libero_subtasks.StepLabeler (vendored copy, unchanged) reads: the BDDL
goal predicates, the grasp flag of every object an On / In goal moves, and the tracked articulation / switch predicates
(Open / TurnOn of every region and switch). StepLabeler.reset() (initial heights for its lift rule) is called at frame
0, as the closed-loop adapter calls it at the first policy step. Like StepLabeler's own labelling, every demo is reset
from its own model XML (fixture placement), falling back to the BDDL model if the XML cannot be loaded.

The same StepLabeler class is read after every env.step in closed loop (psr.adapter); only the source of the simulator
state differs (recorded state vs live simulation). Checks written per episode: EEF position of the set state vs the
LeRobot state[:3] (the replayed frame) and finger joints vs state[6:8].

Consistency source ("replay", written next to the primary "recorded" one): the LeRobot frames themselves come from
OpenVLA's replay of the original actions (BDDL env, set_init_state(states[0]), 10 settle steps, no-op actions
skipped). The job repeats that replay with the LeRobot actions in a BDDL ControlEnv and reads StepLabeler after every
env.step exactly as the closed-loop adapter does; its EEF / fingers are compared with the LeRobot state, and
psr.stage compares the stage sequences of both sources (offline / closed-loop consistency, GOAL.md M1).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

from psr import consts as C
from psr import episodes as E

OUT = C.PSR_DATA / "signals"


def bddl_path(suite: str, suite_task_id: int) -> str:
    from libero.libero import benchmark

    task = benchmark.get_benchmark_dict()[suite]().get_task(suite_task_id)
    return os.path.join(os.environ["LIBERO_ROOT"], "libero/libero/bddl_files", task.problem_folder, task.bddl_file)


def _make_env(bddl):
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False)
    env.seed(0)
    env.reset()
    return env


DUMMY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
NUM_SETTLE = 10


def replay_signals(renv, rlab, state0, actions) -> dict:
    """OpenVLA's regeneration of one demo (and the closed-loop adapter's reading): reset, set_init_state(states[0]), 10
    settle steps, then the LeRobot actions; StepLabeler.reset() at the first policy frame, StepLabeler() before every
    action (= after the previous env.step)."""
    renv.reset()
    renv.set_init_state(state0)
    for _ in range(NUM_SETTLE):
        renv.step(DUMMY)
    e = renv.env
    rlab.reset()
    preds, grasps, aux, eef, fing = [], [], [], [], []
    done = False
    for a in actions:
        p, g, x = rlab()
        preds.append(p)
        grasps.append(g)
        aux.append(x)
        eef.append(np.array(e.sim.data.site_xpos[e.robots[0].eef_site_id], dtype=np.float64))
        fing.append(np.array(e.sim.data.qpos[e.robots[0]._ref_gripper_joint_pos_indexes], dtype=np.float64))
        _, _, done, _ = renv.step(np.asarray(a, np.float64).tolist())
    T = len(actions)
    return {"preds": np.array(preds, bool).reshape(T, len(rlab.goal)),
            "grasps": np.array(grasps, bool).reshape(T, len(rlab.moved)),
            "aux": np.array(aux, bool).reshape(T, len(rlab.aux)), "eef": np.asarray(eef), "fingers": np.asarray(fing),
            "done": bool(done)}


def _job(args):
    import h5py

    from eicl.libero_subtasks import StepLabeler, remap_model_xml

    task_index, rows = args
    r0 = rows[0]
    bddl = bddl_path(r0["suite"], r0["suite_task_id"])
    env = _make_env(bddl)
    lab = StepLabeler(env.env)
    renv = _make_env(bddl)  # replay env (BDDL model, as OpenVLA's regeneration and the evaluation)
    rlab = StepLabeler(renv.env)
    assert rlab.goal == lab.goal and rlab.moved == lab.moved and rlab.aux == lab.aux
    fm = np.load(C.PSR_DATA / "framemap.npz")
    off = {int(e): (int(fm["offsets"][i]), int(fm["offsets"][i + 1])) for i, e in enumerate(fm["episodes"])}
    recs = []
    xml_reset = True
    with h5py.File(C.RAW / r0["suite"] / r0["hdf5_file"], "r") as h5:
        for r in rows:
            d = h5["data"][r["demo_key"]]
            if xml_reset:
                try:
                    env.env.reset_from_xml_string(remap_model_xml(d.attrs["model_file"]))
                except Exception:  # noqa: BLE001
                    xml_reset = False
                    env.close()
                    env = _make_env(bddl)
                    lab = StepLabeler(env.env)
            sim = env.env.sim
            sim.reset()
            states = d["states"][()]
            a, b = off[r["lerobot_episode"]]
            h = fm["h"][a:b]
            lr_state = np.load(f"{r['dir']}/state.npy")
            preds, grasps, aux, eef, fing = [], [], [], [], []
            for f, hi in enumerate(h):
                sim.set_state_from_flattened(states[hi])
                sim.forward()
                if f == 0:
                    lab.reset()
                p, g, x = lab()
                preds.append(p)
                grasps.append(g)
                aux.append(x)
                eef.append(np.array(sim.data.site_xpos[env.env.robots[0].eef_site_id], dtype=np.float64))
                fing.append(np.array(sim.data.qpos[env.env.robots[0]._ref_gripper_joint_pos_indexes], dtype=np.float64))
            T = len(h)
            preds = np.array(preds, bool).reshape(T, len(lab.goal))
            grasps = np.array(grasps, bool).reshape(T, len(lab.moved))
            aux = np.array(aux, bool).reshape(T, len(lab.aux))
            eef = np.asarray(eef)
            fing = np.asarray(fing)
            # consistency source: live replay of the LeRobot actions, StepLabeler after every env.step
            rp = replay_signals(renv, rlab, states[0], np.load(f"{r['dir']}/actions.npy"))
            np.savez_compressed(OUT / f"ep_{r['lerobot_episode']:04d}.npz", preds=preds, grasps=grasps, aux=aux, eef=eef,
                                fingers=fing, h=h, r_preds=rp["preds"], r_grasps=rp["grasps"], r_aux=rp["aux"],
                                r_eef=rp["eef"], r_fingers=rp["fingers"])
            de = np.linalg.norm(eef - lr_state[:, :3], axis=1)
            dg = np.abs(fing - lr_state[:, 6:8]).max(axis=1)
            dr = np.linalg.norm(rp["eef"] - lr_state[:, :3], axis=1)
            recs.append({"lerobot_episode": r["lerobot_episode"], "task_index": task_index, "T": T,
                         "eef_dist_median": float(np.median(de)), "eef_dist_p95": float(np.percentile(de, 95)),
                         "eef_dist_max": float(de.max()), "finger_diff_max": float(dg.max()),
                         "replay_eef_dist_median": float(np.median(dr)), "replay_eef_dist_max": float(dr.max()),
                         "replay_done": rp["done"],
                         "success_last": bool(preds[-1].all()), "success_any": bool(preds.all(axis=1).any()),
                         "replay_success_any": bool(rp["preds"].all(axis=1).any()), "xml_reset": xml_reset})
    info = {"task_index": task_index, "suite": r0["suite"], "suite_task_id": r0["suite_task_id"],
            "instruction": r0["instruction"], "bddl": bddl, "goal": lab.goal, "moved": lab.moved, "aux": lab.aux,
            "xml_reset": xml_reset}
    env.close()
    return info, recs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = E.load()
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_index"], []).append(r)
    jobs = [(t, sorted(rr, key=lambda r: r["lerobot_episode"])) for t, rr in sorted(by_task.items())]
    t0 = time.time()
    tasks, recs = {}, []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for info, rr in pool.imap_unordered(_job, jobs):
            tasks[info["task_index"]] = info
            recs += rr
            print(f"task {info['task_index']}: {len(rr)} episodes ({time.time() - t0:.0f}s)", flush=True)
    recs.sort(key=lambda r: r["lerobot_episode"])
    json.dump({str(k): v for k, v in sorted(tasks.items())}, open(OUT / "tasks.json", "w"), indent=1)
    md = np.array([r["eef_dist_median"] for r in recs])
    mx = np.array([r["eef_dist_max"] for r in recs])
    rmd = np.array([r["replay_eef_dist_median"] for r in recs])
    rmx = np.array([r["replay_eef_dist_max"] for r in recs])
    pct = lambda x: dict(zip(["p50", "p90", "p99", "max"], np.percentile(x, [50, 90, 99, 100]).round(5).tolist()))
    rep = {"time_utc": time.strftime("%F %T", time.gmtime()), "seconds": round(time.time() - t0, 1),
           "num_episodes": len(recs), "frames": int(sum(r["T"] for r in recs)),
           "eef_dist_median_pcts": pct(md), "eef_dist_max_pcts": pct(mx),
           "replay_eef_dist_median_pcts": pct(rmd), "replay_eef_dist_max_pcts": pct(rmx),
           "replay_done": int(sum(r["replay_done"] for r in recs)),
           "replay_not_done": [r["lerobot_episode"] for r in recs if not r["replay_done"]],
           "episodes_not_success_last": [r["lerobot_episode"] for r in recs if not r["success_last"]],
           "episodes_not_success_any": [r["lerobot_episode"] for r in recs if not r["success_any"]],
           "xml_reset_false_tasks": sorted({r["task_index"] for r in recs if not r["xml_reset"]}),
           "episodes": recs}
    json.dump(rep, open(C.PSR_DATA / "signals_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
