"""E5.1 L1 offline labels (latent_e51/GOAL_train.md sections 1.8 and 1.9): what did an L1 attempt do, in terms of all 10
LIBERO-Goal tasks, and in particular the attempts that completed none of the group's candidates ("none")?

  python -m e51_goals [--procs 16]    -> outputs/report/e51_goals.json

The bowl, switch and wine scenes are one LIBERO-Goal layout (the bddl files differ only in :language,
:obj_of_interest and :goal; lib/latent.py), so every LIBERO-Goal task's goal (latent.parse_goal of its bddl) can be
evaluated in any of them. For every attempt of every L1 cell of the E5.1 evaluation (e51t_*/l1h_*) the saved
simulator states are set back one by one, as e71_analysis labels the subtasks: ControlEnv of the cell's scene task
without cameras, env.seed(0), reset, reset_from_xml_string(eicl.libero_subtasks.remap_model_xml(model_xml)),
sim.reset(), then set_state_from_flattened + forward for every state; every task's goal is evaluated at every state
(env.env._eval_predicate). first_step[t] = (first state index at which task t's goal holds) - 1, i.e. the policy step
after which it held (states[s] is the state before policy step s), as the runner's goal_first_step; None: never.
The model XML has 6 significant digits, so this rebuild is close to but not bit-for-bit the run (E7.1 M1); the labels of
the group's own candidates are compared with the runner's l1.goal_first_step and the agreement is reported.
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

import cells as C
import latent

LL = C.LL
REP = LL / "outputs/report"


def l1_cells() -> list[str]:
    return [c for g in C.E51T_GROUPS for c in C.cells(g) if C.parse(c)[1].startswith("l1h_")]


def goal_table() -> dict[int, dict]:
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[latent.L1_SUITE]()
    out = {}
    for t in range(suite.n_tasks):
        task = suite.get_task(t)
        out[t] = {"language": task.language, "goal": latent.parse_goal(latent.bddl_path(task))}
    return out


def chains(tr: dict) -> list[dict]:
    """Every attempt record of one init state once (attempt 1, branches, later attempts)."""
    out = list(tr["attempts"])
    for b in ("history", "no_history"):
        out += list((tr.get("branches") or {}).get(b, []))
    return out


def tag(a: dict) -> str:
    return f"a{a['attempt']}" if a["branch"] is None else f"a{a['attempt']}_{a['branch']}"


def label_cell(cell: str, path: pathlib.Path | None = None, max_trials: int | None = None) -> dict:
    """Every attempt of one L1 result (cell's, or the file `path`; the first max_trials init states)."""
    os.environ.setdefault("LIBERO_ROOT", os.path.join(os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared"),
                                                      "libero/LIBERO"))
    from eicl import libero_subtasks as LS
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    t0 = time.time()
    path = pathlib.Path(path) if path is not None else C.result_path(cell)
    d = json.loads(path.read_text())
    goals = goal_table()
    task = benchmark.get_benchmark_dict()[d["suite"]]().get_task(d["task_id"])
    env = ControlEnv(bddl_file_name=str(latent.bddl_path(task)), use_camera_obs=False, has_offscreen_renderer=False)
    env.seed(0)
    env.reset()
    keys = [c["key"] for c in d["latent_l1"]["candidates"]]
    cand_task = {c["key"]: c["task_id"] for c in d["latent_l1"]["candidates"]}
    rows, agree, n = [], 0, 0
    for tr in d["trials"][:max_trials]:
        z = np.load(path.parent / tr["states_file"])
        env.env.reset_from_xml_string(LS.remap_model_xml(bytes(z["model_xml"]).decode()))
        sim = env.env.sim
        sim.reset()
        for a in chains(tr):
            states = z[f"{tag(a)}_states"]
            first = dict.fromkeys(goals)
            for s, st in enumerate(states):
                sim.set_state_from_flattened(st)
                sim.forward()
                for t, g in goals.items():
                    if first[t] is None and all(bool(env.env._eval_predicate(p)) for p in g["goal"]):
                        first[t] = s - 1
            r = a["l1"]
            own = {k: first[cand_task[k]] for k in keys}
            ok = own == r["goal_first_step"]
            agree += ok
            n += 1
            # how the rebuilt labels differ from the run's records: another first step, only the run saw the goal,
            # only the rebuild saw it
            dis = {k: ("other_step" if own[k] is not None and r["goal_first_step"][k] is not None else
                       "run_only" if own[k] is None else "label_only")
                   for k in keys if own[k] != r["goal_first_step"][k]}
            rows.append({"init_state": tr["init_state"], "tag": tag(a), "attempt": a["attempt"], "branch": a["branch"],
                         "selected": r["selected"], "outcome": r["outcome"], "success": a["success"],
                         "first_step": {str(t): v for t, v in first.items()}, "candidates_agree": ok, "disagree": dis,
                         "step_offsets": {k: own[k] - r["goal_first_step"][k] for k, v in dis.items() if v == "other_step"}})
    env.close()
    return {"cell": cell, "result": str(path.resolve().relative_to(LL.resolve())), "group": d["latent_l1"]["group"],
            "scene_task_id": d["task_id"], "candidate_tasks": cand_task, "attempts": rows,
            "candidates_agree": agree, "n": n, "seconds": round(time.time() - t0, 1)}


def summarize(cells: list[dict], goals: dict) -> dict:
    """For the attempts that completed no candidate: how often each other LIBERO-Goal task's goal held (goal
    occurrences; one attempt can have several), and how many of these attempts completed at least one candidate of
    each other L1 group (none_with_group_goal), per group and condition."""
    group_tasks = {g: {c["task_id"] for c in latent.resolve_group(g)["candidates"]} for g in latent.GROUPS}
    out = {}
    for c in cells:
        cond = C.parse(c["cell"])[0]
        cand = set(c["candidate_tasks"].values())
        z = out.setdefault(c["group"], {}).setdefault(cond, {
            "attempts": 0, "none": 0, "none_with_other_goal": 0, "other_goal_counts": collections.Counter(),
            "none_with_group_goal": {g: 0 for g in group_tasks if g != c["group"]}})
        for r in c["attempts"]:
            z["attempts"] += 1
            if r["selected"] is not None:
                continue
            z["none"] += 1
            other = [int(t) for t, v in r["first_step"].items() if v is not None and int(t) not in cand]
            z["none_with_other_goal"] += bool(other)
            for g in z["none_with_group_goal"]:
                z["none_with_group_goal"][g] += bool(set(other) & group_tasks[g])
            for t in other:
                z["other_goal_counts"][goals[t]["language"]] += 1
    for g in out.values():
        for z in g.values():
            z["other_goal_counts"] = dict(z["other_goal_counts"].most_common())
    return out


def run(procs: int = 16) -> dict:
    cl = [c for c in l1_cells() if C.result_path(c).exists()]
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(label_cell, cl, chunksize=1)
    goals = goal_table()
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "method": __doc__.split("\n\n")[2].strip(),
           "goals": {str(t): {"language": g["language"], "goal": g["goal"]} for t, g in goals.items()},
           "cells": res, "candidates_agree": sum(r["candidates_agree"] for r in res), "n": sum(r["n"] for r in res),
           "none_attempts": summarize(res, goals)}
    kinds = collections.Counter(v for c in res for a in c["attempts"] for v in a["disagree"].values())
    offs = [o for c in res for a in c["attempts"] for o in a["step_offsets"].values()]
    out["disagreements"] = {"by_kind": dict(kinds), "other_step_offsets": dict(sorted(collections.Counter(offs).items())),
                            "note": "run_only: the run recorded the goal (at the attempt's last step) and the model_xml "
                                    "rebuild never saw it; other_step: both saw it at different steps (offset = "
                                    "rebuild - run); label_only: only the rebuild saw it"}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "e51_goals.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=16)
    a = p.parse_args(argv)
    r = run(a.procs)
    print(json.dumps({"cells": len(r["cells"]), "candidates_agree": r["candidates_agree"], "n": r["n"],
                      "none_attempts": r["none_attempts"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
