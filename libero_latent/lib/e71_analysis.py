"""E7.1 analysis (GOAL_e71.md section 1.6): the four branches, paired tests, repeated failures on the same subtask.

  python -m e71_analysis label [--cells e71|e04] [--procs 10]   subtask where every failed attempt stopped
                                 -> outputs/report/e71_subtasks.json (e71) / e71_subtasks_e04.json (E0.4, reference)
  python -m e71_analysis stats   branch statistics and paired tests -> outputs/report/e71_stats.json

Branches (200 test scenes: 10 tasks x init states 30-49, 4 attempts each):
  H   e71/h, [attempt 1] + branches.history     (context: the most recent failed attempt of the chain)
  R   e71/h, [attempt 1] + branches.no_history  (same model, empty context, same attempt seeds as H)
  NH  e71/nh, attempts 1-4                      (e71_nh, empty context)
  R0  e71/b0, attempts 1-4                      (B0)
Per branch (retry_stats.summarize): success per attempt (in H the attempts after a success still run, with the most
recent failure as context; per-attempt rates count them, the cumulative and conditional rates use only the attempts up
to the first success), cumulative within k (scene bootstrap interval), conditional (Wilson), scene classes.
Paired exact McNemar tests over scenes on "success within 4" and "success within 2": H-R, H-NH, NH-R0, H-R0, R-NH.

Repeated failures. Every failed attempt is labelled with embodied_icl's StepLabeler (eicl.libero_subtasks, imported
read-only) on its saved simulator states, with the env reset from the attempt's model_xml as embodied_icl labels the
demonstrations (ControlEnv without cameras, env.seed(0), reset, reset_from_xml_string(remap_model_xml(xml)),
sim.reset(), then set_state_from_flattened + forward for every state). The subtask sequence of a task is the most
common sequence of its demonstrations in embodied_icl/outputs/subtasks/libero_raw/libero_90/<task>.json. A subtask
counts as reached when: "grasp X" a grasp run of X (labeler's grasp flag, at least MIN_GRASP_STEPS steps after
merging gaps of up to MERGE_GAP), a goal predicate when it holds at some state, an implicit open / close / turnon /
turnoff when the tracked articulation changes that way; the attempt stopped at the first subtask of the sequence not
reached (len(sequence) if all were reached and it still failed). For each branch: of the pairs of consecutive attempts
that both failed, the share that stopped at the same subtask (also without the tasks whose sequence has one subtask,
where it is 1 by construction); differences of two branches' shares with a scene-bootstrap 95% interval (scenes
resampled with replacement, 2000 times, np.random.default_rng(0)).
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
import retry_stats as R

LL = C.LL
ZW = C.ZW
REP = LL / "outputs/report"
SUBTASKS = ZW / "embodied_icl/outputs/subtasks/libero_raw/libero_90"
BRANCHES = {"H": ("h", "history"), "R": ("h", "no_history"), "NH": ("nh", None), "R0": ("b0", None)}
PAIRS = [("H", "R"), ("H", "NH"), ("NH", "R0"), ("H", "R0"), ("R", "NH")]


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def chain(tr: dict, branch: str | None) -> list[dict]:
    return R.chain_attempts(tr, branch)


def tag(a: dict) -> str:
    return f"a{a['attempt']}" if a["branch"] is None else f"a{a['attempt']}_{a['branch']}"


# ----------------------------------------------------------------------------------------------------------------------
# subtask labels

def canonical_sequence(task_name: str) -> dict:
    d = load(SUBTASKS / f"{task_name}.json")
    seqs = collections.Counter(tuple(s["name"] for s in dm["subtasks"]) for dm in d["demos"].values())
    seq, n = seqs.most_common(1)[0]
    return {"sequence": list(seq), "demos_with_it": n, "demos": len(d["demos"]), "xml_reset": d["xml_reset"],
            "goal_predicates": d["goal_predicates"], "file": str((SUBTASKS / f"{task_name}.json").relative_to(ZW))}


def reached(seq: list[str], goal, moved, aux, preds: np.ndarray, grasps: np.ndarray, auxv: np.ndarray) -> list[bool]:
    """For every subtask name of the sequence: reached at some state of the attempt (see the module docstring)."""
    from eicl import libero_subtasks as LS

    out = []
    goal_names = [" ".join(s) for s in goal]
    for name in seq:
        verb, _, rest = name.partition(" ")
        if verb == "grasp" and rest in moved:
            j = moved.index(rest)
            out.append(bool(LS._intervals(grasps[:, j], LS.MIN_GRASP_STEPS)))
        elif name in goal_names:
            out.append(bool(preds[:, goal_names.index(name)].any()))
        elif verb in ("open", "close", "turnon", "turnoff"):
            fam = LS.COVERS[verb]
            j = next((i for i, s in enumerate(aux) if s[0] == fam and s[1] == rest), None)
            if j is None:
                raise ValueError(f"subtask {name!r}: not tracked by the labeler ({aux})")
            v = auxv[:, j]
            want = verb in ("open", "turnon")
            out.append(bool(v[0] != want and (v == want).any()))
        else:
            raise ValueError(f"subtask {name!r} not understood (goal {goal_names}, moved {moved})")
    return out


def stop_index(flags: list[bool]) -> int:
    return next((i for i, f in enumerate(flags) if not f), len(flags))


def label_cell(job: tuple) -> dict:
    """Every failed attempt of one result file (all of its chains) -> stop subtask."""
    path, chains_of = job
    # eicl.libero_subtasks.remap_model_xml reads LIBERO_ROOT (embodied_icl/env.sh: $SHARED_ROOT/libero/LIBERO)
    os.environ.setdefault("LIBERO_ROOT", os.path.join(os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared"),
                                                      "libero/LIBERO"))
    from eicl import libero_subtasks as LS
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    t0 = time.time()
    d = load(path)
    suite = benchmark.get_benchmark_dict()[d["suite"]]()
    task = suite.get_task(d["task_id"])
    seq = canonical_sequence(task.name)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False)
    env.seed(0)
    env.reset()
    labeler = LS.StepLabeler(env.env)
    rows = []
    for tr in d["trials"]:
        z = np.load(pathlib.Path(path).parent / tr["states_file"])
        env.env.reset_from_xml_string(LS.remap_model_xml(bytes(z["model_xml"]).decode()))
        sim = env.env.sim
        sim.reset()
        seen = set()
        for b in chains_of:
            for a in chain(tr, b):
                if a["success"] or tag(a) in seen:
                    continue
                seen.add(tag(a))
                states = z[f"{tag(a)}_states"]
                preds, grasps, auxv = [], [], []
                for t, st in enumerate(states):
                    sim.set_state_from_flattened(st)
                    sim.forward()
                    if t == 0:
                        labeler.reset()
                    p, g, x = labeler()
                    preds.append(p)
                    grasps.append(g)
                    auxv.append(x)
                T = len(states)
                f = reached(seq["sequence"], labeler.goal, labeler.moved, labeler.aux, np.array(preds, bool),
                            np.array(grasps, bool).reshape(T, len(labeler.moved)),
                            np.array(auxv, bool).reshape(T, len(labeler.aux)))
                rows.append({"init_state": tr["init_state"], "tag": tag(a), "attempt": a["attempt"], "branch": a["branch"],
                             "states": T, "reached": f, "stop": stop_index(f)})
    env.close()
    return {"result": str(pathlib.Path(path).relative_to(LL)), "task_id": d["task_id"], "task_name": task.name,
            "sequence": seq, "labeler_goal": labeler.goal, "labeler_moved": labeler.moved, "labeler_aux": labeler.aux,
            "failures": rows, "seconds": round(time.time() - t0, 1)}


def label(which: str = "e71", procs: int = 10) -> dict:
    if which == "e71":
        jobs = [(str(C.result_path(f"e71/{c}/libero_90/{t}")), ["history", "no_history"] if c == "h" else [None])
                for c in ("h", "nh", "b0") for t in C.selection()]
        name = "e71_subtasks.json"
    elif which == "e04":
        jobs = [(str(C.result_path(f"e04/k4/libero_90/{t}")), [None]) for t in C.selection()]
        name = "e71_subtasks_e04.json"
    else:
        raise ValueError(which)
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(label_cell, jobs, chunksize=1)
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "method": __doc__.split("Repeated failures.")[1].strip(),
           "cells": res}
    write_json(name, out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# branch statistics

def branch_data() -> dict:
    """branch -> rows (one per scene, task-major in selection order, init states 30-49), scenes, attempt records."""
    out = {}
    for br, (cond, b) in BRANCHES.items():
        rows, scenes, recs = [], [], []
        for t in C.selection():
            d = load(C.result_path(f"e71/{cond}/libero_90/{t}"))
            for tr in d["trials"]:
                att = chain(tr, b)
                rows.append([bool(a["success"]) for a in att])
                scenes.append((t, tr["init_state"]))
                recs.append(att)
        out[br] = {"rows": rows, "scenes": scenes, "attempts": recs}
    return out


def repeat_failures(labels: dict, data: dict, single: set[int]) -> dict:
    """Share of consecutive failed-failed pairs that stopped at the same subtask, per branch."""
    stop = {}  # (condition h / nh / b0, task, init state, attempt tag) -> stop index
    for c in labels["cells"]:
        cond = C.parse(str(pathlib.Path(c["result"]).parent.relative_to("outputs/eval")) + f"/{c['task_id']}")[1]
        for r in c["failures"]:
            stop[(cond, c["task_id"], r["init_state"], r["tag"])] = r["stop"]
    out, per_scene = {}, {}
    for br, (cond, b) in BRANCHES.items():
        pairs = []
        for (t, i), att in zip(data[br]["scenes"], data[br]["attempts"]):
            for x, y in zip(att[:-1], att[1:]):
                if not x["success"] and not y["success"]:
                    sx, sy = stop[(cond, t, i, tag(x))], stop[(cond, t, i, tag(y))]
                    pairs.append({"task": t, "init_state": i, "attempts": [x["attempt"], y["attempt"]], "stops": [sx, sy],
                                  "same": sx == sy})
        multi = [p for p in pairs if p["task"] not in single]
        per_scene[br] = {sc: [sum(1 for p in pairs if (p["task"], p["init_state"]) == sc),
                              sum(p["same"] for p in pairs if (p["task"], p["init_state"]) == sc),
                              sum(1 for p in multi if (p["task"], p["init_state"]) == sc),
                              sum(p["same"] for p in multi if (p["task"], p["init_state"]) == sc)]
                         for sc in data[br]["scenes"]}
        out[br] = {"pairs": len(pairs), "same": sum(p["same"] for p in pairs),
                   "share": sum(p["same"] for p in pairs) / len(pairs) if pairs else None,
                   "wilson95": R.wilson(sum(p["same"] for p in pairs), len(pairs)),
                   "pairs_multi_subtask_tasks": len(multi), "same_multi_subtask_tasks": sum(p["same"] for p in multi),
                   "share_multi_subtask_tasks": sum(p["same"] for p in multi) / len(multi) if multi else None,
                   "wilson95_multi_subtask_tasks": R.wilson(sum(p["same"] for p in multi), len(multi)),
                   "by_task": {str(t): {"pairs": sum(p["task"] == t for p in pairs),
                                        "same": sum(p["same"] for p in pairs if p["task"] == t)} for t in C.selection()},
                   "stop_histogram": dict(collections.Counter(str(stop[(cond, t, i, tag(a))]) for (t, i), att in
                                                              zip(data[br]["scenes"], data[br]["attempts"]) for a in att
                                                              if not a["success"]))}
    out["differences"] = {f"{a}-{b}": share_difference(per_scene[a], per_scene[b], data[a]["scenes"])
                          for a, b in (("H", "R"), ("H", "NH"), ("H", "R0"), ("NH", "R0"))}
    return out


def share_difference(a: dict, b: dict, scenes: list, n_boot: int = 2000, seed: int = 0) -> dict:
    """share(a) - share(b) of the same-subtask pairs, with a 95% interval from resampling scenes with replacement
    (both branches resampled together, so pairs of one scene stay together and the scene pairing is kept); also for the
    tasks with more than one subtask. a, b: scene -> [pairs, same, pairs_multi, same_multi]."""
    rng = np.random.default_rng(seed)
    A = np.array([a[s] for s in scenes], dtype=float)
    B = np.array([b[s] for s in scenes], dtype=float)
    out = {}
    for name, (ip, isame) in (("all", (0, 1)), ("multi_subtask_tasks", (2, 3))):
        def diff(rows):
            pa, sa, pb, sb = A[rows, ip].sum(), A[rows, isame].sum(), B[rows, ip].sum(), B[rows, isame].sum()
            return (sa / pa - sb / pb) if pa and pb else np.nan
        point = diff(np.arange(len(scenes)))
        boot = np.array([diff(rng.integers(len(scenes), size=len(scenes))) for _ in range(n_boot)])
        boot = boot[~np.isnan(boot)]
        out[name] = {"diff": None if np.isnan(point) else float(point),
                     "ci95_scene_bootstrap": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if len(boot) else None,
                     "resamples": int(len(boot))}
    return out


def stats(n_boot: int = 2000) -> dict:
    data = branch_data()
    out = {"branches": {}, "mcnemar": {}, "by_task": {}}
    for br, v in data.items():
        out["branches"][br] = R.summarize(v["rows"], n_boot=n_boot)
        out["branches"][br]["source"] = "e71/%s/libero_90/T %s" % BRANCHES[br]
    for a, b in PAIRS:
        out["mcnemar"][f"{a}-{b}"] = {f"within_{k}": R.mcnemar(data[a]["rows"], data[b]["rows"], K=k) for k in (4, 2)}
        assert data[a]["scenes"] == data[b]["scenes"]
    for t in C.selection():
        out["by_task"][str(t)] = {br: {"per_attempt": R.per_attempt([r for r, s in zip(v["rows"], v["scenes"]) if s[0] == t]),
                                       "within_4": sum(any(r) for r, s in zip(v["rows"], v["scenes"]) if s[0] == t),
                                       "scenes": sum(s[0] == t for s in v["scenes"])}
                                  for br, v in data.items()}
    # H's attempts after a success: context = most recent failure; how many there are
    h = data["H"]
    out["h_attempts_after_a_success"] = sum(1 for att in h["attempts"] for k, a in enumerate(att)
                                            if any(x["success"] for x in att[:k]))
    out["h_context_used"] = collections.Counter(str((a.get("context") or {}).get("context_attempt"))
                                                for att in h["attempts"] for a in att[1:])
    lab = REP / "e71_subtasks.json"
    if lab.exists():
        labels = load(lab)
        single = {c["task_id"] for c in labels["cells"] if len(c["sequence"]["sequence"]) == 1}
        out["repeat_failures"] = repeat_failures(labels, data, single)
        out["single_subtask_tasks"] = sorted(single)
        out["sequences"] = {str(c["task_id"]): c["sequence"] for c in labels["cells"] if c["result"].startswith("outputs/eval/e71/h/")}
    write_json("e71_stats.json", out)
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["label", "stats"])
    p.add_argument("--cells", default="e71", choices=["e71", "e04"])
    p.add_argument("--procs", type=int, default=10)
    a = p.parse_args(argv)
    if a.cmd == "label":
        r = label(a.cells, a.procs)
        for c in r["cells"]:
            print(c["result"], c["sequence"]["sequence"], len(c["failures"]),
                  dict(collections.Counter(x["stop"] for x in c["failures"])), c["seconds"], flush=True)
    else:
        r = stats()
        for br, v in r["branches"].items():
            print(br, v["per_attempt"], [round(x, 3) for x in v["cumulative"]], flush=True)
        print(json.dumps(r["mcnemar"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
