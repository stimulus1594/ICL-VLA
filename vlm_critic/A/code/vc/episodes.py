"""The episode index data/episodes.jsonl (vlm_critic/GOAL.md 3.3): one line per episode of every source.

Fields (None where they do not apply)
  id, source (hdf5 / gxllll / minhao / rollout), suite, task, task_id (benchmark index), held (S1 S2 O1 O2 or None), role,
  instruction (the task's own instruction), model, step, instruction_condition, policy_prompt (rollouts), demo (hdf5,
  minhao), init_state (rollouts), episode_index and rank (gxllll), branch_index, rung, success_any (minhao: of the
  continuation; hdf5: label success_any), n_frames, success (hdf5: label success = all goals hold at the last frame;
  gxllll: False; minhao: success_final; rollouts: the env's done), success_frame (first frame from which the task is
  complete: hdf5 the last subtask end frame, rollouts the success frame; None otherwise), sub_names, sub_ends (subtask
  names and end frames; hdf5 from the eicl labels with end frame = end step - 1, rollouts from the recorded StepLabeler
  outputs), wrong_object (rollouts of spatial / object tasks: another object in the target region at the end, from
  .layout.json), path (where the frames are).

Stage 1 (tag vc_a_m1) has hdf5, gxllll and minhao; stage 2 (vc_a_m2) appends the rollouts, the earlier lines unchanged.
"""

from __future__ import annotations

import functools
import json
import os

from vc import labels as L
from vc import paths as P
from vc import sources as S
from vc import split as SP
from vc import tasks as T

MH_RUNGS = ("anchor", "noise_sigma_0.05", "noise_sigma_0.15", "noise_sigma_0.35", "single_dim_freeze", "cross_demo")
FIELDS = ("id", "source", "suite", "task", "task_id", "held", "role", "instruction", "model", "step",
          "instruction_condition", "policy_prompt", "demo", "init_state", "episode_index", "rank", "branch_index", "rung",
          "success_any", "n_frames", "success", "success_frame", "sub_names", "sub_ends", "wrong_object", "path")


def row(**kw) -> dict:
    r = dict.fromkeys(FIELDS)
    unknown = set(kw) - set(FIELDS)
    if unknown:
        raise KeyError(unknown)
    r.update(kw)
    r["task_id"] = T.task_index(r["suite"], r["task"])
    r["held"] = T.held_name(r["suite"], r["task"])
    return r


def hdf5_rows() -> list[dict]:
    out = []
    for suite, task in T.all_tasks():
        lab = L.task_labels(suite, task)
        for k in range(50):
            d = L.demo_label(suite, task, k)
            out.append(row(id=S.hdf5_id(suite, task, k), source="hdf5", suite=suite, task=task,
                           role=SP.role_of("hdf5", suite, task, demo=k), instruction=T.language(suite, task), demo=k,
                           n_frames=d["T"], success=d["success"], success_any=d["success_any"],
                           success_frame=d["end_frames"][-1] if d["success"] and d["end_frames"] else None,
                           sub_names=d["names"], sub_ends=d["end_frames"], path=T.hdf5_path(suite, task)))
        assert lab["suite"] == suite and lab["task"] == task
    return out


@functools.lru_cache(maxsize=None)
def gx_episodes(suite: str) -> list[dict]:
    """[{episode_index, task, length, rank}], rank = position among the task's episodes in episode_index order (the
    critic's crit.data.gx_episodes)."""
    l2t = T.language_to_task()
    eps = []
    with open(f"{P.GX_ROOT}/{suite}/meta/episodes.jsonl") as f:
        for line in f:
            d = json.loads(line)
            eps.append({"episode_index": int(d["episode_index"]), "task": l2t[(suite, d["tasks"][0].strip().lower())],
                        "length": int(d["length"])})
    eps.sort(key=lambda e: e["episode_index"])
    counts: dict[str, int] = {}
    for e in eps:
        e["rank"] = counts.get(e["task"], 0)
        counts[e["task"]] = e["rank"] + 1
    return eps


def gx_rows() -> list[dict]:
    out = []
    for suite in T.LIBERO40:
        for e in gx_episodes(suite):
            out.append(row(id=S.gx_id(suite, e["episode_index"]), source="gxllll", suite=suite, task=e["task"],
                           role=SP.role_of("gxllll", suite, e["task"], gx_rank=e["rank"]),
                           instruction=T.language(suite, e["task"]), episode_index=e["episode_index"], rank=e["rank"],
                           n_frames=e["length"], success=False, path=S.gx_path(suite, e["episode_index"])))
    return out


def mh_tasks() -> list[str]:
    tasks = sorted(d[: -len("_demo")] for d in os.listdir(P.MH_ROOT) if d.endswith("_demo"))
    for t in tasks:
        if t not in T.task_map()["libero_spatial"]:
            raise ValueError(f"unknown minhao task {t}")
    return tasks


def mh_rows() -> list[dict]:
    out = []
    for task in mh_tasks():
        for k in range(50):
            with open(f"{S.mh_dir(task, k)}/_result.json") as f:
                r = json.load(f)
            for t in r["branch_indices"]:
                for rung in MH_RUNGS:
                    b = r["branches"][str(t)][rung]
                    if not b["ok"]:
                        raise ValueError(f"minhao {task} demo {k} branch {t} {rung} not ok")
                    n = int(t) + int(b["n_steps_executed"])
                    out.append(row(id=S.mh_id(task, k, t, rung), source="minhao", suite="libero_spatial", task=task,
                                   role=SP.role_of("minhao", "libero_spatial", task, demo=k),
                                   instruction=T.language("libero_spatial", task), demo=k, branch_index=int(t),
                                   rung=rung, n_frames=n, success=bool(b["success_final"]),
                                   success_any=bool(b["success_any"]),
                                   path=f"{S.mh_dir(task, k)}/history_{t}.npz|branch_{t}_{rung}.npz"))
    return out


def stage1_rows() -> list[dict]:
    return hdf5_rows() + gx_rows() + mh_rows()


# ---------------------------------------------------------------------------------------------------------------------
# stage 2: the new rollouts

ROLLOUT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def rollout_cells() -> list[tuple]:
    """The 336 cells of GOAL.md 3.2 as (model, step, instruction, suite, task_id) (same lists as scripts/cells.py)."""
    held = [T.HELD_IDX[k] for k in ("S1", "S2", "O1", "O2")]
    train = [(s, T.task_index(s, t)) for s, t in T.rollout_tasks()]
    cells = [(m, st, "true", s, i) for m in ("b32", "b36", "b0") for st in (10000, 20000, 29999) for s, i in held]
    cells += [(m, 29999, ins, s, i) for m in ("b32", "b36", "b0") for ins in ("butter", "empty")
              for s, i in (T.HELD_IDX["O1"], T.HELD_IDX["O2"])]
    cells += [(m, st, "true", s, i) for m in ("b32", "b36", "b0") for st in (10000, 29999) for s, i in train]
    cells += [(m, 29999, "empty", s, i) for m in ("b32", "b0") for s, i in train]
    return cells


# layout_eval records 'in the basket' (Object scenes) / 'on the plate' (bowls in scenes with a plate) for every object; that
# is the task's own goal region only in LIBERO-Spatial and LIBERO-Object, so the flag is kept for these two suites
WRONG_OBJECT_SUITES = ("libero_spatial", "libero_object")


def goal_target(suite: str, task: str) -> str | None:
    """The single object an On/In goal predicate moves (for the 'another object in the target region' flag)."""
    lab = L.task_labels(suite, task)
    moved = [g[1] for g in lab["goal_predicates"] if g[0].lower() in ("in", "on")]
    return moved[0] if len(moved) == 1 else None


def wrong_object_flag(layout_trial: dict, target: str | None) -> bool | None:
    g = layout_trial.get("goal_predicates") or {}
    if not g or target is None or target not in g:
        return None
    return any(bool(v["at_end"]) for k, v in g.items() if k != target)


def _rollout_cell_rows(cell: tuple) -> list[dict]:
    import numpy as np

    model, step, instr, suite, tid = cell
    d = S.rollout_cell_dir(model, step, instr, suite)
    res = json.load(open(f"{d}/task_{tid:02d}.json"))
    lay = json.load(open(f"{d}/task_{tid:02d}.layout.json"))
    rec = json.load(open(f"{d}/task_{tid:02d}.rec.json"))
    if not rec["check"]["ok"]:
        raise ValueError(f"recorder check failed for {cell}")
    task = res["task_name"]
    canon = L.task_labels(suite, task)["canonical_implicit"]
    target = goal_target(suite, task)
    lay_by_init = {t["init_state"]: t for t in lay["trials"]}
    out = []
    for tr in res["trials"]:
        i = tr["init_state"]
        path = S.rollout_path(model, step, instr, suite, tid, i)
        z = np.load(path)
        meta = json.loads(bytes(z["meta_json"]))
        subs = L.rollout_subtasks(meta, z["preds"], z["grasps"], z["aux"], canon)
        F = int(meta["num_frames"])
        assert meta["success"] == tr["success"] and F == (tr["steps"] + 2 if tr["success"] else tr["steps"] + 1)
        out.append(row(id=S.rollout_id(model, step, instr, suite, tid, i), source="rollout", suite=suite, task=task,
                       role=SP.role_of("rollout", suite, task, init_state=i), instruction=res["prompt"],
                       model=model, step=int(step), instruction_condition=instr,
                       policy_prompt=res["instruction"]["prompt"], init_state=i, n_frames=F,
                       success=bool(tr["success"]), success_frame=meta["success_frame"],
                       sub_names=[s["name"] for s in subs], sub_ends=[int(s["end"]) for s in subs],
                       wrong_object=(wrong_object_flag(lay_by_init[i], target) if suite in WRONG_OBJECT_SUITES else None),
                       path=path))
    return out


def rollout_rows(workers: int = 32) -> list[dict]:
    import multiprocessing as mp

    cells = rollout_cells()
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(_rollout_cell_rows, cells, chunksize=1)
    return [r for p in parts for r in p]


def write(rows: list[dict], path: str = P.EPISODES) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=False) + "\n")
    os.replace(tmp, path)


@functools.lru_cache(maxsize=2)
def load(path: str = P.EPISODES) -> tuple[dict, ...]:
    with open(path) as f:
        return tuple(json.loads(line) for line in f)


def by_id(path: str = P.EPISODES) -> dict[str, dict]:
    return {e["id"]: e for e in load(path)}


def reference_demo(suite: str, task: str, demo: int | None = None) -> str:
    """The reference demo of the task: demo 0, or demo 1 for demo 0 itself (critic's protocol)."""
    return S.hdf5_id(suite, task, 1 if demo == 0 else 0)
