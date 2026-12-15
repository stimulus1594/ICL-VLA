"""done / sub / gvl queries (vlm_critic/GOAL.md 3.4, 3.5): every method sees exactly the frames, reference, instruction
and label written in the query files data/queries/<set>_<role>_<type>.jsonl.

done   at frame t: top frames round(linspace(0, t, 8)) (numpy rounding, duplicates removed), the wrist frame t, the
       task's own instruction. Label: every goal predicate holds at frame t (hdf5: t >= the last subtask end frame;
       gxllll: 0; minhao: 0 at frame 0, success_final at the last frame, label_any = success_any; rollouts: the recorded
       predicates).
sub    at frame t for the k-th subtask of the reference demo (demo 0 of the task, demo 1 for demo 0 itself): the reference's
       top and wrist frames at its k-th subtask end frame, the episode's top frames t-10, t-5, t (frame 0 where t < 10 /
       t < 5) and wrist frame t, the subtask text, the task instruction. Label: the episode's own subtask of the same name
       has ended at or before t (0 if the episode has no such subtask).
gvl    16 frames round(linspace(0, T-1, 16)) shuffled by numpy default_rng(0).permutation(16) (seed 0, the same
       permutation for every query; zs_gvl only, test_unseen only).

Time points: hdf5 every 5 frames plus the last frame (done and sub); gxllll done every 10 frames plus the last; minhao
done frames 0 and last; rollout done every 10 frames plus the last; rollout sub every 5 frames plus the last, on a fixed
subset (sub_subset).

Sets and roles
  demo_gx  hdf5 demos vs gxllll failures. done: val / test_seen on the demos of the 36 LIBERO-40 training tasks (the
           tasks with gxllll failures, the AUC set of the critic) and their gxllll failures; test_unseen on the 198 demos
           of S1 S2 O1 O2 whose last frame meets the goal and their 152 failures. Demos whose last frame does not meet the
           goal (label success False, 27 of 6,500) have no done query. sub: every demo of the role (126 training tasks for
           val / test_seen, all 200 demos for test_unseen).
  branch   minhao continuations, done at frames 0 and last (val demos 40-44, test_seen 45-49, test_unseen S1 S2).
  rollout  the new rollouts (stage 2).
"""

from __future__ import annotations

import collections
import json
import os

import numpy as np

from vc import episodes as E
from vc import labels as L
from vc import paths as P
from vc import tasks as T

N_DONE_FRAMES = 8
N_GVL_FRAMES = 16
SUB_OFFSETS = (10, 5, 0)
SETS = ("demo_gx", "rollout", "branch")
ROLES = ("val", "test_seen", "test_unseen")


def done_frames(t: int) -> list[int]:
    x = np.round(np.linspace(0, t, N_DONE_FRAMES)).astype(int)
    return sorted(set(int(v) for v in x))


def sub_frames(t: int) -> list[int]:
    return [max(0, t - o) for o in SUB_OFFSETS]


def gvl_frames(n_frames: int, qseed: int) -> tuple[list[int], list[int]]:
    """(frames in presentation order, the same frames in time order)."""
    x = [int(v) for v in np.round(np.linspace(0, n_frames - 1, N_GVL_FRAMES)).astype(int)]
    perm = np.random.default_rng(qseed).permutation(len(x))
    return [x[i] for i in perm], x


def time_points(n_frames: int, every: int) -> list[int]:
    return sorted(set(range(0, n_frames, every)) | {n_frames - 1})


def done_label(ep: dict, t: int) -> int:
    s = ep["source"]
    if s == "hdf5":
        return int(ep["success_frame"] is not None and t >= ep["success_frame"])
    if s == "gxllll":
        return 0
    if s == "minhao":
        if t == 0:
            return 0
        if t == ep["n_frames"] - 1:
            return int(ep["success"])
        raise ValueError("minhao done labels exist for frames 0 and last only")
    if s == "rollout":
        return int(ep["success_frame"] is not None and t >= ep["success_frame"])
    raise ValueError(s)


def sub_label(ep: dict, name: str, t: int) -> int:
    names, ends = ep["sub_names"] or [], ep["sub_ends"] or []
    for n, e in zip(names, ends):
        if n == name:
            return int(e <= t)
    return 0


def _base(ep: dict, set_name: str, role: str, qtype: str) -> dict:
    return {"set": set_name, "role": role, "type": qtype, "episode": ep["id"], "source": ep["source"],
            "suite": ep["suite"], "task": ep["task"], "held": ep["held"], "n_frames": ep["n_frames"],
            "instruction": ep["instruction"]}


def done_queries(ep: dict, set_name: str, role: str, every: int | None) -> list[dict]:
    pts = [0, ep["n_frames"] - 1] if every is None else time_points(ep["n_frames"], every)
    out = []
    for t in pts:
        q = {**_base(ep, set_name, role, "done"), "t": t, "is_first": t == 0, "is_last": t == ep["n_frames"] - 1,
             "top": done_frames(t), "wrist": [t], "label": done_label(ep, t)}
        if ep["source"] == "minhao":
            q["label_any"] = 0 if t == 0 else int(ep["success_any"])
        out.append(q)
    return out


def sub_queries(ep: dict, ref: dict, set_name: str, role: str, every: int) -> list[dict]:
    names = L.task_subtask_names(ep["suite"], ep["task"])
    out = []
    M = len(ref["sub_names"])
    for t in time_points(ep["n_frames"], every):
        for k, (nm, rf) in enumerate(zip(ref["sub_names"], ref["sub_ends"])):
            out.append({**_base(ep, set_name, role, "sub"), "t": t, "is_last": t == ep["n_frames"] - 1, "k": k, "M": M,
                        "subtask": nm, "subtask_text": L.subtask_text(nm, names), "ref_episode": ref["id"],
                        "ref_frame": int(rf), "ref_top": [int(rf)], "ref_wrist": [int(rf)], "top": sub_frames(t),
                        "wrist": [t], "label": sub_label(ep, nm, t)})
    return out


GVL_SEED = 0


def gvl_query(ep: dict, set_name: str, role: str) -> dict:
    shown, ordered = gvl_frames(ep["n_frames"], GVL_SEED)
    return {**_base(ep, set_name, role, "gvl"), "frames": shown, "frames_time_order": ordered, "first_frame": 0,
            "shuffle_seed": GVL_SEED, "success": int(bool(ep["success"]))}


# ---------------------------------------------------------------------------------------------------------------------

def gx_tasks() -> set[tuple[str, str]]:
    return set(T.rollout_tasks()) | set(T.held_tasks())


def demo_gx(eps: list[dict]) -> dict[tuple[str, str], list[dict]]:
    by_id = {e["id"]: e for e in eps}
    with_gx = gx_tasks()
    out = collections.defaultdict(list)
    for role in ROLES:
        demos = [e for e in eps if e["source"] == "hdf5" and e["role"] == role]
        fails = [e for e in eps if e["source"] == "gxllll" and e["role"] == role]
        for e in demos:
            if e["success"] and (e["suite"], e["task"]) in with_gx:
                out[(role, "done")] += done_queries(e, "demo_gx", role, 5)
        for e in fails:
            out[(role, "done")] += done_queries(e, "demo_gx", role, 10)
        for e in demos:
            ref = by_id[E.reference_demo(e["suite"], e["task"], e["demo"])]
            out[(role, "sub")] += sub_queries(e, ref, "demo_gx", role, 5)
        if role == "test_unseen":
            out[(role, "gvl")] += [gvl_query(e, "demo_gx", role) for e in demos if e["success"]]
    return out


def branch(eps: list[dict]) -> dict[tuple[str, str], list[dict]]:
    out = collections.defaultdict(list)
    for role in ROLES:
        for e in eps:
            if e["source"] == "minhao" and e["role"] == role:
                out[(role, "done")] += done_queries(e, "branch", role, None)
    return out


def sub_subset(eps: list[dict], role: str, seed: int = 0) -> list[dict]:
    """Fixed subset of rollouts with sub queries: test_unseen 200 per held-out task (100 successes and 100 failures; all
    successes if fewer, failures fill up to 200); val / test_seen 10 per training task. numpy default_rng(seed), episodes
    in index order."""
    rng = np.random.default_rng(seed)
    by_task = collections.defaultdict(list)
    for e in eps:
        if e["source"] == "rollout" and e["role"] == role:
            by_task[(e["suite"], e["task"])].append(e)
    out = []
    for key in sorted(by_task):
        group = by_task[key]
        if role == "test_unseen":
            succ = [e for e in group if e["success"]]
            fail = [e for e in group if not e["success"]]
            ns = min(100, len(succ))
            pick_s = [succ[i] for i in sorted(rng.choice(len(succ), ns, replace=False))] if ns else []
            nf = min(200 - ns, len(fail))
            pick_f = [fail[i] for i in sorted(rng.choice(len(fail), nf, replace=False))] if nf else []
            out += pick_s + pick_f
        else:
            out += [group[i] for i in sorted(rng.choice(len(group), min(10, len(group)), replace=False))]
    return out


def rollout(eps: list[dict]) -> dict[tuple[str, str], list[dict]]:
    by_id = {e["id"]: e for e in eps}
    out = collections.defaultdict(list)
    for role in ROLES:
        rs = [e for e in eps if e["source"] == "rollout" and e["role"] == role]
        for e in rs:
            out[(role, "done")] += done_queries(e, "rollout", role, 10)
        for e in sub_subset(eps, role):
            ref = by_id[E.reference_demo(e["suite"], e["task"])]
            out[(role, "sub")] += sub_queries(e, ref, "rollout", role, 5)
        if role == "test_unseen":
            out[(role, "gvl")] += [gvl_query(e, "rollout", role) for e in rs]
    return out


def query_path(set_name: str, role: str, qtype: str) -> str:
    return f"{P.QUERIES}/{set_name}_{role}_{qtype}.jsonl"


# ---------------------------------------------------------------------------------------------------------------------
# subset rule for expensive methods (GOAL.md 3.4: fixed before any test query is run, recorded in DONE_STAGE1.json)

SUBSET_FRACTIONS = (1.0, 1 / 2, 1 / 3, 1 / 4)
BUDGET_SECONDS = 2 * 3600  # all val and test queries of one method on 8 GPUs


def kept_episodes(queries: list[dict], fraction: float) -> set[str]:
    """Episodes kept at a fraction: inside each task the episodes of the file sorted by sha256 of their id, the first
    ceil(fraction * n) kept (nested: a smaller fraction keeps a subset of a larger one)."""
    import hashlib
    import math

    by_task = collections.defaultdict(set)
    for q in queries:
        by_task[(q["suite"], q["task"])].add(q["episode"])
    keep = set()
    for eps in by_task.values():
        order = sorted(eps, key=lambda e: hashlib.sha256(e.encode()).hexdigest())
        keep.update(order[:math.ceil(fraction * len(order) - 1e-9)])
    return keep


def subset(queries: list[dict], fraction: float) -> list[dict]:
    """Queries of the kept episodes. Only val and test_seen files are reduced; test_unseen files (done and sub) never."""
    if fraction >= 1.0 or not queries or queries[0]["role"] == "test_unseen":
        return list(queries)
    keep = kept_episodes(queries, fraction)
    return [q for q in queries if q["episode"] in keep]


def choose_fraction(seconds_full_unseen: float, seconds_full_other: float) -> float:
    """Largest fraction in SUBSET_FRACTIONS with unseen + fraction * (val + test_seen) <= the budget (estimates from the
    val throughput of the method, both on 8 GPUs, startup included in seconds_full_unseen)."""
    for f in SUBSET_FRACTIONS:
        if seconds_full_unseen + f * seconds_full_other <= BUDGET_SECONDS:
            return f
    return SUBSET_FRACTIONS[-1]


def write_set(set_name: str, qs: dict[tuple[str, str], list[dict]]) -> dict[str, dict]:
    os.makedirs(P.QUERIES, exist_ok=True)
    info = {}
    for (role, qtype), rows in sorted(qs.items()):
        path = query_path(set_name, role, qtype)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for i, q in enumerate(rows):
                f.write(json.dumps({"qid": f"{set_name}/{role}/{qtype}/{i:07d}", **q}) + "\n")
        os.replace(tmp, path)
        info[os.path.basename(path)] = {"queries": len(rows), "episodes": len({q["episode"] for q in rows}),
                                        "positives": int(sum(q.get("label", 0) for q in rows))}
    return info


def load(set_name: str, role: str, qtype: str) -> list[dict]:
    with open(query_path(set_name, role, qtype)) as f:
        return [json.loads(line) for line in f]
