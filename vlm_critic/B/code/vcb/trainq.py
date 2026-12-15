"""Training queries (vlm_critic/GOAL.md 5.3): the vc query rules of section 3.4 on train-role episodes only, with the two
differences the task allows: the time points are drawn at random inside the episode, and the reference demo of a sub
query is a random other training demo of the same task (the test rule uses demo 0, demo 1 for demo 0 itself).

One query = the dict vc.queries builds for one time point (done_query / sub_query below reproduce vc.queries.done_queries
and vc.queries.sub_queries for a single t; tests/test_trainq.py checks that, iterated over the test time points with the
test reference, they give A's val query files line for line).

Datasets and strata. Queries come in blocks (64 for SFT = one global batch, 32 for GRPO = one step's prompts); every block
holds a fixed count of each (source, type, label) cell, so every batch is half positives, half negatives, stratified by
source and query type. The blocks are shuffled inside, the training samplers read the file in order.

  demo   hdf5 demos: done (frames before the last subtask end are negatives, from it on positives) and sub
  x      demo plus gxllll training failures (all negatives): half of the done negatives come from gxllll
  s      demo plus the new training rollouts and minhao training continuations (minhao 10 of 64 = 15.6% <= 20%)

Cells and draws
  done hdf5      demos whose last frame meets the goal (label success; the other 27 of 6,500 demos have no done query in
                 the test sets either); label 1: t uniform in [success_frame, T-1]; label 0: t uniform in [0, success_frame)
  done gxllll    label 0: t uniform in [0, T-1]
  done rollout   label 1: a success, t uniform in [success_frame, T-1] (the success frame is the last frame); label 0: an
                 episode uniform over all, t uniform over its frames with label 0
  done minhao    labels exist at frames 0 and T-1 only; label 1: a success, t = T-1; label 0: half frame 0 of a random
                 continuation, half the last frame of a random failure
  sub (hdf5, rollout)  episode uniform (hdf5: demos with subtasks), reference uniform over the other training demos of
                 the task that have subtasks, k uniform over the reference's subtasks; label 1: t uniform in [end, T-1]
                 where end is the episode's end frame of the same subtask; label 0: t uniform in [0, end), or over all
                 frames when the episode never completes it. Infeasible draws are redrawn.
"""

from __future__ import annotations

import collections
import json
import os
import zlib

import numpy as np

from vc import episodes as E
from vc import labels as L
from vc import queries as Q

ROLE = "train"
BLOCK_SFT = 64
BLOCK_GRPO = 32
CELLS = {
    "demo": [("hdf5", "done", 1, 16), ("hdf5", "done", 0, 16), ("hdf5", "sub", 1, 16), ("hdf5", "sub", 0, 16)],
    "x": [("hdf5", "done", 1, 16), ("hdf5", "done", 0, 8), ("gxllll", "done", 0, 8), ("hdf5", "sub", 1, 16),
          ("hdf5", "sub", 0, 16)],
    "s": [("hdf5", "done", 1, 5), ("rollout", "done", 1, 6), ("minhao", "done", 1, 5),
          ("hdf5", "done", 0, 5), ("rollout", "done", 0, 6), ("minhao", "done", 0, 5),
          ("hdf5", "sub", 1, 8), ("rollout", "sub", 1, 8), ("hdf5", "sub", 0, 8), ("rollout", "sub", 0, 8)],
    # GRPO prompts of data s, blocks of 32 (minhao 4 of 32 = 12.5%)
    "s32": [("hdf5", "done", 1, 3), ("rollout", "done", 1, 3), ("minhao", "done", 1, 2),
            ("hdf5", "done", 0, 3), ("rollout", "done", 0, 3), ("minhao", "done", 0, 2),
            ("hdf5", "sub", 1, 4), ("rollout", "sub", 1, 4), ("hdf5", "sub", 0, 4), ("rollout", "sub", 0, 4)],
}


# ---------------------------------------------------------------------------------------------------------------------
# one query (vc.queries rules for a single time point)

def done_query(ep: dict, t: int, set_name: str, role: str) -> dict:
    """vc.queries.done_queries(ep, ...) restricted to time point t."""
    q = {**Q._base(ep, set_name, role, "done"), "t": t, "is_first": t == 0, "is_last": t == ep["n_frames"] - 1,
         "top": Q.done_frames(t), "wrist": [t], "label": Q.done_label(ep, t)}
    if ep["source"] == "minhao":
        q["label_any"] = 0 if t == 0 else int(ep["success_any"])
    return q


def sub_query(ep: dict, ref: dict, k: int, t: int, set_name: str, role: str) -> dict:
    """vc.queries.sub_queries(ep, ref, ...) restricted to time point t and the reference's k-th subtask."""
    names = L.task_subtask_names(ep["suite"], ep["task"])
    nm, rf = ref["sub_names"][k], ref["sub_ends"][k]
    return {**Q._base(ep, set_name, role, "sub"), "t": t, "is_last": t == ep["n_frames"] - 1, "k": k,
            "M": len(ref["sub_names"]), "subtask": nm, "subtask_text": L.subtask_text(nm, names),
            "ref_episode": ref["id"], "ref_frame": int(rf), "ref_top": [int(rf)], "ref_wrist": [int(rf)],
            "top": Q.sub_frames(t), "wrist": [t], "label": Q.sub_label(ep, nm, t)}


# ---------------------------------------------------------------------------------------------------------------------
# test-rule generation from the same builders (for the line-for-line check against A's val files)

def test_rule_queries(eps: list[dict], set_name: str, role: str, qtype: str) -> list[dict]:
    by_id = {e["id"]: e for e in eps}
    out = []
    if set_name == "demo_gx":
        demos = [e for e in eps if e["source"] == "hdf5" and e["role"] == role]
        if qtype == "done":
            with_gx = Q.gx_tasks()
            for e in demos:
                if e["success"] and (e["suite"], e["task"]) in with_gx:
                    out += [done_query(e, t, set_name, role) for t in Q.time_points(e["n_frames"], 5)]
            for e in eps:
                if e["source"] == "gxllll" and e["role"] == role:
                    out += [done_query(e, t, set_name, role) for t in Q.time_points(e["n_frames"], 10)]
        elif qtype == "sub":
            for e in demos:
                ref = by_id[E.reference_demo(e["suite"], e["task"], e["demo"])]
                for t in Q.time_points(e["n_frames"], 5):
                    out += [sub_query(e, ref, k, t, set_name, role) for k in range(len(ref["sub_names"]))]
    elif set_name == "branch" and qtype == "done":
        for e in eps:
            if e["source"] == "minhao" and e["role"] == role:
                out += [done_query(e, t, set_name, role) for t in (0, e["n_frames"] - 1)]
    elif set_name == "rollout":
        if qtype == "done":
            for e in eps:
                if e["source"] == "rollout" and e["role"] == role:
                    out += [done_query(e, t, set_name, role) for t in Q.time_points(e["n_frames"], 10)]
        elif qtype == "sub":
            for e in Q.sub_subset(eps, role):
                ref = by_id[E.reference_demo(e["suite"], e["task"])]
                for t in Q.time_points(e["n_frames"], 5):
                    out += [sub_query(e, ref, k, t, set_name, role) for k in range(len(ref["sub_names"]))]
    else:
        raise ValueError((set_name, qtype))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# random training queries

class Sampler:
    """Draws training queries of one (source, type, label) cell from the train-role episodes."""

    def __init__(self, eps: list[dict], rng: np.random.Generator):
        self.rng = rng
        train = [e for e in eps if e["role"] == ROLE]
        for e in train:
            if e["held"] is not None:
                raise AssertionError(f"held-out episode with role train: {e['id']}")
        self.pool = collections.defaultdict(list)
        for e in train:
            self.pool[e["source"]].append(e)
        self.refs = collections.defaultdict(list)  # (suite, task) -> training demos with subtasks
        for e in self.pool["hdf5"]:
            if e["sub_names"]:
                self.refs[(e["suite"], e["task"])].append(e)
        self.done_pools = {
            "hdf5": [e for e in self.pool["hdf5"] if e["success"] and e["success_frame"] is not None
                     and e["success_frame"] >= 1],
            "gxllll": self.pool["gxllll"],
            "rollout": self.pool["rollout"],
            "minhao": self.pool["minhao"],
        }
        self.done_pos = {
            "hdf5": self.done_pools["hdf5"],
            "rollout": [e for e in self.pool["rollout"] if e["success"] and e["success_frame"] is not None],
            "minhao": [e for e in self.pool["minhao"] if e["success"]],
        }
        self.mh_fail = [e for e in self.pool["minhao"] if not e["success"]]
        self.sub_pools = {
            "hdf5": [e for e in self.pool["hdf5"] if e["sub_names"] and len(self.refs[(e["suite"], e["task"])]) > 1],
            "rollout": [e for e in self.pool["rollout"] if self.refs[(e["suite"], e["task"])]],
        }

    def _pick(self, xs):
        return xs[int(self.rng.integers(len(xs)))]

    def _uniform(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi]."""
        return int(self.rng.integers(lo, hi + 1))

    def done(self, source: str, label: int) -> dict:
        for _ in range(1000):
            if source == "minhao":
                if label == 1:
                    e = self._pick(self.done_pos["minhao"])
                    t = e["n_frames"] - 1
                elif self.rng.random() < 0.5:
                    e, t = self._pick(self.pool["minhao"]), 0
                else:
                    e = self._pick(self.mh_fail)
                    t = e["n_frames"] - 1
            elif label == 1:
                e = self._pick(self.done_pos[source])
                t = self._uniform(e["success_frame"], e["n_frames"] - 1)
            else:
                e = self._pick(self.done_pools[source])
                sf = e["success_frame"] if e["success"] and e["success_frame"] is not None else None
                if source == "gxllll" or sf is None:
                    t = self._uniform(0, e["n_frames"] - 1)
                elif sf >= 1:
                    t = self._uniform(0, sf - 1)
                else:
                    continue
            q = done_query(e, t, "train", ROLE)
            if q["label"] != label:
                raise AssertionError(f"done draw {source} {label} gave label {q['label']} ({e['id']} t={t})")
            return q
        raise RuntimeError(f"no done query for {source} {label}")

    def sub(self, source: str, label: int) -> dict:
        for _ in range(1000):
            e = self._pick(self.sub_pools[source])
            refs = [r for r in self.refs[(e["suite"], e["task"])] if r["id"] != e["id"]]
            if not refs:
                continue
            ref = self._pick(refs)
            k = int(self.rng.integers(len(ref["sub_names"])))
            nm = ref["sub_names"][k]
            ends = dict(zip(e["sub_names"] or [], e["sub_ends"] or []))
            end = ends.get(nm)
            n = e["n_frames"]
            if label == 1:
                if end is None or end > n - 1:
                    continue
                t = self._uniform(max(0, end), n - 1)
            elif end is None:
                t = self._uniform(0, n - 1)
            elif end >= 1:
                t = self._uniform(0, min(end, n) - 1)
            else:
                continue
            q = sub_query(e, ref, k, t, "train", ROLE)
            if q["label"] != label:
                raise AssertionError(f"sub draw {source} {label} gave label {q['label']} ({e['id']} t={t})")
            return q
        raise RuntimeError(f"no sub query for {source} {label}")


def generate(eps: list[dict], dataset: str, n_queries: int, seed: int | None = None) -> list[dict]:
    """n_queries training queries of a dataset (rounded up to whole blocks), blocks shuffled inside."""
    cells = CELLS[dataset]
    block = sum(c[3] for c in cells)
    seed = zlib.crc32(dataset.encode()) if seed is None else seed
    rng = np.random.default_rng(seed)
    sm = Sampler(eps, rng)
    n_blocks = -(-n_queries // block)
    out = []
    for b in range(n_blocks):
        rows = []
        for source, qtype, label, count in cells:
            for _ in range(count):
                q = sm.done(source, label) if qtype == "done" else sm.sub(source, label)
                q["cell"] = f"{source}/{qtype}/{label}"
                rows.append(q)
        for i in rng.permutation(len(rows)):
            out.append({"qid": f"train/{dataset}/{len(out):07d}", "block": b, **rows[int(i)]})
    return out


def write(rows: list[dict], path: str) -> dict:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return summary(rows)


def summary(rows: list[dict]) -> dict:
    cells = collections.Counter(r["cell"] for r in rows)
    return {"queries": len(rows), "blocks": len({r["block"] for r in rows}), "positives": sum(r["label"] for r in rows),
            "episodes": len({r["episode"] for r in rows}),
            "ref_episodes": len({r["ref_episode"] for r in rows if "ref_episode" in r}),
            "roles": dict(collections.Counter(r["role"] for r in rows)),
            "sources": dict(collections.Counter(r["source"] for r in rows)),
            "types": dict(collections.Counter(r["type"] for r in rows)), "cells": dict(sorted(cells.items()))}


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]
