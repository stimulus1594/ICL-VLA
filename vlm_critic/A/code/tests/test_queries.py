"""Query construction (GOAL.md 3.4): the task's own instruction, frames, references, time points."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

from vc import episodes as E
from vc import paths as P
from vc import queries as Q
from vc import tasks as T


@pytest.fixture(scope="module")
def eps():
    return {e["id"]: e for e in E.load()}


def _files():
    return sorted(glob.glob(f"{P.QUERIES}/*_*_*.jsonl"))


def test_instruction_is_the_tasks_own(eps):
    for p in _files():
        with open(p) as f:
            for line in f:
                q = json.loads(line)
                e = eps[q["episode"]]
                assert q["instruction"] == T.language(e["suite"], e["task"]) == e["instruction"], q["qid"]
                if e["source"] == "rollout":  # task_XX.json top-level prompt, not the instruction given to the policy
                    with open(f"{os.path.dirname(e['path'])}/../task_{e['task_id']:02d}.json") as g:
                        assert json.load(g)["prompt"] == q["instruction"]


def test_frame_rules(eps):
    assert Q.done_frames(0) == [0]
    assert Q.done_frames(7) == list(range(8))
    assert Q.done_frames(140) == [int(x) for x in np.round(np.linspace(0, 140, 8))]
    assert Q.sub_frames(3) == [0, 0, 3] and Q.sub_frames(25) == [15, 20, 25]
    assert Q.time_points(23, 5) == [0, 5, 10, 15, 20, 22]
    for p in _files():
        with open(p) as f:
            for i, line in enumerate(f):
                if i > 3000:
                    break
                q = json.loads(line)
                e = eps[q["episode"]]
                if q["type"] == "done":
                    assert q["top"] == Q.done_frames(q["t"]) and q["wrist"] == [q["t"]]
                    assert 0 <= q["t"] < e["n_frames"]
                elif q["type"] == "sub":
                    assert q["top"] == Q.sub_frames(q["t"]) and q["wrist"] == [q["t"]]
                    ref = eps[q["ref_episode"]]
                    assert ref["source"] == "hdf5" and ref["task"] == e["task"]
                    assert ref["demo"] == (1 if e.get("demo") == 0 and e["source"] == "hdf5" else 0)
                    assert q["ref_frame"] == ref["sub_ends"][q["k"]] and q["subtask"] == ref["sub_names"][q["k"]]
                    assert q["M"] == len(ref["sub_names"])


def test_sub_labels(eps):
    with open(f"{P.QUERIES}/demo_gx_test_unseen_sub.jsonl") as f:
        for line in f:
            q = json.loads(line)
            e = eps[q["episode"]]
            own = dict(zip(e["sub_names"], e["sub_ends"]))
            exp = int(q["subtask"] in own and own[q["subtask"]] <= q["t"])
            assert q["label"] == exp


def test_demo_gx_counts():
    with open(f"{P.QUERIES}/summary.json") as f:
        s = json.load(f)
    assert s["demo_gx_test_unseen_done.jsonl"]["episodes"] == 198 + 152
    assert s["demo_gx_test_unseen_sub.jsonl"]["episodes"] == 200
    assert s["branch_test_unseen_done.jsonl"]["episodes"] == 1800
    assert s["demo_gx_test_unseen_gvl.jsonl"]["episodes"] == 198


def test_gvl_shuffle():
    shown, ordered = Q.gvl_frames(100, Q.GVL_SEED)
    assert sorted(shown) == sorted(ordered) and shown != ordered and len(set(ordered)) == 16


def test_subset_rule():
    qs = Q.load("demo_gx", "val", "sub")
    half = Q.subset(qs, 0.5)
    third = Q.subset(qs, 1 / 3)
    e_all, e_half, e_third = ({q["episode"] for q in x} for x in (qs, half, third))
    assert e_third <= e_half <= e_all and 0.45 < len(e_half) / len(e_all) <= 0.6
    by_task = {}
    for q in half:
        by_task.setdefault(q["task"], set()).add(q["episode"])
    assert len(by_task) == len({q["task"] for q in qs})  # every task keeps episodes
    un = Q.load("demo_gx", "test_unseen", "done")
    assert Q.subset(un, 0.25) == un  # test_unseen is never reduced
    assert Q.choose_fraction(1000, 5000) == 1.0 and Q.choose_fraction(2000, 9000) == 0.5
