"""Subtask end frames inside the episodes, done labels consistent with the success frame, subtask texts (GOAL.md 8 A-M1)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vc import episodes as E
from vc import labels as L
from vc import queries as Q
from vc import tasks as T


@pytest.fixture(scope="module")
def eps():
    return list(E.load())


def test_subtask_ends_inside_episode(eps):
    n = 0
    for e in eps:
        if e["sub_ends"] is None:
            continue
        for x in e["sub_ends"]:
            assert 0 <= x < e["n_frames"], (e["id"], x, e["n_frames"])
        assert list(e["sub_ends"]) == sorted(e["sub_ends"]), e["id"]
        assert len(e["sub_names"]) == len(e["sub_ends"])
        n += 1
    assert n >= 6500


def test_hdf5_frames_are_label_steps_minus_one(eps):
    e = next(x for x in eps if x["source"] == "hdf5" and x["task"].startswith("KITCHEN_SCENE3_turn_on_the_stove")
             and x["demo"] == 0)
    raw = L.task_labels(e["suite"], e["task"])["demos"]["demo_0"]
    assert e["sub_ends"] == [s["end"] - 1 for s in raw["subtasks"]]
    assert e["n_frames"] == raw["T"]


def test_success_flags(eps):
    hd = [e for e in eps if e["source"] == "hdf5"]
    bad = [e for e in hd if not e["success"]]
    assert len(hd) == 6500 and len(bad) == 27
    s2 = sorted(e["demo"] for e in bad if e["held"] == "S2")
    assert s2 == [21, 45]
    assert not any(e["success"] for e in eps if e["source"] == "gxllll")


def test_done_labels_match_success_frame(eps):
    by = {e["id"]: e for e in eps}
    for name in ("demo_gx_val_done", "demo_gx_test_unseen_done", "branch_test_unseen_done") + tuple(
            f"rollout_{r}_done" for r in Q.ROLES):
        p = f"{Q.P.QUERIES}/{name}.jsonl"
        try:
            f = open(p)
        except FileNotFoundError:
            continue
        with f:
            for line in f:
                q = json.loads(line)
                e = by[q["episode"]]
                if e["source"] in ("hdf5", "rollout"):
                    sf = e["success_frame"]
                    assert q["label"] == int(sf is not None and q["t"] >= sf), q["qid"]
                    if q["is_last"]:
                        assert q["label"] == int(bool(e["success"])), q["qid"]
                elif e["source"] == "gxllll":
                    assert q["label"] == 0
                else:
                    assert q["label"] == (0 if q["t"] == 0 else int(e["success"]))
                    assert q["is_first"] or q["is_last"]


def test_hdf5_success_frame_is_last_subtask_end(eps):
    for e in eps:
        if e["source"] == "hdf5" and e["success"]:
            assert e["success_frame"] == e["sub_ends"][-1]


def test_subtask_texts_cover_every_name():
    rows = L.text_table()
    names = {r["name"] for r in rows}
    assert len(names) == 106
    t = {r["name"]: r["text"] for r in rows}
    assert t["in milk_1 basket_1_contain_region"] == "the milk is in the basket"
    assert t["grasp milk_1"] == "the robot has grasped the milk"
    stack = L.task_subtask_names("libero_90", "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray")
    assert L.subtask_text("on akita_black_bowl_1 akita_black_bowl_2", stack) == "the black bowl 1 is on the black bowl 2"


def test_eight_tasks_with_different_orders():
    n = 0
    for suite, task in T.all_tasks():
        seqs = {tuple(s["name"] for s in d["subtasks"]) for d in L.task_labels(suite, task)["demos"].values()}
        n += len(seqs) > 1
    assert n == 8


def test_progress_labels():
    p = L.progress_from_ends(20, [5, 10])
    assert p[0] == 0 and abs(p[5] - 0.5) < 1e-6 and p[10] == 1.0 and p[-1] == 1.0
    assert np.all(np.diff(p) >= 0)
