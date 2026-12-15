"""Held-out tasks and test roles never reach training (GOAL.md 3.1, 8 A-M1); query files only hold their own role."""

from __future__ import annotations

import collections
import glob
import json
import os

import pytest

from vc import episodes as E
from vc import paths as P
from vc import split as SP
from vc import tasks as T


@pytest.fixture(scope="module")
def eps():
    return list(E.load())


def test_heldout_tasks_are_the_four():
    held = T.held_tasks()
    assert sorted(held.values()) == ["O1", "O2", "S1", "S2"]
    assert held[("libero_spatial", "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate")] == "S1"
    assert held[("libero_spatial", "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate")] == "S2"
    assert held[("libero_object", "pick_up_the_milk_and_place_it_in_the_basket")] == "O1"
    assert held[("libero_object", "pick_up_the_tomato_sauce_and_place_it_in_the_basket")] == "O2"
    assert len(T.training_tasks()) == 126 and len(T.rollout_tasks()) == 36


def test_no_heldout_or_test_episode_in_train(eps):
    for e in eps:
        if e["held"] is not None:
            assert e["role"] == "test_unseen", e["id"]
        if e["role"] == "train":
            assert e["held"] is None, e["id"]
        if e["role"] in ("test_seen", "test_unseen", "val"):
            assert e["role"] != "train"


def test_role_rules(eps):
    for e in eps:
        if e["held"] is not None:
            continue
        if e["source"] in ("hdf5", "minhao"):
            n = e["demo"]
        elif e["source"] == "rollout":
            n = e["init_state"]
        else:
            r = e["rank"]
            assert e["role"] == {0: "test_seen", 1: "val"}.get(r % 5, "train"), e["id"]
            continue
        assert e["role"] == ("train" if n < 40 else "val" if n < 45 else "test_seen"), e["id"]


def test_critic_split_is_the_same(eps):
    """hdf5 / gxllll / minhao roles equal the critic's (its feature bank split, val = is_val inside train)."""
    with open(f"{P.CR}/outputs/features/bank/episodes.json") as f:
        bank = json.load(f)
    ours = {}
    for e in eps:
        if e["source"] == "hdf5":
            ours[("hdf5", e["suite"], e["task"], f"demo_{e['demo']}")] = e["role"]
        elif e["source"] == "gxllll":
            ours[("gxllll", e["suite"], e["task"], f"ep{e['episode_index']:06d}")] = e["role"]
        elif e["source"] == "minhao":
            ours[("minhao", e["suite"], e["task"], f"demo_{e['demo']}_b{e['branch_index']}_{e['rung']}")] = e["role"]
    n = 0
    for b in bank:
        if b["source"] == "minhao" and b.get("kind") != "continuation":
            continue
        role = b["split"]
        if role == "train":
            if b["source"] == "gxllll":
                role = "val" if b["rank"] % 5 == 1 else "train"
            else:
                role = "val" if 40 <= b["demo"] < 45 else "train"
        assert ours[(b["source"], b["suite"], b["task"], b["episode"])] == role, b
        n += 1
    assert n == 6500 + 1200 + 9000


def test_query_files_hold_only_their_role(eps):
    role_of = {e["id"]: e["role"] for e in eps}
    files = sorted(glob.glob(f"{P.QUERIES}/*_*_*.jsonl"))
    assert files
    for p in files:
        name = os.path.basename(p)[:-len(".jsonl")]
        role = next(r for r in ("val", "test_seen", "test_unseen") if f"_{r}_" in name)
        c = collections.Counter()
        with open(p) as f:
            for line in f:
                q = json.loads(line)
                assert q["role"] == role and role_of[q["episode"]] == role, (name, q["qid"])
                if "ref_episode" in q:  # the reference is the task's demo 0 / 1 (critic's test protocol)
                    assert role_of[q["ref_episode"]] in ("train", "test_unseen"), q["qid"]
                c[q["held"] is not None] += 1
        if role == "test_unseen":
            assert set(c) == {True}, name
        else:
            assert set(c) == {False}, name


def test_split_function_never_trains_heldout():
    for name, (suite, idx) in T.HELD_IDX.items():
        task = T.task_name(suite, idx)
        for src, kw in (("hdf5", {"demo": 3}), ("minhao", {"demo": 3}), ("gxllll", {"gx_rank": 2}),
                        ("rollout", {"init_state": 3})):
            assert SP.role_of(src, suite, task, **kw) == "test_unseen"
