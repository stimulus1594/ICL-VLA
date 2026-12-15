"""GOAL.md 5.3 tests: the training samplers only meet train-role episodes; training code never opens a test query file;
the vc rules with the test time points and reference reproduce A's val query files line for line."""

from __future__ import annotations

import json
import os
import sys

import pytest

from vcb import guard
from vcb import paths as P

guard.install("train")

from vc import episodes as E  # noqa: E402
from vc import queries as Q  # noqa: E402
from vcb import trainq as TQ  # noqa: E402

OPENED: list[str] = []


def _record(event, args):
    if event == "open" and isinstance(args[0], str):
        OPENED.append(os.path.abspath(args[0]))


sys.addaudithook(_record)


@pytest.fixture(scope="module")
def eps():
    return list(E.load())


def test_guard_blocks_test_query_files():
    for name in os.listdir(P.VA_QUERIES):
        if "_test_" in name:
            with pytest.raises(PermissionError):
                open(f"{P.VA_QUERIES}/{name}")
    with pytest.raises(PermissionError):
        open(f"{P.VA_PREDICTIONS}/x.jsonl")


def test_sampler_pools_are_train_only(eps):
    import numpy as np

    sm = TQ.Sampler(eps, np.random.default_rng(0))
    pools = list(sm.pool.values()) + list(sm.done_pools.values()) + list(sm.done_pos.values()) + \
        list(sm.sub_pools.values()) + list(sm.refs.values()) + [sm.mh_fail]
    n = 0
    for pool in pools:
        for e in pool:
            assert e["role"] == "train" and e["held"] is None, e["id"]
            n += 1
    assert n > 0


@pytest.mark.parametrize("dataset", sorted(TQ.CELLS))
def test_generated_queries_train_only_and_labels(eps, dataset):
    have = {e["source"] for e in eps if e["role"] == "train"}
    need = {c[0] for c in TQ.CELLS[dataset]}
    if not need <= have:
        pytest.skip(f"episode index has no {sorted(need - have)} episodes yet (stage 2)")
    by_id = {e["id"]: e for e in eps}
    rows = TQ.generate(eps, dataset, 4 * sum(c[3] for c in TQ.CELLS[dataset]), seed=123)
    for r in rows:
        e = by_id[r["episode"]]
        assert e["role"] == "train" and e["held"] is None and r["role"] == "train"
        assert 0 <= r["t"] < e["n_frames"]
        assert all(0 <= f < e["n_frames"] for f in r["top"] + r["wrist"])
        if r["type"] == "done":
            assert r["label"] == Q.done_label(e, r["t"])
        else:
            ref = by_id[r["ref_episode"]]
            assert ref["role"] == "train" and ref["held"] is None and ref["source"] == "hdf5"
            assert ref["id"] != e["id"] and (ref["suite"], ref["task"]) == (e["suite"], e["task"])
            assert 0 <= r["ref_frame"] < ref["n_frames"]
            assert r["label"] == Q.sub_label(e, r["subtask"], r["t"])
        assert r["cell"] == f"{r['source']}/{r['type']}/{r['label']}"
    # every block: the cell counts of the dataset, half positives
    blocks = {}
    for r in rows:
        blocks.setdefault(r["block"], []).append(r)
    for b in blocks.values():
        cnt = {}
        for r in b:
            cnt[r["cell"]] = cnt.get(r["cell"], 0) + 1
        assert cnt == {f"{s}/{t}/{lab}": n for s, t, lab, n in TQ.CELLS[dataset]}
        assert 2 * sum(r["label"] for r in b) == len(b)


def test_training_files_train_only(eps):
    by_id = {e["id"]: e for e in eps}
    if not os.path.isdir(P.TRAIN_QUERIES):
        pytest.skip("no training query files yet")
    files = [f for f in os.listdir(P.TRAIN_QUERIES) if f.endswith(".jsonl")]
    for fn in files:
        for r in TQ.load(f"{P.TRAIN_QUERIES}/{fn}"):
            for k in ("episode", "ref_episode"):
                if k in r:
                    e = by_id[r[k]]
                    assert e["role"] == "train" and e["held"] is None, (fn, r["qid"], r[k])


VAL_FILES = [("demo_gx", "done"), ("demo_gx", "sub"), ("branch", "done"), ("rollout", "done"), ("rollout", "sub")]


@pytest.mark.parametrize("set_name,qtype", VAL_FILES)
def test_val_queries_identical_to_A(eps, set_name, qtype):
    path = Q.query_path(set_name, "val", qtype)
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not written by A yet")
    mine = TQ.test_rule_queries(eps, set_name, "val", qtype)
    with open(path) as f:
        theirs = [json.loads(line) for line in f]
    assert len(mine) == len(theirs)
    for i, (a, b) in enumerate(zip(mine, theirs)):
        assert b["qid"] == f"{set_name}/val/{qtype}/{i:07d}"
        assert {k: v for k, v in b.items() if k != "qid"} == a, (i, b["qid"])


def test_no_test_file_was_opened():
    bad = [p for p in OPENED if p.startswith(P.VA_QUERIES) and ("_test_seen_" in p or "_test_unseen_" in p)]
    assert not bad, bad[:3]
