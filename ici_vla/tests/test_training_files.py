"""Unit tests of GOAL.md 3.3 on the files the training runs read (after M2). Client or VLM environment:

  python -m pytest -p no:cacheprovider -q tests/test_training_files.py

  - the RD-Encoder's training sets (outputs/retriever/mined_round_*.json): anchors from the retriever split,
    positives and negatives from the library, no held-out task (25, 28, 35, 36) anywhere;
  - the policies' training queries (every frame of the policy split) and their retrieved demos
    (data/retrieval/policy_top3.npy): no held-out task; every retrieved demo from the library split;
  - R1's training queries (every frame of the library and the policy splits, GOAL.md 3.1): no held-out task, the
    frames of data/stats.json; R2 / R3 (iv.policy_data.Corpus.policy_queries) get exactly the policy queries above;
  - the policy runs' sample sequence (iv.train_policy.sample_sequence) only indexes those queries.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

from iv.consts import DATA, HELD_OUT_TASKS, IV

DEMOS = json.load(open(DATA / "microdemos.json"))
SPLITS = json.load(open(DATA / "splits.json"))
EPS = {e["episode_index"]: e for e in json.load(open(DATA / "index" / "episodes.json"))["episodes"]}


def policy_queries(splits=("policy",)) -> np.ndarray:
    rows = []
    for t, d in sorted(SPLITS["tasks"].items(), key=lambda kv: int(kv[0])):
        if d["role"] == "train":
            for ep in sorted(ep for s in splits for ep in d[s]):
                rows += [(ep, f) for f in range(EPS[ep]["length"])]
    return np.asarray(rows, np.int64)


def test_retriever_training_sets():
    files = sorted((IV / "outputs" / "retriever").glob("mined_round_*.json"))
    assert files
    for f in files:
        for m in json.load(open(f)):
            a = DEMOS[m["anchor"]]
            assert a["split"] == "retriever" and a["task_index"] not in HELD_OUT_TASKS
            for c in [m["pos"]] + m["negs"]:
                assert DEMOS[c]["split"] == "library" and DEMOS[c]["task_index"] not in HELD_OUT_TASKS
                assert DEMOS[c]["task_index"] == a["task_index"]


def test_policy_queries_and_their_retrieval():
    q = policy_queries()
    assert len(q) == 146036
    assert not {EPS[int(ep)]["task_index"] for ep in np.unique(q[:, 0])} & set(HELD_OUT_TASKS)
    top = np.load(DATA / "retrieval" / "policy_top3.npy")
    meta = json.load(open(DATA / "retrieval" / "policy_top3.json"))
    assert top.shape == (len(q), 3)
    assert meta["queries_sha256"] == hashlib.sha256(q.tobytes()).hexdigest()
    splits = np.asarray([d["split"] for d in DEMOS])
    tasks = np.asarray([d["task_index"] for d in DEMOS])
    assert (splits[top] == "library").all()
    assert not np.isin(tasks[top], list(HELD_OUT_TASKS)).any()
    # the library episodes are disjoint from the policy episodes
    lib_eps = {DEMOS[i]["episode_index"] for i in np.unique(top)}
    assert not lib_eps & set(np.unique(q[:, 0]).tolist())


def test_policy_sample_sequence_indexes_only_policy_queries():
    from iv.train_policy import sample_sequence

    q = policy_queries()
    seq = sample_sequence(len(q), 50, 0)
    assert seq.shape == (50 * 64, 2) and seq[:, 1].max() < len(q) and seq[:, 1].min() >= 0
    assert (seq[:, 0] == np.arange(len(seq))).all()
    # one full pass is a permutation of all the queries
    full = sample_sequence(len(q), (len(q) + 63) // 64, 0)[:len(q), 1]
    assert len(np.unique(full)) == len(q)


def test_r1_queries():
    from iv.policy_data import Corpus
    from iv.train_policy import R1_SPLITS

    c = Corpus()
    q1 = c.policy_queries(R1_SPLITS)
    assert R1_SPLITS == ("library", "policy")
    assert (q1 == policy_queries(R1_SPLITS)).all()
    assert len(q1) == json.load(open(DATA / "stats.json"))["num_frames"] == 207681
    eps = set(np.unique(q1[:, 0]).tolist())
    assert not {EPS[ep]["task_index"] for ep in eps} & set(HELD_OUT_TASKS)
    lib = {ep for d in SPLITS["tasks"].values() if d["role"] == "train" for ep in d["library"]}
    pol = {ep for d in SPLITS["tasks"].values() if d["role"] == "train" for ep in d["policy"]}
    assert eps == lib | pol and not lib & pol
    # R2 / R3: exactly the policy queries that policy_top3.npy was computed for
    q = c.policy_queries()
    assert (q == policy_queries()).all() and len(q) == 146036
