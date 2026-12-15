"""Unit tests of GOAL.md 3.3 (data and leakage) plus readout / segmentation checks. Client or VLM environment:

  python -m pytest -p no:cacheprovider -q tests/test_data.py

Files that only exist after M2 / M3 (the training queries' retrieval, the policy runs' sample logs) are checked by
tests/test_training_files.py.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from iv import text
from iv.consts import DATA, HELD_OUT_TASKS, K

SPLITS = json.load(open(DATA / "splits.json"))
INDEX = json.load(open(DATA / "index" / "episodes.json"))
EPS = {e["episode_index"]: e for e in INDEX["episodes"]}
DEMOS = json.load(open(DATA / "microdemos.json"))
SEGS = json.load(open(DATA / "segments.json"))
STATS = json.load(open(DATA / "stats.json"))


def split_episodes() -> dict[str, list[int]]:
    out = {k: [] for k in ("library", "retriever", "val", "policy", "held_out")}
    for t, d in SPLITS["tasks"].items():
        if d["role"] == "train":
            for k in ("library", "retriever", "val", "policy"):
                out[k] += d[k]
        else:
            out["held_out"] += d["L_all"]
    return out


def test_five_splits_disjoint_and_complete():
    sp = split_episodes()
    allx = [ep for v in sp.values() for ep in v]
    assert len(allx) == len(set(allx)) == len(EPS) == 1693
    for a in sp:
        for b in sp:
            if a < b:
                assert not set(sp[a]) & set(sp[b]), (a, b)
    for k in ("library", "retriever", "val", "policy"):
        assert all(EPS[ep]["task_index"] not in HELD_OUT_TASKS for ep in sp[k]), k
    assert all(EPS[ep]["task_index"] in HELD_OUT_TASKS for ep in sp["held_out"])
    # positions within each training task (sorted by episode_index)
    for t, d in SPLITS["tasks"].items():
        if d["role"] != "train":
            continue
        eps = sorted(e for e, x in EPS.items() if x["task_index"] == int(t))
        assert d["library"] == eps[:10] and d["retriever"] == eps[10:15] and d["val"] == eps[15:17]
        assert d["policy"] == eps[17:] and len(d["policy"]) >= 12


def test_training_tasks_are_b0s():
    cf = json.load(open("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json"))
    assert sorted(SPLITS["train_tasks"]) == sorted(cf["text_train_task_indices"])
    assert sorted(SPLITS["held_out_tasks"]) == [25, 28, 35, 36]


def test_statistics_use_only_training_policy_and_library_frames():
    from iv.build_index import load_index

    _, fr = load_index()
    sp = split_episodes()
    eps = sorted(sp["policy"] + sp["library"])
    assert not {EPS[e]["task_index"] for e in eps} & set(HELD_OUT_TASKS)
    rows = np.concatenate([np.arange(EPS[e]["offset"], EPS[e]["offset"] + EPS[e]["length"]) for e in eps])
    assert len(rows) == STATS["num_frames"]
    assert not set(np.unique(fr["task_index"][rows]).tolist()) & set(HELD_OUT_TASKS)
    np.testing.assert_allclose(fr["actions"][rows].min(0), STATS["actions_min"], rtol=0, atol=0)
    np.testing.assert_allclose(fr["actions"][rows].max(0), STATS["actions_max"], rtol=0, atol=0)
    np.testing.assert_allclose(fr["state"][rows].min(0), STATS["state_min"], rtol=0, atol=0)
    np.testing.assert_allclose(fr["state"][rows].max(0), STATS["state_max"], rtol=0, atol=0)


def test_no_held_out_task_in_policy_queries_or_retriever_training_sets():
    sp = split_episodes()
    for name in ("policy", "retriever", "library"):  # policy queries, retriever anchors, retriever candidates
        assert not {EPS[e]["task_index"] for e in sp[name]} & set(HELD_OUT_TASKS), name
    for d in DEMOS:
        if d["split"] in ("policy", "retriever", "library", "val"):
            assert d["task_index"] not in HELD_OUT_TASKS


def test_libraries():
    from iv.library import library_demo_ids, library_episodes

    sp = split_episodes()
    train_lib = sorted(sp["library"])
    assert library_episodes("train") == train_lib == library_episodes("L0")
    for t in HELD_OUT_TASKS:
        d = SPLITS["tasks"][str(t)]
        assert library_episodes("L1", t) == sorted(train_lib + d["L1"])
        assert library_episodes("L_all", t) == sorted(train_lib + d["L_all"])
        extra1 = set(library_episodes("L1", t)) - set(train_lib)
        assert extra1 == {d["L1"][0]} and EPS[d["L1"][0]]["task_index"] == t
        extra_all = set(library_episodes("L_all", t)) - set(train_lib)
        assert extra_all == set(d["L_all"]) and {EPS[e]["task_index"] for e in extra_all} == {t}
        ids = library_demo_ids("L1", t, DEMOS)
        assert {DEMOS[i]["episode_index"] for i in ids} == set(train_lib) | {d["L1"][0]}
    with pytest.raises(ValueError):
        library_episodes("L1", 30)  # a training task has no L1 condition
    ids = library_demo_ids("train", None, DEMOS)
    assert all(DEMOS[i]["split"] == "library" for i in ids) and len(ids) == sum(d["split"] == "library" for d in DEMOS)


def test_action_text_roundtrip_within_one_tick():
    lo, hi = np.array(STATS["actions_min"]), np.array(STATS["actions_max"])
    tick = (hi - lo) / 1000
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(lo, hi, size=(K, 7))
        dec, info = text.parse_actions(text.actions_to_text(a, STATS), STATS)
        assert not info["repaired"]
        assert (np.abs(dec - a) <= tick * 1.0 + 1e-12).all()
        assert (np.abs(dec - a) <= tick * 0.5 + 1e-12).all()  # rounding: half a tick
    # the boundaries map to 0 and 1000
    assert text.to_bins(lo, lo, hi).tolist() == [0] * 7 and text.to_bins(hi, lo, hi).tolist() == [1000] * 7


def test_readout_parser():
    full = " ".join(str(i % 1001) for i in range(175))
    b, info = text.parse_action_ints(full)
    assert b.shape == (K, 7) and not info["repaired"] and info["n_ints"] == 175
    assert b.reshape(-1).tolist() == [i % 1001 for i in range(175)]
    # fewer: 170 integers = 24 complete steps (168) + 2 leftover; step 25 repeats step 24
    short = " ".join(str(i) for i in range(170))
    b, info = text.parse_action_ints(short)
    assert info["n_steps_complete"] == 24 and info["padded_steps"] == 1 and info["repaired"]
    assert b[24].tolist() == b[23].tolist() == list(range(161, 168))
    # more than 175: the first 175
    b, info = text.parse_action_ints(full + " 5 6 7")
    assert b.reshape(-1).tolist() == [i % 1001 for i in range(175)] and not info["repaired"]
    # out of range values are clipped, junk between numbers is ignored
    b, info = text.parse_action_ints("1234 x 5 " + " ".join(["7"] * 173))
    assert b[0, 0] == 1000 and b[0, 1] == 5 and info["clipped"] == 1
    # nothing parsable: the middle of every range
    b, info = text.parse_action_ints("no numbers")
    assert info["fallback"] and (b == 500).all()
    b, info = text.parse_action_ints("")
    assert info["fallback"]


def test_segments_and_microdemos():
    for ep, v in SEGS.items():
        segs = v["segments"]
        assert segs[0]["start"] == 0 and segs[-1]["end"] == v["length"]
        for x, y in zip(segs, segs[1:]):
            assert x["end"] == y["start"] and x["phase"] != y["phase"]
        if len(segs) > 1:
            assert min(s["end"] - s["start"] for s in segs) >= 5
    by_ep = {}
    for d in DEMOS:
        by_ep.setdefault(d["episode_index"], []).append(d)
    assert set(by_ep) == set(EPS)
    for ep, ds in by_ep.items():
        n = EPS[ep]["length"]
        assert [d["start"] for d in ds] == list(range(0, n, K))
        assert all(d["n_real"] == min(K, n - d["start"]) for d in ds)
        segs = SEGS[str(ep)]["segments"]
        for d in ds:
            s = segs[d["subtask"]]
            assert s["start"] <= d["start"] < s["end"]
            assert d["frame"] == EPS[ep]["offset"] + d["start"]


def test_targets_pad_with_last_action():
    from iv.build_index import load_index
    from iv.dataset import episode_targets

    _, fr = load_index()
    e = INDEX["episodes"][5]
    t = episode_targets(fr["actions"], e["offset"], e["length"], e["length"] - 3)
    assert t.shape == (K, 7)
    np.testing.assert_array_equal(t[3:], np.repeat(fr["actions"][e["offset"] + e["length"] - 1][None], K - 3, 0))
