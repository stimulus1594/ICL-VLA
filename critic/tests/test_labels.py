"""Label alignment (GOAL.md 6, M1): subtask boundary frames fall inside the episode, for the raw labels and for the
copies stored in the feature cache; the ground-truth progress is well formed."""

from __future__ import annotations

import os

import numpy as np
import pytest

from crit import data as D

BANK_READY = os.path.exists(f"{D.FEAT_ROOT}/bank/episodes.json")


def test_raw_labels_inside_episode():
    n = 0
    for suite, task in D.hdf5_tasks():
        lens = D.hdf5_demo_lengths(suite, task)
        assert sorted(lens) == list(range(50))
        for k, T in lens.items():
            ends, names, T_lab = D.subtask_bounds(suite, task, k)
            assert T_lab == T
            assert 1 <= len(ends) <= 4 and len(names) == len(ends)
            assert all(0 < e < T for e in ends), (suite, task, k, ends, T)
            assert all(b >= a for a, b in zip(ends, ends[1:]))
            n += 1
    assert n == 6500


def test_progress_from_subtasks():
    p = D.progress_from_subtasks(100, [40, 80])
    assert p[0] == 0 and abs(p[20] - 0.25) < 1e-6 and abs(p[40] - 0.5) < 1e-6 and p[80] == 1 and p[-1] == 1
    assert np.all(np.diff(p) >= 0)


@pytest.mark.skipif(not BANK_READY, reason="feature bank not built yet")
def test_feature_cache_labels_match():
    import json

    with open(f"{D.FEAT_ROOT}/bank/episodes.json") as f:
        eps = json.load(f)
    n = 0
    for e in eps:
        if e["source"] != "hdf5":
            continue
        ends, names, T = D.subtask_bounds(e["suite"], e["task"], e["demo"])
        assert e["length"] == T
        assert e["sub_end"] == ends and e["sub_names"] == names
        assert all(0 < x < e["length"] for x in e["sub_end"])
        n += 1
    assert n == 6500
    # gxllll and minhao frame counts are consistent with the raw data
    gx = [e for e in eps if e["source"] == "gxllll"]
    assert len(gx) == 1200
    lengths = {(s, x["episode_index"]): x["length"] for s in D.GX_SUITES for x in D.gx_episodes(s)}
    assert all(lengths[(e["suite"], e["episode_index"])] == e["length"] for e in gx)
    mh = [e for e in eps if e["source"] == "minhao" and e["kind"] == "continuation"]
    assert len(mh) == 9000
    for e in mh[::97]:
        r = D.mh_result(e["task"], e["demo"])["branches"][str(e["branch_index"])][e["rung"]]
        assert e["length"] == r["n_steps_executed"] + 1  # branch-point frame + continuation
        assert e["success"] == int(r["success_any"])
