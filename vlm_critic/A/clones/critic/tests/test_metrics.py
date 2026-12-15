"""Metric and readout helpers on hand-made inputs."""

from __future__ import annotations

import numpy as np

from crit import metrics as Mx
from crit import readout as R


def test_boundary_matching():
    assert Mx.match_boundaries([10, 50], [12, 70], tol=5) == 1
    assert Mx.match_boundaries([10, 11], [10], tol=5) == 1  # one label matches one prediction
    c = Mx.f1_counts([[10, 50], []], [[12, 70], [30]], tol=5)
    assert c.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert abs(Mx.f1_from_counts(c) - 2 / 5) < 1e-9


def test_auc_and_pairs():
    assert Mx.auc([3, 4], [1, 2]) == 1.0
    assert Mx.auc([1], [1]) == 0.5
    assert Mx.pair_counts([0.9, 0.1, 0.5], [True, False, False]) == (2.0, 2)
    assert Mx.pair_counts([0.5, 0.5], [True, False]) == (0.5, 1)


def test_readout():
    T = 100
    s = np.zeros((T, 2))
    s[:, 0] = np.linspace(0, 1, T)
    s[:, 1] = np.linspace(-1, 1, T)
    thr = np.array([0.5, 0.8])
    det = R.detect(s, thr)
    assert det[0] == int(np.argmax(s[:, 0] > 0.5)) and det[1] == int(np.argmax(s[:, 1] > 0.8))
    p = R.progress(s, thr, det)
    assert np.all(np.diff(p) >= -1e-12) and p[-1] == 1.0 and p[0] == 0.0
    flat = np.concatenate([np.linspace(0, 0.5, 50), np.full(50, 0.5)])
    st = R.stuck(flat, W=10)
    assert not st[:50].any() and st[61:].all()
