"""vc.score on synthetic data against hand-computed values, and critic's numbers recomputed from its saved outputs."""

from __future__ import annotations

import numpy as np

from vc import score as SC


def test_auc_by_hand():
    # pairs: (3>1, 3>2, 3=3 half, 5>1, 5>2, 5>3) = 5.5 of 6
    assert SC.auc([3, 5], [1, 2, 3]) == 5.5 / 6
    assert SC.auc([1], [1]) == 0.5
    assert SC.auc([0.2, 0.1], [0.9, 0.8]) == 0.0


def test_detect_and_f1_by_hand():
    times = [0, 5, 10, 15, 20, 25]
    S = np.array([[0.1, 0.0], [0.9, 0.0], [0.8, 0.1], [0.2, 0.9], [0.1, 0.2], [0.0, 0.9]])
    # k=0: 5 (5 and 10 above); k=1 after index 1: 15 is above but 20 is not, 25 is the last point -> 25
    assert SC.detect(times, S, 0.5) == [5, 25]
    # the last time point alone counts; a single isolated point does not
    assert SC.detect([0, 5, 10], np.array([[0.9], [0.1], [0.1]]), 0.5) == []
    assert SC.detect([0, 5, 10], np.array([[0.1], [0.1], [0.9]]), 0.5) == [10]
    # matching: gt 7 and 30; pred 5 (|2| ok), 25 (|5| within 10, not within 4)
    assert SC.match_boundaries([5, 25], [7, 30], 10) == 2
    assert SC.match_boundaries([5, 25], [7, 30], 4) == 1
    # one-to-one: two predictions near one label match once
    assert SC.match_boundaries([5, 6], [5], 10) == 1
    c = np.array([[2, 0, 0], [1, 1, 1], [0, 2, 1]])  # tp, fp, fn per episode
    assert SC.f1_from_counts(c) == 2 * 3 / (2 * 3 + 3 + 2)


def test_progress_readout_by_hand():
    times = [0, 5, 10, 15]
    S = np.array([[0.2, 0.0], [0.9, 0.1], [0.9, 0.4], [0.9, 0.95]])
    p = SC.sub_progress(times, S, 0.5)
    # boundary 0 at index 1 (index 2 confirms); boundary 1 at index 3 (last point)
    assert np.allclose(p, [0.1, 0.05 + 0.5, 0.5 + 0.2, 1.0])


def test_theta_done_balanced_accuracy():
    done = {"a": {"end": 0.9, "label_end": 1}, "b": {"end": 0.6, "label_end": 1}, "c": {"end": 0.7, "label_end": 0},
            "d": {"end": 0.1, "label_end": 0}}
    th, ba = SC.choose_theta_done(done)
    # >= 0.6: TPR 1, TNR 0.5 -> 0.75; >= 0.9: TPR 0.5, TNR 1 -> 0.75 (first best kept: 0.6)
    assert th == 0.6 and ba == 0.75


def test_critic_metrics_recomputed():
    """critic/outputs/eval/metrics.json from its per-episode outputs: unseen AUC 0.710 and F1@10 0.412 (200 + 152)."""
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("critic_demo_gx", os.path.join(os.path.dirname(__file__), "..",
                                                                               "scripts", "critic_demo_gx.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.check()
    for m, v in r.items():
        assert abs(v["auc"] - v["auc_ref"]) < 1e-12, m
        assert abs(v["f1@10"] - v["f1@10_ref"]) < 1e-12, m
        if "auc_head" in v:
            assert abs(v["auc_head"] - v["auc_head_ref"]) < 1e-12, m
    assert round(r["critic"]["auc"], 3) == 0.710 and round(r["critic"]["f1@10"], 3) == 0.412
    assert r["critic"]["n"] == [200, 152]
