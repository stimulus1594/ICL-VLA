"""retry_stats (GOAL.md section 4.3), CPU only: the RoboTwin numbers of GOAL.md section 1 from
$ZW/outputs/dpt_probe/run1/*/scenes.jsonl (and the failure paths from the attempts' trajectory.npz), plus the formulas."""

from __future__ import annotations

import json
import pathlib
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pytest

import retry_stats as R

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
DPT = ZW / "outputs/dpt_probe/run1"


@pytest.fixture(scope="module")
def robotwin():
    return R.load_robotwin(DPT)


@pytest.fixture(scope="module")
def pooled(robotwin):
    rows = [r for t in sorted(robotwin) for r in robotwin[t]["rows"]]
    return rows, R.summarize(rows)


def pct(x, nd=1):
    """Percent rounded half up on the decimal value (the task book writes 0.3375 as 33.8% and 0.4875 as 48.8%)."""
    return float((Decimal(str(x)) * 100).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def dec2(x):
    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def test_robotwin_data(robotwin):
    assert len(robotwin) == 8 and all(len(t["rows"]) == 10 for t in robotwin.values())
    for t in robotwin.values():
        assert t["rows"] == t["meta_rows"]  # scenes.jsonl results == the attempts' meta.json


def test_robotwin_per_attempt_cumulative_conditional(pooled):
    rows, s = pooled
    assert s["scenes"] == 80 and s["attempts"] == 4
    assert s["per_attempt"] == [27, 27, 25, 20]
    assert [pct(v) for v in s["cumulative"]] == [33.8, 48.8, 57.5, 60.0]
    assert s["cumulative_counts"] == [27, 39, 46, 48]
    cond = [(c["successes"], c["at_risk"]) for c in s["conditional"]]
    assert cond == [(27, 80), (12, 53), (7, 41), (2, 34)]
    assert [pct(c["rate"]) for c in s["conditional"][1:]] == [22.6, 17.1, 5.9]


def test_robotwin_beta_binomial(pooled):
    rows, s = pooled
    a, b = s["beta_mle"]
    assert (round(a, 2), round(b, 2)) == (0.72, 1.62)
    assert pct(s["beta_cumulative"][3]) == 60.8
    assert [pct(v) for v in s["beta_conditional"][1:]] == [21.6, 16.6, 13.5]  # ICML2027_PLAN section 2.3
    assert pct(s["mean_p"]) == 30.9 and pct(s["homogeneous_cumulative"][3]) == 77.3
    # the grid optimum is a maximum of the likelihood (no better point nearby)
    x = [sum(r) for r in rows]
    ll = R.beta_binomial_loglik(x, 4, a, b)
    for da in (-0.01, 0.01):
        for db in (-0.01, 0.01):
            assert R.beta_binomial_loglik(x, 4, a + da, b + db) < ll
    # same values as the paper's figure script (paper_icml2027/figures/numbers.json)
    paper = json.loads((ZW / "paper_icml2027/figures/numbers.json").read_text())["retry"]
    np.testing.assert_allclose(s["beta_mle"], paper["beta_mle"], rtol=1e-12)
    np.testing.assert_allclose(s["beta_cumulative"], paper["beta_cumulative"], rtol=1e-12)
    np.testing.assert_allclose(s["homogeneous_cumulative"], paper["homogeneous_cumulative"], rtol=1e-12)
    assert [list(c) for c in s["cumulative_bootstrap_ci95"]] == paper["bootstrap_ci_cumulative"]


def test_robotwin_scene_classes(pooled):
    _, s = pooled
    assert s["scene_classes"] == {"always_fail": 32, "mixed": 43, "always_success": 5}


def test_robotwin_failure_paths(robotwin):
    """Every task's three failure-path numbers equal its summary.json; 7 of 8 ratios in 0.35-0.70 (two decimals)."""
    ratios = {}
    for task, t in robotwin.items():
        fc = R.failure_consistency(t["failures"], arms=2)
        sm = t["summary"]
        for k in ("failure_path_dist_same_scene_m", "failure_path_dist_other_scene_m", "failure_consistency_ratio",
                  "failed_attempts"):
            assert fc[k] == sm[k], (task, k)
        s = R.summarize(t["rows"])
        assert [round(v, 4) for v in s["cumulative"]] == sm["resample_at_k"]
        assert s["scene_classes"] == sm["scene_outcomes"]
        ratios[task] = fc["failure_consistency_ratio"]
    inside = sorted(t for t, r in ratios.items() if 0.35 <= dec2(r) <= 0.70)
    assert inside == sorted(t for t in ratios if t != "handover_block") and ratios["handover_block"] == 0.99
    assert min(ratios[t] for t in inside) == 0.345 and max(ratios[t] for t in inside) == 0.704


def test_wilson_and_mcnemar():
    """Against scipy's independent implementations (scipy uses z = 1.95996..., retry_stats z = 1.96)."""
    from scipy import stats

    for k, n in [(12, 53), (7, 41), (2, 34), (0, 10), (5, 10), (50, 50)]:
        ci = stats.binomtest(k, n).proportion_ci(method="wilson")
        np.testing.assert_allclose(R.wilson(k, n), (ci.low, ci.high), atol=2e-5)
    assert R.wilson(0, 0) is None
    assert R.mcnemar_exact(0, 0) == 1.0
    for b, c in [(0, 6), (2, 8), (5, 5), (1, 12), (9, 3)]:
        assert abs(R.mcnemar_exact(b, c) - stats.binomtest(b, b + c, 0.5).pvalue) < 1e-12
    a = [[True], [False], [False], [True], [False]]
    b = [[True], [True], [True], [False], [False]]
    m = R.mcnemar(a, b)
    assert (m["a_only"], m["b_only"], m["a_success"], m["b_success"]) == (1, 2, 2, 3)
    assert m["p_exact"] == 1.0


def test_beta_formulas_against_simulation():
    """Cumulative / conditional of the Beta-binomial reference against a Monte-Carlo of p ~ Beta(a, b)."""
    a, b, K = 0.7, 1.6, 4
    rng = np.random.default_rng(0)
    p = rng.beta(a, b, size=400_000)
    hits = rng.random((len(p), K)) < p[:, None]
    rows = hits.tolist()
    cum = R.cumulative(rows)
    np.testing.assert_allclose(cum, R.beta_cumulative(a, b, K), atol=3e-3)
    cond = [s / r for s, r in R.conditional(rows)]
    np.testing.assert_allclose(cond, R.beta_conditional(a, b, K), atol=4e-3)
    h = R.homogeneous(0.3, 3)
    np.testing.assert_allclose(h["cumulative"], [0.3, 0.51, 0.657])
    # conditional rates are consistent with the cumulative curve: 1 - cum_k = prod_{j<=k} (1 - cond_j)
    np.testing.assert_allclose(1 - np.array(R.beta_cumulative(a, b, K)),
                               np.cumprod(1 - np.array(R.beta_conditional(a, b, K))), rtol=1e-12)


def test_failure_consistency_one_arm_and_sampling():
    rng = np.random.default_rng(1)
    base = {s: rng.normal(size=3) * 0.2 for s in range(30)}
    fail = {s: [np.cumsum(np.tile(base[s], (40, 1)) * 0.01, axis=0) + rng.normal(scale=0.002, size=(40, 3))
                for _ in range(3)] for s in range(30)}
    fc = R.failure_consistency(fail, arms=1)
    assert fc["other_scene_pairs"] == 200 and fc["other_scene_pairs_sampled"] and fc["same_scene_pairs"] == 90
    assert fc["failure_consistency_ratio"] < 0.2
    a = np.zeros((10, 3))
    assert R.path_distance(a, a + [0.0, 0.3, 0.4]) == pytest.approx(0.5)
    assert R.path_distance(a, np.zeros((37, 3))) == 0.0
