"""ici_rr statistics (ici_rr/GOAL.md 5.3, 5.4): paired comparison of two groups over the same 80 (task, init state)
pairs. Pure Python + scipy.stats.norm (for z); tested in scripts/rr_test_stats.py.

Paired 2x2 table of X against Y: a = both succeed, b = X only, c = Y only, d = neither; n = a + b + c + d.
  difference D = p1 - p2 = (b - c) / n with p1 = (a + b) / n (X), p2 = (a + c) / n (Y).
  95% interval: Newcombe (1998, Stat Med 17:2635-2650) method 10 (no continuity correction): Wilson score intervals
    (l1, u1) of p1 and (l2, u2) of p2, phi = (ad - bc) / sqrt((a+b)(c+d)(a+c)(b+d)), phi = 0 if any of the four
    marginal totals is 0;
      L = D - sqrt((p1 - l1)^2 - 2 phi (p1 - l1)(u2 - p2) + (u2 - p2)^2)
      U = D + sqrt((u1 - p1)^2 - 2 phi (u1 - p1)(p2 - l2) + (p2 - l2)^2)
  exact McNemar: two-sided, on the b + c discordant pairs, p = min(1, 2 P(Bin(b + c, 1/2) <= min(b, c))); p = 1 if
    b + c = 0.
Rules (5.4), differences in percentage points of n (exact integer arithmetic):
  two groups: "明显更高" D >= +15 and p < 0.01; "明显更低" D <= -15 and p < 0.01; "没有明显差别" |D| < 5 and
    p >= 0.05; else "不确定".
  against R1 (Q3, D = R1 - X): "接近 R1" |D| < 10 and p >= 0.05; "仍明显低于 R1" D >= 15 and p < 0.01; else "不确定".
"""

from __future__ import annotations

import math
from fractions import Fraction

Z95 = 1.959963984540054  # scipy.stats.norm.ppf(0.975)


def wilson(x: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = x / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def table(x: dict, y: dict) -> dict:
    """x, y: {pair key: success bool} over the same keys."""
    assert set(x) == set(y), "the two groups must cover the same pairs"
    a = sum(x[k] and y[k] for k in x)
    b = sum(x[k] and not y[k] for k in x)
    c = sum(y[k] and not x[k] for k in x)
    d = sum(not x[k] and not y[k] for k in x)
    return {"a": a, "b": b, "c": c, "d": d, "n": a + b + c + d}


def phi(a: int, b: int, c: int, d: int) -> float:
    m = (a + b) * (c + d) * (a + c) * (b + d)
    return 0.0 if m == 0 else (a * d - b * c) / math.sqrt(m)


def newcombe10(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
    """-> (D, L, U)."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    f = phi(a, b, c, d)
    D = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * f * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * f * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return D, D - dl, D + du


def mcnemar_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def compare(x: dict, y: dict) -> dict:
    """X against Y: table, difference (X - Y), Newcombe interval, exact McNemar p and the two-group rule."""
    t = table(x, y)
    D, L, U = newcombe10(t["a"], t["b"], t["c"], t["d"])
    p = mcnemar_exact(t["b"], t["c"])
    return {**t, "success_x": t["a"] + t["b"], "success_y": t["a"] + t["c"], "diff": D, "ci": [L, U], "p": p,
            "phi": phi(t["a"], t["b"], t["c"], t["d"]), "rule": rule_two(t["b"] - t["c"], t["n"], p)}


def rule_two(diff_count: int, n: int, p: float) -> str:
    pp = Fraction(100 * diff_count, n)  # percentage points, exact
    if pp >= 15 and p < 0.01:
        return "明显更高"
    if pp <= -15 and p < 0.01:
        return "明显更低"
    if abs(pp) < 5 and p >= 0.05:
        return "没有明显差别"
    return "不确定"


def rule_r1(r1_minus_x_count: int, n: int, p: float) -> str:
    pp = Fraction(100 * r1_minus_x_count, n)
    if abs(pp) < 10 and p >= 0.05:
        return "接近 R1"
    if pp >= 15 and p < 0.01:
        return "仍明显低于 R1"
    return "不确定"


def overall(q1: str, q3: str) -> str:
    """Section 5.4's table: Q1 (a vs a0, two-group rule) and Q3 (a vs r1, R1 rule)."""
    if q1 == "明显更高":
        return {"接近 R1": "示范沿用是 R3 失败的主要原因", "仍明显低于 R1": "示范沿用是原因之一，但不是全部",
                "不确定": "示范沿用至少是原因之一"}[q3]
    if q1 == "没有明显差别":
        return "示范沿用不是主要原因"
    return "不确定。报告写清楚还差什么证据，不加试验"
