# Copied unchanged from ctx_index/scripts/ci_stats.py (the same statistics and the same classes as ctx_index; GOAL.md 11).
"""Statistics of GOAL.md section 6 (used by scripts/make_report.py).

- Wilson 95% interval of a success rate;
- paired comparison over (task, init state): two-sided exact McNemar p (binomial on the discordant pairs), the difference
  in percentage points, and Newcombe's 95% interval for a difference of paired proportions (Newcombe 1998, method 10:
  Wilson score limits of the two marginal rates combined with the corrected phi correlation of the 2x2 table, as
  statsmodels' confint_proportions_paired(method="newcomb"));
- the four classes of section 6.
"""

from __future__ import annotations

import math

Z = 1.959963984540054


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar: 2 x P(X <= min(b, c)), X ~ Bin(b + c, 1/2), capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = Z) -> tuple[float, float, float]:
    """Difference p1 - p2 of paired proportions with Newcombe's interval (method 10).
    a: both succeed, b: only the first, c: only the second, d: neither. -> (diff, lower, upper) as proportions."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:  # Newcombe's correction of phi (method 10)
        num = max(num - n / 2, 0.0)
    phi = 0.0 if den == 0 else num / math.sqrt(den)
    diff = p1 - p2
    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, max(-1.0, lo), min(1.0, hi)


def paired(sa: dict, sb: dict) -> dict:
    """sa, sb: {(task, init_state): success} with the same keys -> the comparison of a against b."""
    assert set(sa) == set(sb), (len(sa), len(sb))
    a = sum(sa[k] and sb[k] for k in sa)
    b = sum(sa[k] and not sb[k] for k in sa)
    c = sum(not sa[k] and sb[k] for k in sa)
    d = sum(not sa[k] and not sb[k] for k in sa)
    n = a + b + c + d
    _, lo, hi = newcombe_paired(a, b, c, d)
    # the difference from the integer counts (exact multiples of 0.5 pp for 200 pairs; no floating error at the
    # thresholds of section 6)
    return {"n": n, "success_a": a + b, "success_b": a + c, "both": a, "only_a": b, "only_b": c, "neither": d,
            "diff_pp": 100 * (b - c) / n, "ci_pp": [100 * lo, 100 * hi], "p": mcnemar_exact(b, c)}


def classify(diff_pp: float, p: float) -> str:
    """Section 6: higher / lower (|diff| >= 10 pp, p < 0.01), no clear difference (|diff| < 5 pp, p >= 0.05),
    otherwise uncertain. The difference is rounded to 9 decimals first (pooled differences over 400 pairs are
    multiples of 0.25 pp)."""
    diff_pp = round(diff_pp, 9)
    if diff_pp >= 10 and p < 0.01:
        return "更高"
    if diff_pp <= -10 and p < 0.01:
        return "更低"
    if abs(diff_pp) < 5 and p >= 0.05:
        return "没有明显差别"
    return "不确定"


if __name__ == "__main__":
    # self-checks
    assert abs(mcnemar_exact(0, 0) - 1.0) < 1e-12 and abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12
    lo, hi = wilson(138, 200)
    assert abs(lo - 0.6229) < 1e-3 and abs(hi - 0.7502) < 1e-3, (lo, hi)
    # statsmodels.stats.proportion.confint_proportions_paired documentation example (method 10, checked there against
    # the R packages ratesci and PropCIs): table [[10, 5], [2, 20]] -> (-0.0643926050711, 0.2211160178958)
    dd, lo, hi = newcombe_paired(10, 5, 2, 20)
    assert abs(lo - -0.0643926050711) < 1e-9 and abs(hi - 0.2211160178958) < 1e-9, (lo, hi)
    dd, lo, hi = newcombe_paired(50, 0, 0, 50)
    assert dd == 0 and lo < 0 < hi  # positive width with only concordant pairs
    # thresholds are inclusive / exclusive exactly as section 6 says, also when the difference is 5 or 10 pp
    r = paired({i: i < 60 for i in range(200)}, {i: i < 50 for i in range(200)})
    assert r["diff_pp"] == 5.0 and classify(r["diff_pp"], 0.2) == "不确定"
    assert classify(10.0, 0.005) == "更高" and classify(-10.0, 0.005) == "更低" and classify(4.5, 0.05) == "没有明显差别"
    print("ok")
