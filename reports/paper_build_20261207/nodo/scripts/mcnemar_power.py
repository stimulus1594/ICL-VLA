"""Smallest difference in success rate (percentage points) that a two-sided exact McNemar test detects with
80% power at alpha = 0.05, for n paired episodes of which a fraction d is discordant (exact, no simulation).

    python scripts/mcnemar_power.py      # prints the table of App. B
"""

from __future__ import annotations

import math


def binom_pmf(n: int, p: float) -> list[float]:
    return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def rejects(nd: int, alpha: float) -> list[bool]:
    """Two-sided exact binomial test of b ~ Bin(nd, 1/2), p-value = 2 * min tail (capped at 1)."""
    pmf = binom_pmf(nd, 0.5)
    cdf = [sum(pmf[: k + 1]) for k in range(nd + 1)]
    out = []
    for b in range(nd + 1):
        lo, hi = cdf[b], 1 - (cdf[b - 1] if b else 0.0)
        out.append(min(1.0, 2 * min(lo, hi)) <= alpha)
    return out


def power(n: int, d: float, delta: float, alpha: float = 0.05) -> float:
    """P(reject) when P(only A succeeds) = (d + delta) / 2 and P(only B succeeds) = (d - delta) / 2."""
    pb = (d + delta) / (2 * d)
    tot = 0.0
    for nd, w in enumerate(binom_pmf(n, d)):
        if w < 1e-12 or nd == 0:
            continue
        rej = rejects(nd, alpha)
        tot += w * sum(q for q, r in zip(binom_pmf(nd, pb), rej) if r)
    return tot


def min_detectable(n: int, d: float, target: float = 0.8) -> int:
    for pts in range(1, int(100 * d) + 1):
        if power(n, d, pts / 100) >= target:
            return pts
    return -1


def main() -> None:
    print("pairs | discordant 20% | 30% | 40%")
    for n in (150, 200, 500):
        print(n, *[min_detectable(n, d) for d in (0.2, 0.3, 0.4)], sep=" | ")


if __name__ == "__main__":
    main()
