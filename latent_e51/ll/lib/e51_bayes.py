"""E5.1 Bayesian references for L1 (latent_e51/GOAL_train.md section 1.8; the model of ICML2027_PLAN.md section 5.4).

N candidates, the hidden one uniform. In every attempt the policy picks a candidate; the execution succeeds with
probability q. An execution that completes the picked candidate is a success if it is the hidden one, otherwise it
shows that this candidate is wrong; a failed execution (probability 1 - q) excludes nothing. Cumulative success
within k attempts, k = 1..K, for three policies:
  posterior   posterior sampling that remembers every failure: picks uniformly among the candidates not shown wrong
              (state: the number m of excluded candidates; success q / (N - m); a wrong completion excludes one more)
  last_only   only the most recent failure is excluded (the best a single-attempt context can do): after a wrong
              completion it picks uniformly among the other N - 1 candidates, after a failed execution (or at the start)
              among all N (states "none" and "excl"; success q / N and q / (N - 1))
  independent independent uniform retries: 1 - (1 - q / N)^k
Exact with fractions (q = Fraction(1) etc.) and with floats.

  python -m e51_bayes         prints the plan's table (N = 2, 3, 5; q = 0.9, 1)
Used by e51_analysis with the measured q of every L1 group (the oracle's attempt-1 success rate) and its N; pooled
over groups weighted by their number of scenes; an extra row with N = 5 (GOAL_train.md section 1.9, first point).
"""

from __future__ import annotations

import sys
from fractions import Fraction

POLICIES = ("posterior", "last_only", "independent")


def posterior(N: int, q, K: int = 4) -> list:
    if N < 1:
        raise ValueError("N >= 1")
    mass = {0: 1}  # m excluded -> probability of no success so far
    cum, out = 0, []
    for _ in range(K):
        new = {}
        for m, p in mass.items():
            left = N - m
            cum += p * q / left
            if left > 1:  # a wrong completion excludes one more candidate
                new[m + 1] = new.get(m + 1, 0) + p * q * (left - 1) / left
            new[m] = new.get(m, 0) + p * (1 - q)
        mass = new
        out.append(cum)
    return out


def last_only(N: int, q, K: int = 4) -> list:
    if N < 1:
        raise ValueError("N >= 1")
    if N == 1:
        return independent(1, q, K)
    none, excl = 1, 0  # probability of no success so far, by what the most recent failure excluded
    cum, out = 0, []
    for _ in range(K):
        cum += none * q / N + excl * q / (N - 1)
        none, excl = (none * (1 - q) + excl * (1 - q),
                      none * q * (N - 1) / N + excl * q * (N - 2) / (N - 1))
        out.append(cum)
    return out


def independent(N: int, q, K: int = 4) -> list:
    p = q / N
    return [1 - (1 - p) ** k for k in range(1, K + 1)]


def references(N: int, q, K: int = 4) -> dict[str, list]:
    return {"posterior": posterior(N, q, K), "last_only": last_only(N, q, K), "independent": independent(N, q, K)}


def pooled(groups: list[dict], K: int = 4) -> dict:
    """groups: [{"name", "N", "q", "scenes"}] -> the references of every group and their scene-weighted mean."""
    n = sum(g["scenes"] for g in groups)
    per = {g["name"]: references(g["N"], g["q"], K) for g in groups}
    out = {pol: [sum(g["scenes"] * per[g["name"]][pol][k] for g in groups) / n for k in range(K)] for pol in POLICIES}
    return {"groups": per, "pooled": out, "scenes": n,
            "weights": {g["name"]: g["scenes"] for g in groups}, "inputs": groups}


def gaps(ref: dict, ks=(2, 4)) -> dict:
    """Differences between the three references at K = 2 and 4 (percentage points)."""
    return {f"K{k}": {"posterior_minus_last_only": 100 * (ref["posterior"][k - 1] - ref["last_only"][k - 1]),
                      "last_only_minus_independent": 100 * (ref["last_only"][k - 1] - ref["independent"][k - 1]),
                      "posterior_minus_independent": 100 * (ref["posterior"][k - 1] - ref["independent"][k - 1])}
            for k in ks}


def main(argv: list[str]) -> None:
    for N in (2, 3, 5):
        for q in (Fraction(9, 10), Fraction(1)):
            r = references(N, q)
            print(f"N = {N}, q = {float(q):.2f}: " + "; ".join(
                f"{pol} " + "/".join(f"{100 * float(x):.1f}" for x in v) for pol, v in r.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
