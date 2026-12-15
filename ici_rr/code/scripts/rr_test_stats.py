"""Tests of scripts/rr_stats.py (ici_rr/GOAL.md 5.3: the Newcombe formula is written by hand and tested on a hand-
worked example).  python3 scripts/rr_test_stats.py   (exit 1 on a failure)

Example 1, worked by hand (z = 1.959963984540054, z^2 = 3.841458820694124, n = 80), table a=10 b=20 c=5 d=45:
  p1 = 30/80 = 0.375, p2 = 15/80 = 0.1875, D = 0.1875.
  1 + z^2/n = 1.0480182353, 1/(1 + z^2/n) = 0.9541818705, z^2/(2n) = 0.0240091176, z^2/(4n^2) = 0.000150056985.
  Wilson p1: s = sqrt(0.375*0.625/80 + 0.000150056985) = sqrt(0.003079744485) = 0.0554954456; z*s = 0.1087690747;
    half = 0.1037854792; centre = 0.3990091176 * 0.9541818705 = 0.3807272662 -> (0.2769417870, 0.4845127454).
  Wilson p2: s = sqrt(0.1875*0.8125/80 + 0.000150056985) = sqrt(0.002054353860) = 0.0453249805; z*s = 0.0888353294;
    half = 0.0847650608; centre = 0.2115091176 * 0.9541818705 = 0.2018181655 -> (0.1170531047, 0.2865832263).
  phi = (10*45 - 20*5) / sqrt(30*50*15*65) = 350 / 1209.3386623 = 0.2894143807.
  delta^2 = 0.0980582130^2 - 2*0.2894143807*0.0980582130*0.0990832263 + 0.0990832263^2
          = 0.0096154131 - 0.0056238563 + 0.0098174857 = 0.0138090426; delta = 0.1175118827; L = 0.0699881173.
  eps^2   = 0.1095127454^2 - 2*0.2894143807*0.1095127454*0.0704468953 + 0.0704468953^2
          = 0.0119930414 - 0.0044655672 + 0.0049627651 = 0.0124902393; eps = 0.1117597391; U = 0.2992597391.
  (A first pass of this hand calculation had the last two terms as 0.0044655620 and 0.0049627650 and gave
  U = 0.2992597620; the test caught the slip, and the products above were redone digit by digit.)
  McNemar: b + c = 25, min 5: 2 * (1 + 25 + 300 + 2300 + 12650 + 53130) / 2^25 = 136812 / 33554432 = 0.0040773153.
Example 2 (a marginal total is 0, so phi = 0), a=0 b=0 c=3 d=77: p1 = 0, p2 = 0.0375, D = -0.0375.
  Wilson 0/80 = (0, z^2/(n + z^2)) = (0, 3.8414588207/83.8414588207) = (0, 0.0458181295).
  Wilson 3/80: s = sqrt(0.0375*0.9625/80 + 0.000150056985) = sqrt(0.000601228860) = 0.0245199686; z*s = 0.0480582553;
    half = 0.0458563160; centre = 0.0615091176 * 0.9541818705 = 0.0586908851 -> (0.0128345691, 0.1045472010).
  L = D - sqrt(0 + (0.1045472010 - 0.0375)^2) = -0.1045472010;
  U = D + sqrt(0.0458181295^2 + (0.0375 - 0.0128345691)^2) = -0.0375 + sqrt(0.0020993010 + 0.0006083835)
    = -0.0375 + 0.0520354155 = 0.0145354155.  McNemar: 2 * 1/8 = 0.25.
Example 3: the R1 / R3 val pairing of GOAL.md 1.1 (R1 only 16, R3 only 0): p = 2 / 2^16 = 3.0517578125e-05.
Independent check: the Wilson bounds also as the two roots of |p - A| = z sqrt(A (1 - A) / n), found by bisection.
"""

from __future__ import annotations

import math
import sys

import rr_stats as S

FAILS = []


def close(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.10g} (hand: {want:.10g}, tol {tol:g})")
    if not ok:
        FAILS.append(name)


def eq(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r} (want {want!r})")
    if not ok:
        FAILS.append(name)


def wilson_bisect(x: int, n: int, z: float = S.Z95) -> tuple[float, float]:
    p = x / n
    f = lambda A: abs(p - A) - z * math.sqrt(A * (1 - A) / n)  # noqa: E731

    def root(lo, hi):  # f(lo) > 0 >= f(hi) or the reverse
        flo = f(lo)
        for _ in range(200):
            mid = (lo + hi) / 2
            if (f(mid) > 0) == (flo > 0):
                lo, flo = mid, f(mid)
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if x == 0 else root(0.0, p)
    upper = 1.0 if x == n else root(1.0, p)
    return lower, upper


def main() -> None:
    from scipy.stats import norm

    close("z = norm.ppf(0.975)", S.Z95, float(norm.ppf(0.975)), 1e-15)
    # example 1
    l1, u1 = S.wilson(30, 80)
    close("ex1 Wilson p1 lower", l1, 0.2769417870, 1e-9)
    close("ex1 Wilson p1 upper", u1, 0.4845127454, 1e-9)
    l2, u2 = S.wilson(15, 80)
    close("ex1 Wilson p2 lower", l2, 0.1170531047, 1e-9)
    close("ex1 Wilson p2 upper", u2, 0.2865832263, 1e-9)
    close("ex1 phi", S.phi(10, 20, 5, 45), 0.2894143807, 1e-9)
    D, L, U = S.newcombe10(10, 20, 5, 45)
    close("ex1 D", D, 0.1875, 1e-15)
    close("ex1 L", L, 0.0699881173, 2e-9)
    close("ex1 U", U, 0.2992597391, 2e-9)
    close("ex1 McNemar p", S.mcnemar_exact(20, 5), 0.0040773153, 1e-10)
    # example 2
    l1, u1 = S.wilson(0, 80)
    close("ex2 Wilson 0/80 lower", l1, 0.0, 1e-15)
    close("ex2 Wilson 0/80 upper", u1, 0.0458181295, 1e-9)
    l2, u2 = S.wilson(3, 80)
    close("ex2 Wilson 3/80 lower", l2, 0.0128345691, 1e-9)
    close("ex2 Wilson 3/80 upper", u2, 0.1045472010, 1e-9)
    eq("ex2 phi (a marginal total is 0)", S.phi(0, 0, 3, 77), 0.0)
    D, L, U = S.newcombe10(0, 0, 3, 77)
    close("ex2 L", L, -0.1045472010, 1e-9)
    close("ex2 U", U, 0.0145354155, 2e-9)
    close("ex2 McNemar p", S.mcnemar_exact(0, 3), 0.25, 1e-15)
    # Wilson closed form against bisection of the score equation
    for x in (0, 1, 3, 15, 30, 40, 79, 80):
        lw, uw = S.wilson(x, 80)
        lb, ub = wilson_bisect(x, 80)
        close(f"Wilson {x}/80 lower: closed form vs bisection", lw, lb, 1e-12)
        close(f"Wilson {x}/80 upper: closed form vs bisection", uw, ub, 1e-12)
    # example 3 and edge cases
    close("ex3 McNemar p (16 vs 0)", S.mcnemar_exact(16, 0), 3.0517578125e-05, 1e-18)
    eq("McNemar p with no discordant pair", S.mcnemar_exact(0, 0), 1.0)
    eq("McNemar symmetric", S.mcnemar_exact(7, 3), S.mcnemar_exact(3, 7))
    eq("McNemar capped at 1 (b = c)", S.mcnemar_exact(4, 4), 1.0)
    D, L, U = S.newcombe10(5, 0, 0, 75)
    eq("no discordant pair: D", D, 0.0)
    eq("no discordant pair: interval contains 0", L <= 0 <= U, True)
    # the compare() table
    x = {i: i < 30 for i in range(80)}            # X succeeds on pairs 0-29
    y = {i: 20 <= i < 35 for i in range(80)}      # Y on 20-34: a = 10 (20-29), b = 20, c = 5 (30-34), d = 45
    r = S.compare(x, y)
    eq("compare table", (r["a"], r["b"], r["c"], r["d"], r["n"]), (10, 20, 5, 45, 80))
    close("compare L", r["ci"][0], 0.0699881173, 2e-9)
    eq("compare rule (D 18.75 pp, p 0.0041)", r["rule"], "明显更高")
    r2 = S.compare(y, x)
    close("compare reversed: D", r2["diff"], -0.1875, 1e-15)
    close("compare reversed: L = -U", r2["ci"][0], -0.2992597391, 2e-9)
    # rules, boundaries in counts of 80 (15 pp = 12, 5 pp = 4, 10 pp = 8)
    eq("rule +12/80, p 0.009", S.rule_two(12, 80, 0.009), "明显更高")
    eq("rule +11/80, p 0.001", S.rule_two(11, 80, 0.001), "不确定")
    eq("rule -12/80, p 0.001", S.rule_two(-12, 80, 0.001), "明显更低")
    eq("rule +12/80, p 0.01", S.rule_two(12, 80, 0.01), "不确定")
    eq("rule +3/80, p 0.05", S.rule_two(3, 80, 0.05), "没有明显差别")
    eq("rule +4/80, p 0.5", S.rule_two(4, 80, 0.5), "不确定")
    eq("rule -3/80, p 0.04", S.rule_two(-3, 80, 0.04), "不确定")
    eq("R1 rule 7/80, p 0.2", S.rule_r1(7, 80, 0.2), "接近 R1")
    eq("R1 rule -7/80, p 0.2", S.rule_r1(-7, 80, 0.2), "接近 R1")
    eq("R1 rule 8/80, p 0.2", S.rule_r1(8, 80, 0.2), "不确定")
    eq("R1 rule 12/80, p 0.005", S.rule_r1(12, 80, 0.005), "仍明显低于 R1")
    eq("R1 rule 12/80, p 0.02", S.rule_r1(12, 80, 0.02), "不确定")
    eq("overall 明显更高 / 接近 R1", S.overall("明显更高", "接近 R1"), "示范沿用是 R3 失败的主要原因")
    eq("overall 明显更高 / 仍明显低于 R1", S.overall("明显更高", "仍明显低于 R1"), "示范沿用是原因之一，但不是全部")
    eq("overall 明显更高 / 不确定", S.overall("明显更高", "不确定"), "示范沿用至少是原因之一")
    eq("overall 没有明显差别", S.overall("没有明显差别", "仍明显低于 R1"), "示范沿用不是主要原因")
    eq("overall 不确定", S.overall("不确定", "接近 R1"), "不确定。报告写清楚还差什么证据，不加试验")
    eq("overall 明显更低", S.overall("明显更低", "接近 R1"), "不确定。报告写清楚还差什么证据，不加试验")
    print("FAILED:" if FAILS else "all passed", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
