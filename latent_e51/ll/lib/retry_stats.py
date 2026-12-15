"""libero_latent D11 (GOAL.md section 4.3): statistics of K attempts from the same scene.

A scene's outcomes are a row of booleans (attempt 1..K). Everything here works on such rows; the loaders turn the
RoboTwin DPT-probe directory (outputs/dpt_probe/run1, Zero-WAM, 8 tasks x 10 scenes x 4 attempts) and libero_latent's
multi_attempt result files into rows and failure paths.

  per_attempt        successes at attempt k / number of scenes
  cumulative         success within the first k attempts; bootstrap_cumulative: 95% interval, scenes resampled with
                     replacement (2000 resamples, random.Random(0), percentiles 2.5 / 97.5 by sorted index 49 / 1949,
                     the procedure of paper_icml2027/scripts/make_figures.py retry_figure)
  conditional        success at attempt k among the scenes without a success in attempts 1..k-1, Wilson interval
  beta_binomial_mle  maximum-likelihood Beta(a, b) of the per-scene success probability (coarse-to-fine grid in log
                     space, as make_figures.py); predicted cumulative 1 - prod_{j<k} (b + j) / (a + b + j) and
                     conditional a / (a + b + k - 1); homogeneous reference (every scene has the mean rate p):
                     cumulative 1 - (1 - p)^k, conditional p
  scene_classes      always_fail / mixed / always_success
  failure_consistency  definition of Zero-WAM evaluation/robotwin/attempt_record.py summarize_task: every failed
                     attempt's end-effector path (xyz of each arm) is resampled to 50 points on normalised time; the
                     distance of two paths is the mean over the points of the per-arm Euclidean distance averaged over
                     the arms. same scene: all pairs of failed attempts of one scene; other scene: the first failed
                     attempt of two scenes, all pairs of scenes with a failure (a random 200 of them if there are more,
                     np.random.default_rng(0)); both means rounded to 4 decimals (metres), ratio = their quotient
                     rounded to 3 decimals (failure_path_dist_same_scene_m / _other_scene_m / failure_consistency_ratio)
  mcnemar            paired exact McNemar test of "success within K" of two branches, scenes as pairs
  chain_attempts / load_branch   rows of one chain of a result with a shared first attempt (--branches 1):
                     H = [attempt 1] + branches.history, R = [attempt 1] + branches.no_history (E7.1)
"""

from __future__ import annotations

import json
import math
import pathlib
import random
from itertools import combinations

import numpy as np

TRAJ_POINTS = 50


# ----------------------------------------------------------------------------------------------------------------------
# basic rates

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _check(rows) -> int:
    rows = [list(map(bool, r)) for r in rows]
    if not rows:
        raise ValueError("no scenes")
    K = len(rows[0])
    if any(len(r) != K for r in rows):
        raise ValueError("every scene needs the same number of attempts")
    return K


def first_success(rows) -> list[int | None]:
    """0-based index of each scene's first success (None: never)."""
    return [next((k for k, s in enumerate(r) if s), None) for r in rows]


def per_attempt(rows) -> list[int]:
    K = _check(rows)
    return [sum(bool(r[k]) for r in rows) for k in range(K)]


def cumulative(rows) -> list[float]:
    K = _check(rows)
    first = first_success(rows)
    return [sum(f is not None and f < k for f in first) / len(rows) for k in range(1, K + 1)]


def cumulative_counts(rows) -> list[int]:
    K = _check(rows)
    first = first_success(rows)
    return [sum(f is not None and f < k for f in first) for k in range(1, K + 1)]


def conditional(rows) -> list[tuple[int, int]]:
    """(successes at attempt k, scenes at risk = no success before k) for k = 1..K."""
    K = _check(rows)
    first = first_success(rows)
    return [(sum(bool(r[k]) for r, f in zip(rows, first) if f is None or f >= k),
             sum(1 for f in first if f is None or f >= k)) for k in range(K)]


def bootstrap_cumulative(rows, n_boot: int = 2000, seed: int = 0) -> list[tuple[float, float]]:
    K = _check(rows)
    first = first_success(rows)
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = [first[rng.randrange(len(first))] for _ in first]
        boot.append([sum(f is not None and f < k for f in s) / len(s) for k in range(1, K + 1)])
    lo_i, hi_i = round(0.025 * n_boot) - 1, round(0.975 * n_boot) - 1
    out = []
    for k in range(K):
        c = sorted(v[k] for v in boot)
        out.append((c[lo_i], c[hi_i]))
    return out


def scene_classes(rows) -> dict[str, int]:
    K = _check(rows)
    x = [sum(map(bool, r)) for r in rows]
    return {"always_fail": x.count(0), "mixed": sum(0 < v < K for v in x), "always_success": x.count(K)}


# ----------------------------------------------------------------------------------------------------------------------
# Beta-binomial

def beta_binomial_mle(x: list[int], n: int) -> tuple[float, float]:
    """Maximum-likelihood Beta(a, b) for per-scene success counts x out of n (coarse-to-fine grid in log space, 6
    rounds of 81 x 81 points starting at [-4, 4]^2, the window shrinking 10x around the best point each round)."""
    counts = {v: x.count(v) for v in set(x)}

    def lbeta(a, b):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    def ll(a, b):
        return sum(c * (lbeta(v + a, n - v + b) - lbeta(a, b)) for v, c in counts.items())

    lo, hi, best = (-4.0, -4.0), (4.0, 4.0), None
    for _ in range(6):
        grid_a = [lo[0] + (hi[0] - lo[0]) * i / 80 for i in range(81)]
        grid_b = [lo[1] + (hi[1] - lo[1]) * i / 80 for i in range(81)]
        best = max(((ll(math.exp(la), math.exp(lb)), la, lb) for la in grid_a for lb in grid_b))
        da, db = (hi[0] - lo[0]) / 20, (hi[1] - lo[1]) / 20
        lo, hi = (best[1] - da, best[2] - db), (best[1] + da, best[2] + db)
    return math.exp(best[1]), math.exp(best[2])


def beta_binomial_loglik(x: list[int], n: int, a: float, b: float) -> float:
    """Full log-likelihood (with the binomial coefficients)."""
    def lbeta(p, q):
        return math.lgamma(p) + math.lgamma(q) - math.lgamma(p + q)

    return sum(math.log(math.comb(n, v)) + lbeta(v + a, n - v + b) - lbeta(a, b) for v in x)


def beta_cumulative(a: float, b: float, K: int) -> list[float]:
    return [1 - math.prod((b + j) / (a + b + j) for j in range(k)) for k in range(1, K + 1)]


def beta_conditional(a: float, b: float, K: int) -> list[float]:
    """P(success at attempt k | failures at 1..k-1) = a / (a + b + k - 1), k = 1..K."""
    return [a / (a + b + k) for k in range(K)]


def homogeneous(p: float, K: int) -> dict[str, list[float]]:
    return {"cumulative": [1 - (1 - p) ** k for k in range(1, K + 1)], "conditional": [p] * K}


# ----------------------------------------------------------------------------------------------------------------------
# failure paths

def resample_path(xyz, points: int = TRAJ_POINTS) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    if len(xyz) == 1:
        return np.repeat(xyz, points, axis=0)
    src = np.linspace(0.0, 1.0, len(xyz))
    dst = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(dst, src, xyz[:, d]) for d in range(xyz.shape[1])], axis=1)


def path_distance(a, b, arms: int = 1) -> float:
    """Mean over the resampled points of the per-arm Euclidean distance averaged over the arms (paths: T x 3*arms)."""
    a, b = resample_path(a), resample_path(b)
    if a.shape[1] != 3 * arms or b.shape[1] != 3 * arms:
        raise ValueError(f"paths must be T x {3 * arms}")
    tot = 0
    for i in range(arms):
        tot = tot + np.linalg.norm(a[:, 3 * i:3 * i + 3] - b[:, 3 * i:3 * i + 3], axis=1)
    return float(np.mean(tot) / float(arms))


def failure_consistency(failures: dict, arms: int = 1, max_pairs: int = 200, seed: int = 0) -> dict:
    """failures: scene -> list of failed attempts' paths (attempt order). See the module docstring."""
    within, across = [], []
    for paths in failures.values():
        within += [path_distance(a, b, arms) for a, b in combinations(paths, 2)]
    scenes = sorted(failures)
    rng = np.random.default_rng(seed)
    pairs = list(combinations(scenes, 2))
    sampled = len(pairs) > max_pairs
    if sampled:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    for s, t in pairs:
        across.append(path_distance(failures[s][0], failures[t][0], arms))

    def mean_or_none(v):
        return round(float(np.mean(v)), 4) if v else None

    w, c = mean_or_none(within), mean_or_none(across)
    return {"failed_attempts": int(sum(len(v) for v in failures.values())), "same_scene_pairs": len(within),
            "other_scene_pairs": len(across), "other_scene_pairs_sampled": sampled,
            "failure_path_dist_same_scene_m": w, "failure_path_dist_other_scene_m": c,
            "failure_consistency_ratio": round(w / c, 3) if w is not None and c else None}


# ----------------------------------------------------------------------------------------------------------------------
# paired test

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b / c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def mcnemar(rows_a, rows_b, K: int | None = None) -> dict:
    """Paired McNemar on "success within K attempts" (default: all attempts); rows in the same scene order."""
    if len(rows_a) != len(rows_b):
        raise ValueError("both branches need the same scenes")
    Ka = _check(rows_a) if K is None else K
    sa = [any(r[:Ka]) for r in rows_a]
    sb = [any(r[:Ka]) for r in rows_b]
    b = sum(x and not y for x, y in zip(sa, sb))
    c = sum(y and not x for x, y in zip(sa, sb))
    return {"K": Ka, "n": len(sa), "a_success": sum(sa), "b_success": sum(sb), "a_only": b, "b_only": c,
            "p_exact": mcnemar_exact(b, c)}


# ----------------------------------------------------------------------------------------------------------------------
# everything for one set of scenes

def summarize(rows, failures: dict | None = None, arms: int = 1, n_boot: int = 2000) -> dict:
    K = _check(rows)
    n = len(rows)
    x = [sum(map(bool, r)) for r in rows]
    a, b = beta_binomial_mle(x, K)
    pbar = sum(x) / (K * n)
    cond = conditional(rows)
    hom = homogeneous(pbar, K)
    out = {
        "scenes": n, "attempts": K,
        "per_attempt": per_attempt(rows), "per_attempt_rate": [v / n for v in per_attempt(rows)],
        "cumulative": cumulative(rows), "cumulative_counts": cumulative_counts(rows),
        "cumulative_bootstrap_ci95": bootstrap_cumulative(rows, n_boot=n_boot),
        "conditional": [{"k": k + 1, "successes": s, "at_risk": r, "rate": s / r if r else None,
                         "wilson95": wilson(s, r)} for k, (s, r) in enumerate(cond)],
        "beta_mle": [a, b], "beta_mle_loglik": beta_binomial_loglik(x, K, a, b),
        "beta_mle_at_grid_edge": abs(math.log(a)) > 4.0 or abs(math.log(b)) > 4.0,
        "beta_mean": a / (a + b), "beta_cumulative": beta_cumulative(a, b, K),
        "beta_conditional": beta_conditional(a, b, K),
        "mean_p": pbar, "homogeneous_cumulative": hom["cumulative"], "homogeneous_conditional": hom["conditional"],
        "scene_classes": scene_classes(rows), "successes_per_scene_hist": {str(v): x.count(v) for v in range(K + 1)},
    }
    out["mixed_fraction"] = out["scene_classes"]["mixed"] / n
    if failures is not None:
        out["failure_paths"] = failure_consistency(failures, arms=arms)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# loaders

def load_robotwin(root) -> dict:
    """Zero-WAM DPT probe: task -> {"seeds", "rows" (scenes.jsonl results), "meta_rows" (attempt meta.json success),
    "failures" (seed -> failed attempts' 2-arm xyz paths from trajectory.npz states[:, 0:3] and [:, 8:11]),
    "summary" (the task's summary.json)}; tasks in sorted order."""
    root = pathlib.Path(root)
    out = {}
    for f in sorted(root.glob("*/scenes.jsonl")):
        task = f.parent.name
        scenes = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        seeds = [int(s["seed"]) for s in scenes]
        rows = [[bool(v) for v in s["results"]] for s in scenes]
        meta_rows, failures = [], {}
        for seed in seeds:
            metas = sorted((json.loads(p.read_text()) | {"_dir": str(p.parent)}
                            for p in (f.parent / f"seed_{seed}").glob("attempt_*/meta.json")),
                           key=lambda m: m["attempt"])
            meta_rows.append([bool(m["success"]) for m in metas])
            for m in metas:
                if not m["success"]:
                    st = np.load(pathlib.Path(m["_dir"]) / "trajectory.npz")["states"]
                    failures.setdefault(seed, []).append(np.concatenate([st[:, 0:3], st[:, 8:11]], axis=1))
        summ = f.parent / "summary.json"
        out[task] = {"seeds": seeds, "rows": rows, "meta_rows": meta_rows, "failures": failures,
                     "summary": json.loads(summ.read_text()) if summ.exists() else None}
    return out


def load_result(path) -> dict:
    """A multi_attempt result file: header, rows (attempt successes of the main chain per init state), init states,
    failures (init state -> eef paths of the failed attempts)."""
    d = json.loads(pathlib.Path(path).read_text())
    rows, inits, failures = [], [], {}
    for tr in d["trials"]:
        rows.append([bool(a["success"]) for a in tr["attempts"]])
        inits.append(tr["init_state"])
        for a in tr["attempts"]:
            if not a["success"]:
                failures.setdefault(tr["init_state"], []).append(np.asarray(a["eef_path"], dtype=float))
    return {"header": {k: v for k, v in d.items() if k != "trials"}, "trials": d["trials"], "rows": rows,
            "init_states": inits, "failures": failures}


def chain_attempts(trial: dict, branch: str | None = None) -> list[dict]:
    """The attempt records of one init state along one chain: branch None = the main chain (trial["attempts"]);
    "history" / "no_history" (--branches 1, shared first attempt) = [attempt 1] + trial["branches"][branch]
    (E7.1: H = [a1] + branches.history, R = [a1] + branches.no_history)."""
    if branch is None:
        return list(trial["attempts"])
    if "branches" not in trial or len(trial["attempts"]) != 1:
        raise ValueError(f"init state {trial.get('init_state')}: no shared first attempt with branches")
    return [trial["attempts"][0]] + list(trial["branches"][branch])


def load_branch(path, branch: str | None = None) -> dict:
    """load_result for one chain of a result file (see chain_attempts): rows, init states, failures, attempts."""
    d = json.loads(pathlib.Path(path).read_text())
    rows, inits, failures, chains = [], [], {}, []
    for tr in d["trials"]:
        att = chain_attempts(tr, branch)
        chains.append(att)
        rows.append([bool(a["success"]) for a in att])
        inits.append(tr["init_state"])
        for a in att:
            if not a["success"]:
                failures.setdefault(tr["init_state"], []).append(np.asarray(a["eef_path"], dtype=float))
    return {"header": {k: v for k, v in d.items() if k != "trials"}, "branch": branch, "rows": rows,
            "init_states": inits, "failures": failures, "attempts": chains}
