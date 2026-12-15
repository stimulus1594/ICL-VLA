"""Metrics of GOAL.md 4.4 with episode-level (or branch-point-level) bootstrap intervals."""

from __future__ import annotations

import numpy as np
from scipy import stats


def match_boundaries(pred: list[int], gt: list[int], tol: int) -> int:
    """Number of one-to-one matches |p - g| <= tol, greedy by distance (each prediction / label used once)."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    used_p, used_g, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            n += 1
    return n


def f1_counts(preds: list[list[int]], gts: list[list[int]], tol: int) -> np.ndarray:
    """[n_episodes, 3] = (TP, FP, FN) per episode."""
    out = np.zeros((len(preds), 3), np.int64)
    for e, (p, g) in enumerate(zip(preds, gts)):
        tp = match_boundaries(p, g, tol)
        out[e] = (tp, len(p) - tp, len(g) - tp)
    return out


def f1_from_counts(c: np.ndarray) -> float:
    tp, fp, fn = c.sum(0)
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pair_counts(scores: np.ndarray, success: np.ndarray) -> tuple[float, int]:
    """(correct pairs with ties as 0.5, number of (success, failure) pairs) inside one branch point."""
    s, y = np.asarray(scores, float), np.asarray(success, bool)
    sp, sf = s[y], s[~y]
    if len(sp) == 0 or len(sf) == 0:
        return 0.0, 0
    d = sp[:, None] - sf[None, :]
    return float((d > 0).sum() + 0.5 * (d == 0).sum()), int(d.size)


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).correlation)


def bootstrap(fn, n_items: int, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of fn(indices) over resampled item indices."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = fn(rng.integers(0, n_items, n_items))
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def f1_with_ci(counts: np.ndarray, n_boot=1000):
    return {"value": f1_from_counts(counts), "ci95": bootstrap(lambda i: f1_from_counts(counts[i]), len(counts), n_boot),
            "tp_fp_fn": [int(x) for x in counts.sum(0)], "n_episodes": int(len(counts))}


def auc_with_ci(pos, neg, n_boot=1000, seed=0):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        vals.append(auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]))
    ci = (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))) if vals else (float("nan"),) * 2
    return {"value": auc(pos, neg), "ci95": ci,
            "n_success": int(len(pos)), "n_failure": int(len(neg))}


def pairs_with_ci(per_group: list[tuple[float, int]], n_boot=1000):
    c = np.asarray([x[0] for x in per_group], float)
    n = np.asarray([x[1] for x in per_group], float)
    keep = n > 0
    c, n = c[keep], n[keep]
    val = float(c.sum() / max(1, n.sum()))
    ci = bootstrap(lambda i: float(c[i].sum() / max(1, n[i].sum())), len(c), n_boot) if len(c) and n_boot else (float("nan"),) * 2
    return {"value": val, "ci95": ci, "n_branch_points": int(len(c)), "n_pairs": int(n.sum())}


def mean_with_ci(x, n_boot=1000):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) == 0:
        return {"value": float("nan"), "ci95": (float("nan"), float("nan")), "n": 0}
    return {"value": float(x.mean()), "ci95": bootstrap(lambda i: float(x[i].mean()), len(x), n_boot), "n": int(len(x))}
