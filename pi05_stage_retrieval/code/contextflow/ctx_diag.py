"""Post-hoc alignment of a rollout to its demonstration (ctx_index GOAL.md section 3.3, diagnostics; nothing here
affects a policy).

The rollout is known at its inferences (trials[i].retrieval of a ctxindex / replay-phase result: EE position `eef` and
finger opening `grip` at t = 0, 5, 10, ...), the demonstration at every step. DTW on the cost
||eef - eef_demo|| + 1.0 x |grip - grip_demo| (the metric of the `state` alignment): the path starts at (first inference,
step 0); a successful rollout ends at (last inference, L - 1), a failed one at its cheapest demonstration step. j* of an
inference = the middle (lower median) of the demonstration steps the path matches to it.
"""

from __future__ import annotations

import numpy as np

GRIP_WEIGHT = 1.0


def features(state) -> np.ndarray:
    """[n, 8] states -> [n, 4] (EE position, finger opening)."""
    s = np.asarray(state, dtype=np.float64)
    return np.concatenate([s[:, :3], (s[:, 6] - s[:, 7])[:, None]], axis=1)


def cost_matrix(a, b) -> np.ndarray:
    """a [n, 4], b [m, 4] -> [n, m] position distance + GRIP_WEIGHT x opening difference."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    pos = np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=-1)
    return pos + GRIP_WEIGHT * np.abs(a[:, None, 3] - b[None, :, 3])


def dtw_path(cost: np.ndarray, end_free: bool) -> list[tuple[int, int]]:
    """Standard DTW (steps (1,0), (0,1), (1,1)) from (0, 0) to (n-1, m-1), or to (n-1, argmin) with end_free."""
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ci = cost[i - 1]
        for j in range(1, m + 1):
            D[i, j] = ci[j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j = n, (int(np.argmin(D[n, 1:])) + 1 if end_free else m)
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        cands = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min((c for c in cands if c[1] >= 1 and c[2] >= 1), key=lambda c: c[0])
        path.append((i - 1, j - 1))
    return path[::-1]


def posthoc_positions(rollout_feats, demo_feats, success: bool) -> np.ndarray:
    """j* for every rollout point."""
    path = dtw_path(cost_matrix(rollout_feats, demo_feats), end_free=not success)
    matched: dict[int, list[int]] = {}
    for i, j in path:
        matched.setdefault(i, []).append(j)
    return np.asarray([sorted(matched[i])[(len(matched[i]) - 1) // 2] for i in range(len(rollout_feats))], dtype=np.int64)


def trial_errors(retrieval: list[dict], demo_state, success: bool) -> dict | None:
    """|j - j*| of one trial from its per-inference records (needs eef, grip, j)."""
    recs = [r for r in retrieval or [] if "eef" in r and "j" in r]
    if not recs:
        return None
    roll = np.asarray([[*r["eef"], r["grip"]] for r in recs], dtype=np.float64)
    js = np.asarray([r["j"] for r in recs], dtype=np.int64)
    jstar = posthoc_positions(roll, features(demo_state), success)
    return {"t": [int(r.get("t_pol", r.get("t", 0))) for r in recs], "j": js.tolist(), "j_star": jstar.tolist(),
            "abs_err": np.abs(js - jstar).tolist()}
