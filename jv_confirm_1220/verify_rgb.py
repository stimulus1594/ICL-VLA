"""Independent wrist and requested-video classifiers. No action features or simulator labels at inference."""

from __future__ import annotations

import numpy as np
from protocol import require

N = 8
EMPTY = N
REG = 0.2


def demo(z, frames, span):
    from ground_model import region

    return region(z, frames, *span)


def wrist(z):
    # The gripper is in the center of the wrist camera. Preserve coarse local appearance.
    require(z.ndim == 4 and z.shape[1:3] == (16, 16), "wrist tokens")
    return np.concatenate(
        [z.mean((1, 2)), z[:, 4:12, 4:12].mean((1, 2)), z[:, 6:14, 6:10].mean((1, 2))], axis=1
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-6)


def train(x, y, n):
    # Kernel ridge with balanced total weight per class. No validation features in normalization.
    require(
        x.ndim == 2 and len(y) == len(x) and set(y) == set(range(n)) and np.isfinite(x).all(),
        "training coverage",
    )
    center = x.mean(0)
    scale = x.std(0).clip(0.01)
    a = unit(np.clip((x - center) / scale, -5, 5)).astype(np.float64)
    freq = np.bincount(y, minlength=n)
    diag = REG * freq[y] / freq.mean()
    coeff = np.linalg.solve(a @ a.T + np.diag(diag), np.eye(n)[y])
    proto = unit(np.stack([a[y == i].mean(0) for i in range(n)]))
    return {"center": center, "scale": scale, "w": (a.T @ coeff).astype("f"), "proto": proto.astype("f")}


def classify(model, domain, x):
    def param(k):
        return model[domain + "_" + k]

    a = unit(np.clip((x - param("center")) / param("scale"), -5, 5))
    scores = a @ param("w")
    require(np.isfinite(scores).all(), "verifier output")
    ids = scores.argmax(-1)
    top = np.sort(scores, axis=-1)
    # Margins are evidence scores, not probabilities.
    affinity = np.take_along_axis(a @ param("proto").T, ids[..., None], axis=-1)[..., 0]
    return ids, top[..., -1] - top[..., -2], affinity


def verdict(model, requested, observed):
    """Called only when the policy intends to stop. Uncertain and mismatched cases abstain."""
    a, b, c = (v.item() for v in classify(model, "demo", requested))
    x, y, z = (v.item() for v in classify(model, "wrist", observed))
    if x == EMPTY:
        reason = "empty"
    elif a != x:
        reason = "mismatch"
    elif min(b, y) < float(model["margin"][0]) or min(c, z) < float(model["affinity"][0]):
        reason = "uncertain"
    else:
        reason = "verified"
    return {
        "reason": reason,
        "agreement": bool(a == x),
        "demo_margin": b,
        "wrist_margin": y,
        "demo_similarity": c,
        "wrist_similarity": z,
    }


def fit(train_data, val_data):
    model = {}
    counts = {}
    for name, n in (("demo", N), ("wrist", N + 1)):
        x, y = train_data[name]
        counts[name] = np.bincount(y, minlength=n).tolist()
        model.update({name + "_" + k: v for k, v in train(x, y, n).items()})
    a, b, c = classify(model, "demo", val_data["demo"][0])
    x, y, z = classify(model, "wrist", val_data["wrist"][0])
    d, w = val_data["demo"][1], val_data["wrist"][1]
    good = d[:, None] == w[None, :]
    agree = (a[:, None] == x[None, :]) & (x[None, :] != EMPTY)
    require(good.any() and (~good).any(), "no validation pairs")
    candidates = []
    # Score all same-object and mismatched/empty pairs. Penalize rejecting a correct grasp.
    for margin in (0.0, 0.04, 0.08, 0.12, 0.20):
        for affinity in (-1.0, 0.02, 0.08, 0.15, 0.25):
            accept = (
                agree
                & (np.minimum(b[:, None], y[None, :]) >= margin)
                & (np.minimum(c[:, None], z[None, :]) >= affinity)
            )
            keep = float(accept[good].mean())
            leak = float(accept[~good].mean())
            candidates.append((keep - 2 * leak, keep, -leak, margin, affinity))
    _, keep, neg, m, s = max(candidates)
    model.update(margin=np.array([m], dtype="f"), affinity=np.array([s], dtype="f"))
    return model, {
        "train_counts": counts,
        "val_counts": {
            "demo": np.bincount(d, minlength=N).tolist(),
            "wrist": np.bincount(w, minlength=N + 1).tolist(),
        },
        "demo_acc": float((a == d).mean()),
        "wrist_acc": float((x == w).mean()),
        "same_keep": keep,
        "different_accept": -neg,
        "margin": m,
        "affinity": s,
    }
