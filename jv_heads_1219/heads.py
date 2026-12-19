"""Manual-request status only. Fit two logits on top of immutable cached features."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from protocol import file_hash, require

WIDTH = 192
DIM = WIDTH * 4 + 8
STEPS = 800
BATCH = 96
SEED = 121922


def inputs(q, selected, state):
    """q is the frozen current feature. selected is a frozen, predicted video slot."""
    q, s, x = (np.asarray(v, dtype=np.float32) for v in (q, selected, state))
    require(q.shape == s.shape == (WIDTH,) and x.shape == (8,), "feature dimensions")
    return np.concatenate((q, s, q * s, np.abs(q - s), x))


def targets(phase):
    # Rows are the two requests given exactly the same observation and support.
    # Columns are [ready, done]. Phase 2 is after the final release.
    require(phase in (0, 1, 2), "phase")
    return np.array([[i == phase, i < phase] for i in (0, 1)], np.float32)


def init(x):
    require(x.ndim == 3 and x.shape[1:] == (2, DIM) and np.isfinite(x).all(), "cache")
    g = np.random.default_rng(SEED)

    def weight(i, j):
        return (g.normal(size=(i, j)) * np.sqrt(2.0 / i)).astype(np.float32)

    norms = {"mean": x.mean((0, 1)), "scale": x.std((0, 1)).clip(0.005)}
    train = {
        "w1": weight(DIM, 128),
        "b1": np.zeros(128, np.float32),
        "w2": weight(128, 64),
        "b2": np.zeros(64, np.float32),
        "out": weight(64, 2) * 0.25,
        "bias": np.zeros(2, np.float32),
    }
    return norms, train


def apply(params, norms, x, xp=np):
    z = xp.clip((x - norms["mean"]) / norms["scale"], -6.0, 6.0)
    z = xp.maximum(0.0, z @ params["w1"] + params["b1"])
    z = xp.maximum(0.0, z @ params["w2"] + params["b2"])
    return z @ params["out"] + params["bias"]


def load(path, expected):
    require(file_hash(path) == expected, "head digest")
    with np.load(path, allow_pickle=False) as z:
        norms, params = init(np.zeros((2, 2, DIM), np.float32))
        spec = {**norms, **params}
        require(set(z.files) == set(spec), "unexpected parameters")
        p = {k: z[k] for k in spec}
    require(
        all(a.shape == spec[k].shape and a.dtype == np.float32 and np.isfinite(a).all() for k, a in p.items())
        and (p["scale"] > 0).all(),
        "invalid trained head",
    )
    return p


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def diagnostics(logits, y):
    eligible = y[:, :, 0].sum(axis=1) == 1
    valid = y[:, :, 0] == 1
    done = y[:, :, 1] == 1
    probs = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    check = probs[:, :, 1] >= 0.70
    go = (probs[:, :, 0] >= 0.60) & ~check
    exact = (go == valid) & (check == done)
    return {
        "n": len(y),
        "ready_pairs": int(eligible.sum()),
        "pair_order": int(np.sum((logits[:, :, 0].argmax(1) == valid.argmax(1)) & eligible)),
        "both_decisions": int(exact.all(1).sum()),
        "true_start": int((go & valid).sum()),
        "false_start": int((go & ~valid).sum()),
        "done_correct": int((check & done).sum()),
        "done_total": int(done.sum()),
        "premature": int((check & ~done).sum()),
        "bce": float(np.mean(np.logaddexp(0, logits) - y * logits)),
    }


def fit(x, y, valid, checkpoint, notify=lambda *args: None, steps=STEPS):
    # x and y are host arrays. No model tree, image or simulator in the optimizer.
    import jax
    import jax.numpy as j
    import optax

    require(
        x.shape == (len(y), 2, DIM)
        and y.shape == (len(x), 2, 2)
        and valid.shape == (len(x),)
        and valid.dtype == bool
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "bad training set",
    )
    require(valid.any() and (~valid).any(), "no split")
    xt, yt = x[~valid], y[~valid]
    norms, params = init(xt)
    initial = {k: v.copy() for k, v in params.items()}
    tx = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(learning_rate=0.001, weight_decay=0.001))
    opt = tx.init(params)

    def loss(p, b, t):
        z = apply(p, norms, b, j)
        sign = t[:, 0, 0] - t[:, 1, 0]
        margin = (z[:, 0, 0] - z[:, 1, 0]) * sign
        ranking = j.sum(jax.nn.softplus(1.0 - margin) * j.abs(sign)) / j.maximum(j.sum(j.abs(sign)), 1)
        return j.mean(optax.sigmoid_binary_cross_entropy(z, t)) + 0.2 * ranking

    @jax.jit
    def update(p, o, b, t):
        val, grad = jax.value_and_grad(loss)(p, b, t)
        u, o = tx.update(grad, o, p)
        return optax.apply_updates(p, u), o, val

    rng = np.random.default_rng(SEED)
    best = None
    history = []
    for i in range(1, steps + 1):
        ids = rng.integers(len(xt), size=BATCH)
        params, opt, val = update(params, opt, xt[ids], yt[ids])
        if i % 40 == 0 or i == steps or i == 1:
            host = jax.device_get(params)
            metrics = diagnostics(apply(host, norms, x[valid]), y[valid])
            require(np.isfinite(float(val)) and np.isfinite(metrics["bce"]), "divergence")
            history.append(dict(step=i, train_loss=float(val), **metrics))
            if best is None or metrics["bce"] < best["bce"]:
                best = history[-1]
                save(checkpoint, {**norms, **host})
            notify(i, metrics["both_decisions"])
    digest = file_hash(checkpoint)
    reloaded = load(checkpoint, digest)
    require(all(not np.array_equal(initial[k], reloaded[k]) for k in initial), "no update")
    require(
        diagnostics(apply(reloaded, reloaded, x[valid]), y[valid])
        == {k: v for k, v in best.items() if k not in ("step", "train_loss")},
        "reload mismatch",
    )
    return {
        "steps": steps,
        "parameters": sum(a.size for a in initial.values()),
        "learned_keys": sorted(initial),
        "train_pairs": len(xt),
        "validation_pairs": int(valid.sum()),
        "best": best,
        "history": history,
        "head_sha": digest,
    }
