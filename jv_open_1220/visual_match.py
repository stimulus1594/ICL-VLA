"""Class-agnostic matching between moving video regions and the current image grid."""

from __future__ import annotations

import jax
import jax.numpy as j
import numpy as np
import optax
from protocol import require

STEPS = 1600
SEED = 122020


def grid_features(z):
    require(z.ndim == 3 and z.shape[0] == z.shape[1] and np.isfinite(z).all(), "bad image grid")
    return z.reshape(-1, z.shape[-1]).astype(np.float32)


def descriptor(z, frames, lo, hi):
    """Represent appearance and change without the absolute demo patch index."""
    require(
        frames.shape == (16, 224, 224, 3)
        and frames.dtype == np.uint8
        and 0 <= lo < hi <= 1
        and z.shape[:3] == (16, 16, 16),
        "video input",
    )
    ids = np.rint(np.linspace(lo, hi, 8) * 15).astype(int)
    y = z[ids].astype(np.float32).reshape(8, 256, -1)
    pixels = frames[ids].astype(np.float32)
    motion = np.abs(pixels - pixels[:1]).reshape(8, 16, 14, 16, 14, 3).mean((2, 4, 5)).reshape(8, 256)
    weight = 0.5 * motion[-3:].mean(0) + 0.5 * motion.mean(0)
    top = np.argsort(-weight, kind="stable")[:16]
    ref = y[:2, top].mean(0)
    end = y[-3:, top].mean(0)
    return np.concatenate([ref, end, end - ref], -1)


def geometry(u, z, xp):
    a, b, c = (u[..., 0] - 0.5) * 4, (u[..., 1] - 0.5) * 4, (z - 0.05) * 12
    return xp.stack([xp.ones_like(a), a, b, c, a * b, a * a, b * b, a * c, b * c], -1)


def init(train):
    rng = np.random.default_rng(SEED)
    d = train["scene"].shape[-1]

    def matrix(i, k, scale=1.0):
        return (rng.normal(size=(i, k)) * scale / np.sqrt(i)).astype(np.float32)

    p = {
        "q": matrix(3 * d, 96),
        "k": matrix(d, 96),
        "select": matrix(96, 1, 0.2),
        "height": matrix(96, 1, 0.2),
    }
    g = geometry(train["uv"], train["xyz"][..., 2], np).reshape(-1, 9).astype(float)
    xy = train["xyz"][..., :2].reshape(-1, 2)
    calibration = np.linalg.solve(g.T @ g + 1.0e-5 * np.eye(g.shape[-1]), g.T @ xy)

    # Bound the scale of low-variance channels. No validation or evaluation pixels enter these stats.
    def stats(a):
        a = a.reshape(-1, a.shape[-1])
        return a.mean(0), a.std(0).clip(0.03)

    qm, qs = stats(train["demo"])
    km, ks = stats(train["scene"])
    return p, {"qm": qm, "qs": qs, "km": km, "ks": ks, "calibration": calibration.astype(np.float32)}


def unit(z):
    return z * jax.lax.rsqrt(j.sum(z * z, axis=-1, keepdims=True) + 1.0e-6)


def anchors(n):
    s = int(n**0.5)
    require(s * s == n, "non-square feature grid")
    a = (j.arange(s) + 0.5) / s
    yy, xx = j.meshgrid(a, a, indexing="ij")
    return j.stack([xx.ravel(), yy.ravel()], axis=-1)


def predict(p, n, demo, scene):
    # demo [B,R,K,3C], scene [B,P,C]. A request is a set of candidate patches, never a category.
    x = j.clip((demo - n["qm"]) / n["qs"], -5.0, 5.0)
    y = j.clip((scene - n["km"]) / n["ks"], -5.0, 5.0)
    q = j.tanh(x @ p["q"])
    keys = j.tanh(y @ p["k"])
    weights = jax.nn.softmax((q @ p["select"])[..., 0], -1)
    pooled = unit(j.sum(weights[..., None] * q, axis=-2))
    logit = 14 * j.einsum("brc,bpc->brp", pooled, unit(keys))
    # Unsupervised matching in the original backbone space limits dependence on training identities.
    ref = unit(demo[..., : scene.shape[-1]] - n["km"])
    sim = j.einsum("brkc,bpc->brkp", ref, unit(scene - n["km"]))
    logit += jax.scipy.special.logsumexp(5 * sim + j.log(weights[..., None] + 1.0e-6), axis=-2)
    heat = jax.nn.softmax(logit, axis=-1)
    uv = heat @ anchors(scene.shape[1])
    z = (heat @ (jax.nn.sigmoid(keys @ p["height"]) * 0.15))[..., 0]
    xy = geometry(uv, z, j) @ n["calibration"]
    return logit, uv, j.concatenate((xy, z[..., None]), -1), pooled


def loss(p, n, d):
    b, domains, goals, k, width = d["demo"].shape
    q = d["demo"].reshape(b, domains * goals, k, width)
    logits, _uv, xyz, vec = predict(p, n, q, d["scene"])
    coords = anchors(d["scene"].shape[1])
    dist = (d["uv"][:, :, None] - coords) * j.sqrt(float(len(coords)))
    target = jax.nn.softmax(-j.sum(dist**2, -1) / (2 * 0.57**2), axis=-1)
    prob = jax.nn.log_softmax(logits.reshape(b, domains, goals, -1), -1)
    loc = -j.mean(j.sum(target[:, None] * prob, -1))
    # Directly discriminate same-scene distractors, not merely the two previously trained targets.
    score = j.einsum("bvrp,bip->bvri", prob, target)
    truth = j.arange(goals)[None, None, :]
    match = -j.mean(j.take_along_axis(jax.nn.log_softmax(score, -1), truth[..., None], axis=-1))
    vectors = vec.reshape(b, domains, goals, -1)
    pair = 10 * j.einsum("bic,bjc->bij", vectors[:, 0], vectors[:, 1])
    align = -0.5 * sum(
        j.mean(j.diagonal(jax.nn.log_softmax(m, -1), axis1=-2, axis2=-1))
        for m in (pair, j.swapaxes(pair, -1, -2))
    )
    diff = xyz.reshape(b, domains, goals, 3) - d["xyz"][:, None]
    err = j.linalg.norm(diff, axis=-1)
    pos = j.mean(j.square(diff * j.array([15.0, 15.0, 35.0])))
    acc = j.argmax(score, -1) == truth
    objective = loc + 0.35 * match + 0.25 * align + 0.6 * pos
    return objective, {
        "loss": objective,
        "patch": loc,
        "contrast": align,
        "human_top1": acc[:, 0].mean(),
        "robot_top1": acc[:, 1].mean(),
        "human_cm": 100 * err[:, 0].mean(),
        "robot_cm": 100 * err[:, 1].mean(),
    }


def train(data, notify, steps=STEPS):
    mask = data["validation"]
    train = {k: v[~mask] for k, v in data.items() if k != "validation"}
    val = {k: v[mask] for k, v in data.items() if k != "validation"}
    require(len(train["xyz"]) and len(val["xyz"]), "empty split")
    p, n = init(train)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(0.00055, weight_decay=0.001))
    st = opt.init(p)

    @jax.jit
    def step(p, st, data, idx):
        batch = jax.tree.map(lambda x: x[idx], data)
        (l, _), grads = jax.value_and_grad(loss, has_aux=True)(p, n, batch)
        d, st = opt.update(grads, st, p)
        return optax.apply_updates(p, d), st, l

    validate = jax.jit(lambda p, b: loss(p, n, b)[1])
    tr = jax.tree.map(j.asarray, train)
    va = jax.tree.map(j.asarray, val)
    rng = np.random.default_rng(SEED)
    best = None
    history = []
    saved = None
    for i in range(1, steps + 1):
        idx = rng.integers(len(train["scene"]), size=12)
        p, st, l = step(p, st, tr, j.asarray(idx))
        if i % 50 == 0 or i in (1, steps):
            z = {k: float(v) for k, v in validate(p, va).items()}
            require(np.isfinite(list(z.values())).all() and np.isfinite(float(l)), "match divergence")
            history.append(dict(step=i, train=float(l), **z))
            if best is None or z["loss"] < best["loss"]:
                saved = jax.device_get(p)
                best = history[-1]
            notify(i, z)
    return {**saved, **n}, {
        "best": best,
        "steps": steps,
        "history": history,
        "train_scenes": len(train["scene"]),
        "val_scenes": len(val["scene"]),
        "trainable": sum(x.size for x in p.values()),
    }
