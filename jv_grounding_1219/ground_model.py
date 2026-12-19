"""Trainable two-category grounding and residual action layers on frozen SigLIP features."""

from __future__ import annotations

import jax
import jax.numpy as j
import numpy as np
from protocol import require

NSTEP = 25
SEED = 191225
OPT_STEPS = 1400


def features(graph):
    from flax import nnx

    @jax.jit
    def tokens(p, rgb):
        m = nnx.merge(graph, p)
        _, extra = m.PaliGemma.img(rgb.astype(j.float32) / 127.5 - 1.0, train=False)
        z = extra["pre_logits_2d"].astype(j.float32)
        return jax.lax.stop_gradient(z * jax.lax.rsqrt(j.mean(z**2, axis=-1, keepdims=True) + 1e-6))

    return tokens


def region(encoded, frames, start=0.0, end=1.0):
    """Motion-weighted video evidence. Boundaries at test time come only from predicted slots."""
    require(
        frames.shape == (16, 224, 224, 3) and frames.dtype == np.uint8 and encoded.shape[0] == 16, "RGB only"
    )
    h, w = encoded.shape[1:3]
    require(h == w and 224 % h == 0 and np.isfinite(start) and start < end, "bad segment")
    idx = np.clip(np.rint(np.linspace(start, end, 8) * 15).astype(int), 0, 15)
    y = encoded[idx].astype(np.float32)
    delta = np.abs(frames[idx].astype(np.float32) - frames[idx[0]].astype(np.float32))
    motion = delta.reshape(8, h, 224 // h, w, 224 // w, 3).mean((2, 4, 5))
    motion = (motion + 1) ** 2
    motion /= motion.sum((1, 2), keepdims=True)
    a = (motion[..., None] * y).sum((1, 2))
    diff = ((y - y[:1]) * motion[..., None]).sum((1, 2))
    return np.concatenate([a[2:].mean(0), diff[-3:].mean(0), y.mean((0, 1, 2))]).astype(np.float32)


def basis(uv, xp):
    u, v = uv[..., 0] * 3 - 1.5, uv[..., 1] * 3 - 1.5
    return xp.stack([xp.ones_like(u), u, v, u * v, u * u, v * v], -1)


def normalization(d):
    # Only training split. UV->workspace inverse calibration is fitted, never supplied at test.
    x = d["demo"].reshape(-1, d["demo"].shape[-1]).astype(np.float32)
    scene = d["scene"].astype(np.float32)
    coefs = []
    require(np.all(d["label"].sum(1) == 1) and np.all(d["label"].sum(2) == 1), "both classes required")
    for k in (0, 1):
        take = d["label"][:, :, k] == 1
        xx = basis(d["uv"][take], np).astype(np.float64)
        y = d["xyz"][take]
        coefs.append(np.linalg.solve(xx.T @ xx + 1.0e-5 * np.eye(xx.shape[1]), xx.T @ y))
    return {
        "calibration": np.array(coefs, np.float32),
        "mean": x.mean(0),
        "std": x.std(0).clip(0.005),
        "image_mean": scene.mean((0, 1)),
        "image_std": scene.std((0, 1)).clip(0.01),
    }


def initialize(d):
    rng = np.random.default_rng(SEED)

    def w(i, k, scale=1.0):
        return (rng.normal(size=(i, k)) * (scale / np.sqrt(i))).astype(np.float32)

    return {
        "demo_w": w(d["demo"].shape[-1], 64),
        "demo_b": np.zeros(64, np.float32),
        "class_w": w(64, 2),
        "scene_w": w(d["scene"].shape[-1], 64),
        "scene_b": np.zeros(64, np.float32),
        "keys": w(64, 32),
        "prototypes": w(32, 2),
        "context": w(64, 32, 0.05),
        "act_w": w(3 + 3 + 8 + 10 + 7, 128, 1.3),
        "act_b": np.zeros(128, np.float32),
        "hidden": w(128, 128, 1.3),
        "hidden_b": np.zeros(128, np.float32),
        "chunk": w(128, 35, 0.1),
        "bias": np.zeros(35, np.float32),
        "mixing": np.full(7, -2.5, np.float32),
    }


def grid(n):
    k = int(np.sqrt(n))
    require(k * k == n, "square feature grid")
    v, u = j.meshgrid((j.arange(k) + 0.5) / k, (j.arange(k) + 0.5) / k, indexing="ij")
    return j.stack((u.flatten(), v.flatten()), 1)


def ground(p, norm, demo, scene):
    # [batch,requests,features], [batch,patches,features]
    x = j.clip((demo - norm["mean"]) / norm["std"], -5.0, 5.0)
    q = j.tanh(x @ p["demo_w"] + p["demo_b"])
    cls = q @ p["class_w"]
    prob = jax.nn.softmax(cls, axis=-1)
    # Attend over all patches. No candidate list, object masks, or poses are policy inputs.
    z = j.clip((scene - norm["image_mean"]) / norm["image_std"], -5.0, 5.0)
    keys = jax.nn.gelu(z @ p["scene_w"] + p["scene_b"]) @ p["keys"]
    query = prob @ p["prototypes"].T + 0.15 * j.tanh(q @ p["context"])
    logits = j.einsum("bpc,brc->brp", keys, query)
    heat = jax.nn.softmax(logits, axis=-1)
    uv = heat @ grid(scene.shape[1])
    xyz = j.einsum("brk,kij,bri->brj", prob, norm["calibration"], basis(uv, j))
    return cls, logits, uv, xyz


def command(p, xyz, state, t, base):
    # Predict a learned correction to the frozen 5 x 7 proposal. No scripted commands here.
    rel = xyz - state[..., :3]
    phase = (t.astype(j.float32) + 0.5) / NSTEP
    a = j.arange(1, 6) * j.pi * phase[..., None]
    enc = j.concatenate([j.sin(a), j.cos(a)], -1)
    features = j.concatenate(
        [
            rel * 9,
            xyz * 4,
            state * j.asarray([3, 3, 3, 0.2, 0.2, 0.2, 12, 12]),
            enc,
            j.mean(base, axis=-2) * 0.15,
        ],
        -1,
    )
    h = jax.nn.silu(features @ p["act_w"] + p["act_b"])
    h = jax.nn.silu(h @ p["hidden"] + p["hidden_b"])
    learned = (h @ p["chunk"] + p["bias"]).reshape(base.shape)
    # Residual mixture, identical for both target identities and both video domains.
    return j.clip(learned + jax.nn.sigmoid(p["mixing"]) * base, -1.0, 1.0)


def losses(p, norm, d):
    cls, logits, _uv, xyz = ground(p, norm, d["demo"], d["scene"])
    y = d["label"]
    ids = -j.mean(j.sum(jax.nn.log_softmax(cls, -1) * y, -1))
    coords = grid(d["scene"].shape[1])
    delta = (coords - d["uv"][:, :, None, :]) * j.sqrt(float(len(coords)))
    ref = jax.nn.softmax(-j.sum(delta**2, -1) / (2 * 0.53**2), -1)
    match = -j.mean(j.sum(jax.nn.log_softmax(logits, -1) * ref, -1))
    loc = j.mean(((xyz - d["xyz"]) * 18) ** 2)
    t = j.broadcast_to(j.arange(NSTEP), d["state"].shape[:-1])
    goals = j.broadcast_to(xyz[:, :, None, :], d["state"].shape[:-1] + (3,))
    actions = command(p, goals, d["state"], t, d["base"])
    err = actions - d["cmd"]
    bc = j.mean(j.square(err) * j.array([3, 3, 3, 1, 1, 1, 1]))
    # Only t=0 has exactly matched robot and camera states across teacher rollouts.
    actual = d["cmd"][:, :, 0, :, :3]
    first = actions[:, :, 0, :, :3]
    signed = j.mean(((first[:, 0] - first[:, 1]) - (actual[:, 0] - actual[:, 1])) ** 2)
    pos = j.mean((first - actual) ** 2, (-2, -1))
    neg = j.mean((first - actual[:, ::-1]) ** 2, (-2, -1))
    hinge = j.mean(jax.nn.relu(0.035 + pos - neg))
    cf = signed + hinge
    objective = ids + match + 0.6 * loc + 6.0 * bc + 2.0 * cf
    stats = {
        "loss": objective,
        "id_loss": ids,
        "patch_loss": match,
        "bc": bc,
        "contrast": cf,
        "id_acc": j.mean(j.argmax(cls, -1) == j.argmax(y, -1)),
        "distance_cm": 100 * j.mean(j.linalg.norm(xyz - d["xyz"], axis=-1)),
        "target_closer": j.mean(
            j.linalg.norm(xyz - d["xyz"], axis=-1) < j.linalg.norm(xyz - d["xyz"][:, ::-1], axis=-1)
        ),
        "first_preference": j.mean(pos < neg),
        "action_mae": j.mean(j.abs(err)),
    }
    return objective, stats


def train(data, notify, steps=OPT_STEPS):
    import optax

    tr = {k: v[~data["validation"]].astype(np.float32) for k, v in data.items() if k != "validation"}
    va = {k: v[data["validation"]].astype(np.float32) for k, v in data.items() if k != "validation"}
    require(len(tr["cmd"]) >= 16 and len(va["cmd"]) >= 4, "training coverage")
    require(np.array_equal(data["state"][:, 0, 0], data["state"][:, 1, 0]), "unpaired actions")
    p = initialize(tr)
    norm = normalization(tr)
    opt = optax.chain(optax.clip_by_global_norm(3.0), optax.adamw(0.001, weight_decay=0.001))
    o = opt.init(p)

    @jax.jit
    def step(p, o, batch):
        (_, metrics), grad = jax.value_and_grad(losses, has_aux=True)(p, norm, batch)
        upd, o = opt.update(grad, o, p)
        return optax.apply_updates(p, upd), o, metrics

    @jax.jit
    def validate(p, batch):
        return losses(p, norm, batch)[1]

    generator = np.random.default_rng(SEED)
    best = None
    history = []
    saved = None
    train_set = jax.tree.map(j.asarray, tr)
    val_set = jax.tree.map(j.asarray, va)

    @jax.jit
    def subset(data, indices):
        return jax.tree.map(lambda x: x[indices], data)

    for i in range(1, steps + 1):
        indices = generator.integers(len(tr["cmd"]), size=24)
        p, o, metrics = step(p, o, subset(train_set, j.asarray(indices)))
        if i == 1 or i % 50 == 0 or i == steps:
            stats = {k: float(v) for k, v in validate(p, val_set).items()}
            require(
                np.isfinite(list(stats.values())).all() and np.isfinite(float(metrics["loss"])), "diverged"
            )
            history.append(dict(step=i, train=float(metrics["loss"]), **stats))
            if best is None or stats["loss"] < best["loss"]:
                best = history[-1]
                saved = jax.device_get(p)
            notify(i, stats)
    return (
        saved,
        norm,
        {
            "best": best,
            "history": history,
            "train_scenes": len(tr["cmd"]),
            "validation_scenes": len(va["cmd"]),
            "trainable": sum(v.size for v in p.values()),
            "steps": steps,
        },
    )
