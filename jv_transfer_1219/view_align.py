"""Category-level alignment. Views do not need frame or episode correspondence."""

from __future__ import annotations

import heads
import numpy as np
import object_plan as p
import splits
from protocol import OUT, array_hash, require

STEPS = 800


def bank(actor, a, b):
    import ground_model as gm

    clips = p.clips(a, b)
    rows = {}
    for video, frames in clips.items():
        actor.set_demo(frames, True)
        enc = actor.cache[2]
        count = int(np.argmax(np.asarray(enc["count_logits"][0]))) + 1
        start = np.asarray(enc["start"][0, count - 1])
        end = np.asarray(enc["end"][0, count - 1])
        tokens = actor.vision(frames)
        requests = (1, 2) if video in ("AB", "BA") else (-1, 1)
        for q in requests:
            code = video + str(q) if video in ("AB", "BA") else video
            label = int(p.expected(code) == p.TARGETS["B"])
            valid = q <= count
            lo, hi = (0.0, 1.0) if q < 0 or not valid else np.clip([start[q - 1], end[q - 1]], 0, 1)
            rows[video, q] = (gm.region(tokens, frames, lo, hi), label, valid)
    return rows


def extract(actor, rank, local, emit):
    parts = splits.support()[1]
    for i, idx in enumerate(parts["train"] + parts["val"]):
        if i % 8 != rank:
            continue
        part = "train" if idx in parts["train"] else "val"
        # Pair by class and request format only. Rotate robot clip ranks within the partition.
        seq = parts[part]
        other = seq[(seq.index(idx) + 1) % len(seq)]
        out = local / f"views{i:02d}.npz"
        if not out.exists():
            frames = [splits.rgb_pair(src, k, part=part) for src, k in zip(splits.SOURCES, (idx, other))]
            h, r = [bank(actor, *views) for views in frames]
            keys = [k for k in h if h[k][2] and r[k][2]]
            require(keys and all(h[k][1] == r[k][1] for k in keys), "unaligned labels")
            hashes = np.array([array_hash(x) for group in frames for x in group])
            heads.save(
                out,
                {
                    "x": np.stack([[h[k][0], r[k][0]] for k in keys]),
                    "y": np.array([h[k][1] for k in keys], np.int32),
                    "hashes": hashes,
                    "hold": np.full(len(keys), part == "val"),
                    "ranks": np.array([idx, other]),
                },
            )
        with np.load(out, allow_pickle=False) as data:
            emit(1, 1, len(data["y"]))


def dataset():
    parts = splits.support()[1]
    batches = []
    hashes = {"train": set(), "val": set()}
    for i, idx in enumerate(parts["train"] + parts["val"]):
        part = "train" if idx in parts["train"] else "val"
        with np.load(OUT / f"slot{i % 8}" / f"views{i:02d}.npz", allow_pickle=False) as d:
            require(
                d["ranks"][0] == idx
                and all(int(k) in parts[part] for k in d["ranks"])
                and (d["hold"] == (part == "val")).all(),
                "split",
            )
            hashes[part].update(d["hashes"].tolist())
            batches.append({k: d[k] for k in ("x", "y", "hold")})
    require(not hashes["train"] & hashes["val"], "shared clips")
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}, {
        "supports": {k: sorted(v) for k, v in hashes.items()},
        "ranks": parts,
    }


def train(data, original, notify, steps=STEPS):
    import jax
    import jax.numpy as j
    import optax

    p, n = original
    x = np.clip((data["x"] - n["mean"]) / n["std"], -5.0, 5.0).astype(np.float32)
    y = data["y"]
    valid = data["hold"]
    require(
        x.shape[:2] == (len(y), 2) and all(set(y[k].tolist()) == {0, 1} for k in (valid, ~valid)),
        "invalid pairs",
    )
    initial = {k: j.asarray(p[k]) for k in ("demo_w", "demo_b")}
    w = initial
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(0.00018, weight_decay=0.001))
    opt = tx.init(w)

    def loss(w, x, y):
        z = j.tanh(x @ w["demo_w"] + w["demo_b"])
        logits = z @ p["class_w"]
        ce = optax.softmax_cross_entropy_with_integer_labels(
            logits, j.broadcast_to(y[:, None], logits.shape[:2])
        ).mean()
        z_unit = z / j.maximum(j.linalg.norm(z, axis=-1, keepdims=True), 1.0e-6)
        sim = z_unit[:, 0] @ z_unit[:, 1].T / 0.12
        positive = y[:, None] == y[None, :]

        def nce(a):
            return j.mean(
                jax.scipy.special.logsumexp(a, 1)
                - jax.scipy.special.logsumexp(j.where(positive, a, -1.0e4), 1)
            )

        cross = 0.5 * (nce(sim) + nce(sim.T))
        # Keep features close to the frozen robot representation when it classified correctly.
        old = j.tanh(x[:, 1] @ initial["demo_w"] + initial["demo_b"])
        ok = j.argmax(old @ p["class_w"], axis=-1) == y
        anchor = j.mean(j.square(z[:, 1] - old) * ok[:, None])
        right = j.argmax(logits, -1) == y[:, None]
        return ce + 0.5 * cross + 0.25 * anchor, {
            "human": j.mean(right[:, 0]),
            "robot": j.mean(right[:, 1]),
            "both": j.mean(right.all(-1)),
            "ce": ce,
            "contrastive": cross,
        }

    @jax.jit
    def step(w, opt, x, y):
        (_, _v), grad = jax.value_and_grad(loss, has_aux=True)(w, x, y)
        upd, opt = tx.update(grad, opt, w)
        return optax.apply_updates(w, upd), opt

    validate = jax.jit(loss)
    rng = np.random.default_rng(121924)
    history = []
    saved = None
    best = None
    pool = [np.flatnonzero((y == i) & ~valid) for i in (0, 1)]
    for i in range(steps + 1):
        if i:
            ids = np.concatenate([rng.choice(c, 24) for c in pool])
            w, opt = step(w, opt, x[ids], y[ids])
        if i % 25 == 0 or i == steps:
            val, z = validate(w, x[valid], y[valid])
            stats = dict(step=i, loss=float(val), **{k: float(v) for k, v in z.items()})
            require(np.isfinite(list(stats.values())).all(), "nonfinite alignment")
            history.append(stats)
            if i and (best is None or stats["loss"] < best["loss"]):
                best = stats
                saved = jax.device_get(w)
            notify(i, stats)
    return saved, {
        "best": best,
        "history": history,
        "steps": steps,
        "train_pairs": int((~valid).sum()),
        "val_pairs": int(valid.sum()),
    }
