"""Reuse partial-1000 features and action sampling. No changes to joint_core or AUTO."""

from __future__ import annotations

import actor
import heads
import jax
import jax.numpy as j
import network
import numpy as np
import policy_bridge as bridge
from flax import nnx
from protocol import require


def slots(w, enc):
    # Same hard count and pooling as joint_core.read() at inference.
    count = enc["count_logits"].argmax(-1) + 1
    seg = enc["weights"][j.arange(len(count)), count - 1]
    pool = j.einsum("btk,bth->bkh", seg, enc["frames"]) / j.maximum(seg.sum(1)[..., None], 1.0e-6)
    return j.tanh(pool + w["ordinal"]), count


def extractors(graph):
    @jax.jit
    def video(p, rgb):
        m = nnx.merge(graph, p)
        w = bridge.weights(m)
        _, _, enc = bridge.demo(m, w, rgb, j.ones(rgb.shape[:1], bool))
        return slots(w, enc)

    @jax.jit
    def cached(p, enc):
        return slots(bridge.weights(nnx.merge(graph, p)), enc)

    @jax.jit
    def current(p, fields):
        m = nnx.merge(graph, p)
        obs = network.as_observation(fields)
        images = m._current_images(None, obs, train=False)
        tok, mask, _ = m.embed_current(obs, images)
        n = tok.shape[1] - obs.tokens.shape[1]
        pooled = j.sum(tok[:, :n].astype(j.float32) * mask[:, :n, None], axis=1)
        pooled = pooled / j.maximum(1, mask[:, :n].sum(1, keepdims=True))
        state = obs.state[:, :8].astype(j.float32)
        return j.tanh(j.concatenate((pooled, state), 1) @ bridge.weights(m)["query"]), state

    return video, cached, current


class Policy(actor.FrozenPolicy):
    def __init__(self, path, head=None):
        graph, state = network.load_policy("partial", path)
        self.params = jax.tree.map(lambda a: j.asarray(a, dtype=j.bfloat16), state)
        self.transform = network.transform()
        self.prepare, self.step = actor.build(graph)
        self.video_features, self.cached, self.current = extractors(graph)
        self.head = head
        self.enabled = False
        self.inputs_checked = self.calls = self.overrides = 0
        self.count = 0

    def observation(self, top, wrist, state):
        fields = self.transform.current(top, wrist, state, "")
        q, x = self.current(self.params, jax.tree.map(lambda a: j.asarray(a)[None], fields))
        return np.asarray(q[0], np.float32), np.asarray(x[0], np.float32)

    def encode(self, rgb):
        require(rgb.shape == (16, 224, 224, 3) and rgb.dtype == np.uint8, "RGB only")
        s, n = self.video_features(self.params, j.asarray(rgb[None]))
        return np.asarray(s[0], np.float32), int(n[0])

    def set_demo(self, rgb, present):
        super().set_demo(rgb, present)
        if self.enabled:
            require(present and self.head is not None, "missing head or clip")
            s, n = self.cached(self.params, self.cache[2])
            self.selected = np.asarray(s[0], np.float32)
            self.count = int(n[0])

    def query(self, top, wrist, state, hist, req, noise, disable=False):
        actions, info = super().query(top, wrist, state, hist, req, noise, disable)
        if self.enabled and req >= 0 and bool(info["request_valid"][0]):
            require(
                not disable
                and not hist[-1].any()
                and req < self.count
                and self.count == int(info["count"][0]),
                "manual only",
            )
            q, x = self.observation(top, wrist, state)
            f = heads.inputs(q, self.selected[req], x)
            z = heads.apply(self.head, self.head, f[None])
            require(z.shape == (1, 2) and np.isfinite(z).all(), "bad logits")
            info = dict(info, status_logits=z, original_status_logits=info["status_logits"])
            self.overrides += 1
        return actions, info


def train_indices():
    from protocol import DEV, HELD, key_of, pairs

    items = [
        r
        for r in pairs()
        if r["split"] == "train"
        and r["suite"] in ("libero_object", "libero_spatial")
        and key_of(r) not in HELD
        and key_of(r) not in DEV
    ]
    items.sort(key=lambda x: (key_of(x), x["target_episode"]))
    return items


VALIDATION = {"object02", "spatial07"}


def frames(stages, length):
    """Target trajectory closure/reopening proxies, never support actions or states."""
    mid, end = stages[0]["frame_end"], stages[1]["frame_end"]
    require(0 < mid < end <= length, "boundaries")
    return [
        (t, 0 if t < mid else 1 if t < end else 2)
        for t in sorted(
            set(
                [0, mid // 2, max(0, mid - 5), mid, min(mid + 4, end - 1), (mid + end) // 2, end - 1]
                + ([min(length - 1, end + 2)] if end < length else [])
            )
        )
    ]


def extract(model, rank, n, folder, emit):
    from batches import clip, mmap, robot_path, robot_stages
    from protocol import atomic, key_of

    data = train_indices()[rank::n]
    xf = []
    yf = []
    dev = []
    keys = []
    counts = {"missing_stage": 0, "missing_slot": 0, "used_clips": 0}
    for i, r in enumerate(data):
        key = key_of(r)
        labels = robot_stages(r["target_key"], "in" if key.startswith("object") else "on")
        if not labels:
            counts["missing_stage"] += 1
            continue
        td = robot_path(r["target_key"])
        top, wrist, state = (mmap(td, k) for k in ("top_image", "wrist_image", "state"))
        require(len(top) == len(wrist) == len(state) == int(r["target_length"]), "unaligned target")
        samples = [
            (model.observation(top[t], wrist[t], state[t]), phase) for t, phase in frames(labels, len(state))
        ]
        for source in ("human", "robot"):
            support = r[source + "_key"]
            require(support != r["target_key"], "self demonstration")
            s, count = model.encode(clip(support)[0])
            if count != 2:
                counts["missing_slot"] += 1
                continue
            counts["used_clips"] += 1
            for (q, x), phase in samples:
                xf.append(np.stack([heads.inputs(q, s[k], x) for k in range(2)]))
                yf.append(heads.targets(phase))
                dev.append(key in VALIDATION)
                keys.append(key)
        emit(i + 1, len(xf), 0)
    require(len(xf) > 0, "no usable training records")
    heads.save(
        folder / "cache.npz",
        {"x": np.stack(xf), "y": np.stack(yf), "dev": np.array(dev), "keys": np.array(keys)},
    )
    atomic(folder / "extracted.json", dict(rank=rank, candidates=len(data), pairs=len(xf), **counts))
