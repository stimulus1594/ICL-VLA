"""Inference only. One graph and one cold-loaded partial-1000 EMA for every condition."""

from __future__ import annotations

import jax
import jax.numpy as j
import network
import numpy as np
import policy_bridge as bridge
import runtime
from contextflow.data import quantile_unnormalize
from flax import nnx
from protocol import require

FIELDS = ("count", "spans", "verb_logits", "auto", "selected_weight", "request_valid", "status_logits")


def resolve(value, info):
    k = int(np.asarray(info["count"])[0])
    require(1 <= k <= 4, "invalid count")
    verbs = [runtime.NAMES[int(a.argmax())] for a in np.asarray(info["verb_logits"])[0, :k]]
    try:
        return runtime.resolve(value, verbs)
    except ValueError:
        return -2


def gate(req, info, streak):
    if req == -2:
        return "INVALID", 0
    if req == -1:
        return "AUTO", 0
    require(int(np.argmax(np.asarray(info["selected_weight"])[0])) == req, "request routing")
    u = np.asarray(info["status_logits"], dtype=float)[0]
    ready, done = 1 / (1 + np.exp(-np.clip(u, -50, 50)))
    return runtime.step_decision(
        req, bool(np.asarray(info["request_valid"])[0]), float(ready), float(done), streak
    )


def build(graph):
    def prepare(params, video, mask):
        m = nnx.merge(graph, params)
        return bridge.prepare(m, video, mask)

    def act(params, fields, cache, history, req, noise, disable):
        m = nnx.merge(graph, params)
        actions, result = bridge.sample(
            m,
            jax.random.key(0),
            network.as_observation(fields),
            cache,
            history,
            req,
            num_steps=10,
            noise=noise,
            disable_read=disable,
            disable_history=False,
        )
        return actions[:, :5, :7], {k: result[k] for k in FIELDS}

    return jax.jit(prepare), jax.jit(act, static_argnums=(6,))


class FrozenPolicy:
    def __init__(self, folder):
        graph, state = network.load_policy("partial", folder)
        self.params = jax.tree.map(lambda x: j.asarray(x, dtype=j.bfloat16), state)
        self.transform = network.transform()
        self.prepare, self.step = build(graph)
        self.calls = self.inputs_checked = 0

    def set_demo(self, video, present):
        require(video.dtype == np.uint8 and video.shape == (16, 224, 224, 3), "single RGB only")
        self.cache = self.prepare(self.params, j.asarray(video[None]), j.asarray([present]))

    def query(self, top, wrist, state, hist, req, noise, disable=False):
        self.calls += 1
        require(
            top.shape == wrist.shape == (224, 224, 3)
            and top.dtype == wrist.dtype == np.uint8
            and state.shape == (8,)
            and -1 <= req < 4
            and len(hist) == 3
            and [x.shape for x in hist] == [(24, 7), (25, 8), (24,)],
            "query interface",
        )
        obs = self.transform.current(top, wrist, state, "")
        require(
            set(obs) == {"image", "image_mask", "tokens", "token_mask", "state"}
            and set(obs["image"]) == {"base_0_rgb", "left_wrist_0_rgb"},
            "unexpected actor field",
        )
        self.inputs_checked += 1
        fields = jax.tree.map(lambda x: j.asarray(x)[None], obs)
        history = jax.tree.map(lambda x: j.asarray(x)[None], hist)
        actions, info = self.step(
            self.params, fields, self.cache, history, j.asarray([req], j.int32), noise, disable
        )
        a = np.asarray(actions[0], np.float32)
        c = quantile_unnormalize(a, self.transform.norm_stats["actions"]).astype(np.float32)
        info = jax.device_get(info)
        require(
            c.shape == (5, 7) and np.isfinite(c).all() and all(np.isfinite(v).all() for v in info.values()),
            "nonfinite inference",
        )
        return c, info
