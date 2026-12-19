"""The policy interface never receives a task ID, source tag, true slot bounds or a pose label."""

from __future__ import annotations

import actor
import ground_model as gm
import jax
import jax.numpy as j
import network
import numpy as np
import policy_head
import runtime
from protocol import array_hash, require


def window(info, req):
    if req < 0:
        return 0.0, 1.0
    span = np.asarray(info["spans"])[0, req]
    a, b = np.clip(span, 0.0, 1.0)
    require(b > a, "empty predicted slot")
    return float(a), float(b)


class GroundPolicy(policy_head.Policy):
    def __init__(self, folder, head, adapter=None):
        graph, state = network.load_policy("partial", folder)
        self.params = jax.tree.map(lambda a: j.asarray(a, dtype=j.bfloat16), state)
        self.transform = network.transform()
        self.prepare, self.step = actor.build(graph)
        self.video_features, self.cached, self.current = policy_head.extractors(graph)
        self.tokens = gm.features(graph)
        self.head = head
        self.enabled = False
        self.inputs_checked = self.calls = self.overrides = 0
        self.count = 0
        self.adapter = adapter
        self.use_adapter = False
        self.auto_mode = False
        self.predict = jax.jit(gm.ground)
        self.correct = jax.jit(gm.command)
        self.cache_rgb = {}

    def set_demo(self, rgb, present):
        super().set_demo(rgb, present)
        self.video = rgb
        self.target = None
        self.debug = None
        self.elapsed = 0

    def clock(self, t):
        require(t % 5 == 0 and 0 <= t < 5 * gm.NSTEP, "tick")
        self.elapsed = t // 5

    def vision(self, frames):
        require(frames.dtype == np.uint8 and frames.shape[1:] == (224, 224, 3), "RGB")
        z = np.asarray(self.tokens(self.params, j.asarray(frames)))
        require(z.shape == (len(frames), 16, 16, 1152) and np.isfinite(z).all(), "frozen visual grid")
        return z

    def identify(self, top, req, info):
        require(self.adapter is not None, "untrained adapter")
        params, norms = self.adapter
        lo, hi = window(info, req)
        sha = array_hash(self.video)
        if sha not in self.cache_rgb:
            if len(self.cache_rgb) >= 8:
                self.cache_rgb.clear()
            self.cache_rgb[sha] = self.vision(self.video)
        d = gm.region(self.cache_rgb[sha], self.video, lo, hi)
        s = self.vision(top[None]).reshape(1, 256, -1)
        pred, attn, uv, xyz = self.predict(params, norms, d[None, None], s)
        self.target = xyz[0, 0]
        self.debug = {
            "span": [lo, hi],
            "class_probs": np.asarray(jax.nn.softmax(pred[0, 0])).tolist(),
            "peak_patch": int(j.argmax(attn[0, 0])),
            "uv": np.asarray(uv[0, 0]).tolist(),
            "predicted_xyz": np.asarray(self.target).tolist(),
            "command_count": 0,
        }
        require(np.isfinite(self.debug["predicted_xyz"]).all(), "grounding error")

    def query(self, top, wrist, state, hist, req, noise, disable=False):
        base, info = super().query(top, wrist, state, hist, req, noise, disable)
        if not self.use_adapter or (req == -1 and not self.auto_mode) or not bool(info["request_valid"][0]):
            return base, info
        require(not hist[-1].any() and not disable, "unexpected history")
        if self.target is None:
            self.identify(top, req, info)
            self.debug["base_proposal"] = array_hash(base)
        cmd = np.asarray(
            self.correct(
                self.adapter[0], self.target, j.asarray(state), j.asarray(self.elapsed), j.asarray(base)
            )
        )
        require(cmd.shape == (5, 7) and np.isfinite(cmd).all(), "bad controls")
        self.debug["command_count"] += 1
        return cmd, info


def features(actor_model, target, support, seed):
    # Each demonstration is a physical pick from a DIFFERENT layout and initial state.
    require(not set(target["start"].ravel()).intersection(support["start"].ravel()), "self support")
    generator = np.random.default_rng(seed)
    records = []
    for flip in (0, 1):
        rgb = target["top"][flip, 0, 0]
        require(np.array_equal(rgb, target["top"][flip, 1, 0]), "unmatched RGB")
        scene = actor_model.vision(rgb[None]).reshape(256, -1)
        order = generator.permutation(2)
        # Request order is shuffled. The actor gets no class index.
        support_order = int(generator.integers(2))
        prepared = []
        commands = []
        for label in order:
            video = support["video"][support_order, label]
            prepared.append(gm.region(actor_model.vision(video), video))
            actor_model.set_demo(video, True)
            key = jax.random.key(seed + flip)
            proposals = []
            for t in range(gm.NSTEP):
                key, nk = jax.random.split(key)
                noise = jax.random.normal(nk, (1, 50, 32))
                chunk, _ = actor_model.query(
                    target["top"][flip, label, t],
                    target["wrist"][flip, label, t],
                    target["state"][flip, label, t],
                    runtime.history_inputs(),
                    0,
                    noise,
                )
                proposals.append(chunk)
            commands.append(np.stack(proposals))
        records.append(
            {
                "demo": np.stack(prepared),
                "scene": scene,
                "base": np.stack(commands),
                "state": target["state"][flip, order],
                "cmd": target["actions"][flip, order],
                "label": np.eye(2, dtype=np.float32)[order],
                "uv": target["uv"][flip, 0, order],
                "xyz": target["xyz"][flip, 0, order],
            }
        )
    return {k: np.stack([d[k] for d in records]) for k in records[0]}
