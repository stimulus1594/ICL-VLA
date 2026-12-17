"""Adapter from A's development single-tree checkpoint to the runtime API."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np


class JointCandidate:
    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        from contextflow import data as data_mod
        from contextflow.model import CFObservation
        self.data_mod, self.CFObservation = data_mod, CFObservation
        self.norm = data_mod.load_norm_stats(str(cfg.norm_stats_dir) + "/norm_stats.json")
        self.transform = data_mod.CFTransform(self.norm, cfg.model.max_token_len,
                                               cfg.model.action_dim, cfg.model.continuous_state)
        self.cache = None

    def set_demo(self, rgb):
        import policy_bridge
        if rgb is None:
            rgb = np.zeros((16, 224, 224, 3), dtype=np.uint8)
            present = jnp.zeros((1,), dtype=jnp.bool_)
        else:
            rgb = np.asarray(rgb, dtype=np.uint8)
            if rgb.shape != (16, 224, 224, 3):
                raise ValueError("support must be [16,224,224,3] RGB")
            present = jnp.ones((1,), dtype=jnp.bool_)
        self.cache = policy_bridge.prepare(self.model, jnp.asarray(rgb)[None], present)

    def act(self, top, wrist, state, request=None):
        import policy_bridge
        if self.cache is None:
            raise RuntimeError("set_demo must precede act")
        cur = self.transform.current(top, wrist, state, "")
        batch = {}
        for k, v in cur.items():
            if isinstance(v, dict):
                batch[k] = {kk: jnp.asarray(vv)[None] for kk, vv in v.items()}
            else:
                batch[k] = jnp.asarray(v)[None]
        obs = self.CFObservation.from_dict(batch)
        hist = (jnp.zeros((1, 24, 7), jnp.float32),
                jnp.zeros((1, 25, 8), jnp.float32),
                jnp.zeros((1, 24), jnp.bool_))
        req = jnp.asarray([-1 if request is None else int(request)], dtype=jnp.int32)
        actions, raw = policy_bridge.sample(self.model, jax.random.key(1222), obs,
                                            self.cache, hist, req, num_steps=3)
        actions = np.asarray(actions)[0, :, :7]
        actions = self.data_mod.quantile_unnormalize(actions, self.norm["actions"]).astype(np.float32)
        return actions, {"count": int(np.asarray(raw["count"])[0]), "status": None}

    def end_attempt(self, failed):
        return None


def load(bundle):
    bundle = Path(bundle).resolve()
    sys.path.insert(0, str(bundle))
    from joint_checkpoint import load_joint
    base = Path(os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")) / \
        "outputs/checkpoints/vid_a_robot/s42/19999"
    model, cfg = load_joint(base, bundle)
    return JointCandidate(model, cfg)
