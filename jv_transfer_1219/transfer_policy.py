"""Integrate independently fitted status and demo projection layers. No oracle inputs."""

from __future__ import annotations

import heads
import numpy as np
import on_policy
from ground_agent import GroundPolicy
from protocol import require


class TransferPolicy(GroundPolicy):
    def install(self, gate, align):
        p, n = self.adapter
        require(
            set(align) == {"demo_w", "demo_b"} and all(align[k].shape == p[k].shape for k in align),
            "projection keys",
        )
        require(
            set(gate) == {"w1", "w2", "out", "b1", "b2", "bias", "mean", "scale"}
            and gate["out"].shape[1] == 2
            and (gate["scale"] > 0).all(),
            "status keys",
        )
        self.original = self.adapter
        self.aligned = ({**p, **align}, n)
        self.new_gate = gate

    def select(self, variant):
        require(variant in ("baseline", "aligned", "gate", "combined"), "variant")
        self.using_gate = variant in ("gate", "combined")
        if variant != "baseline" or hasattr(self, "original"):
            self.adapter = self.aligned if variant in ("combined", "aligned") else self.original
        self.use_adapter = True

    def set_demo(self, rgb, present):
        super().set_demo(rgb, present)
        self.recent = []
        self.last_tick = -1

    def query(self, top, wrist, state, hist, req, noise, disable=False):
        cmd, info = super().query(top, wrist, state, hist, req, noise, disable)
        if self.using_gate and req >= 0 and bool(info["request_valid"][0]):
            require(self.enabled and self.target is not None, "manual gating")
            if self.elapsed != self.last_tick:
                self.last_tick = self.elapsed
                self.buffer = on_policy.observations(state, self.recent, wrist)
                self.recent.append(state.copy())
            feat = on_policy.feature(self.buffer, self.target)
            z = heads.apply(self.new_gate, self.new_gate, feat[None])
            require(z.shape == (1, 2) and np.isfinite(z).all(), "bad logits")
            info = dict(info, status_logits=z)
        return cmd, info
