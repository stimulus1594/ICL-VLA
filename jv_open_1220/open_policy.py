"""The RGB query never receives a category list, object ID, region mask or simulator coordinates."""

from __future__ import annotations

import heads
import jax
import numpy as np
import phase4
import visual_match
from ground_agent import window
from protocol import array_hash, require
from transfer_policy import TransferPolicy


class Policy(TransferPolicy):
    def configure(self):
        self.lookup = jax.jit(visual_match.predict)
        self.open_params = None
        self.four = None
        self.variant("previous")

    def install_new(self, four, match):
        require(four["w1"].shape == (87, 96) and four["out"].shape == (48, 4), "four state release")
        require(match["q"].shape == (3456, 96) and match["k"].shape == (1152, 96), "matching release")
        self.open_params = match
        self.four = four

    def variant(self, name):
        require(name in ("previous", "phase", "match", "both"), "variant")
        self.select("combined")
        self.open_on = name in ("match", "both")
        self.four_on = name in ("phase", "both")
        require(
            (not self.open_on or self.open_params is not None)
            and (not self.four_on or self.four is not None),
            "missing fitted module",
        )

    def set_demo(self, rgb, present):
        super().set_demo(rgb, present)
        self.op_history = []
        self.op_time = None
        self.rejects = 0

    def identify(self, top, req, info):
        if not self.open_on:
            super().identify(top, req, info)
            return
        lo, hi = window(info, req)
        sha = array_hash(self.video)
        if sha not in self.cache_rgb:
            if len(self.cache_rgb) >= 8:
                self.cache_rgb.clear()
            self.cache_rgb[sha] = self.vision(self.video)
        v = visual_match.descriptor(self.cache_rgb[sha], self.video, lo, hi)
        grid = visual_match.grid_features(self.vision(top[None])[0])
        params = self.open_params
        score, uv, xyz, _ = self.lookup(params, params, v[None, None], grid[None])
        self.target = xyz[0, 0]
        self.debug = {
            "span": [lo, hi],
            "uv": np.asarray(uv[0, 0]).tolist(),
            "predicted_xyz": np.asarray(self.target).tolist(),
            "peak_patch": int(np.argmax(np.asarray(score[0, 0]))),
            "command_count": 0,
        }
        require(np.isfinite(self.debug["predicted_xyz"]).all(), "nonfinite match")

    def decision(self, state, wrist):
        require(self.four_on and self.target is not None, "four state decision")
        if self.op_time != self.elapsed:
            self.op_time = self.elapsed
            x = phase4.signals(state, self.op_history, wrist)
            f = phase4.vector(x, self.target)
            self.op_probs = phase4.softmax(heads.apply(self.four, self.four, f[None]))[0]
            self.op_state, self.rejects = phase4.decide(
                self.op_probs, bool(self.op_history), float(x[-1]), self.rejects
            )
            self.op_history.append(state.copy())
        return self.op_state, self.op_probs
