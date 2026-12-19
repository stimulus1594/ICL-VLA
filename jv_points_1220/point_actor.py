"""Non-privileged candidate selection is driven by the requested RGB frames and the current top image."""

from __future__ import annotations

import correspond
import numpy as np
import point_net
import torch
from confirm_agent import Frozen
from protocol import array_hash, require

GAINS = {"phase": 1.0, "slower": 0.5, "faster": 1.5}
NORMAL = ("phase", "point", "raw", "simple", "slower", "faster")


def gain(chunk, k):
    require(k in GAINS.values(), "actuation")
    if k == 1.0:
        return chunk
    applied = np.array(chunk, copy=True)
    applied[:, 2] = np.where(chunk[:, 2] > 0, np.minimum(chunk[:, 2] * k, 1.0), chunk[:, 2])
    return applied


class Ensemble:
    def __init__(self, models):
        torch.set_num_threads(1)
        self.detectors = [point_net.Detector(models[f"detector{i}"]) for i in range(len(point_net.SEEDS))]
        self.readers = [correspond.Reader(models[f"reader{i}"]) for i in range(len(point_net.SEEDS))]
        self.cache = {}
        self.memory = {}
        for d in self.detectors:
            require(
                np.array_equal(d.coefs, self.detectors[0].coefs)
                or np.allclose(d.coefs, self.detectors[0].coefs, atol=1.0e-5),
                "calibration",
            )

    def locate(self, top, model):
        key = array_hash(top)
        if key not in self.cache:
            if len(self.cache) >= 6:
                self.cache.clear()
            y = np.stack([d.predict(top[None])[0] for d in self.detectors])
            proposals = point_net.peaks(y.mean(0), self.detectors[0].coefs)
            require(np.isfinite(proposals["xyz"]).all(), "proposals")
            scene = correspond.encode(model, top[None])
            self.cache[key] = proposals, scene
        return self.cache[key]

    @torch.inference_mode()
    def rank(self, model, scene, proposals, span, refine):
        key = array_hash(model.video)
        if key not in self.memory:
            if len(self.memory) >= 8:
                self.memory.clear()
            # Reuse the frozen visual grid populated by Phase.
            if key in model.cache_rgb:
                self.memory[key] = correspond.compress(model.cache_rgb[key], model.video)
            else:
                self.memory[key] = correspond.encode(model, model.video)
        ids = correspond.window(model.video, span, refine)
        z = correspond.similarity(
            torch.from_numpy(scene).float(),
            torch.from_numpy(proposals["uv"][None]),
            torch.from_numpy(self.memory[key][ids][None]).float(),
        )
        logits = np.stack([m.rank(z) for m in self.readers])
        simple = correspond.baseline(z)[0].numpy()
        require(np.isfinite(logits).all() and np.isfinite(simple).all(), "match score")
        return {
            "selected": int(logits.mean(0).argmax()),
            "votes": logits.argmax(1).tolist(),
            "heuristic": int(simple.argmax()),
            "frames": ids.tolist(),
        }


class Policy(Frozen):
    ensemble = None
    verifier = None

    def start(self, frames, variant="phase", *, point=None, axes=0):
        require(variant in NORMAL and point is None and axes == 0, "no coordinates at inference")
        self.mode = variant
        self.candidates = None
        self.details = None
        super().start(frames, "phase")

    def replace(self, xyz):
        require(np.isfinite(xyz).all() and xyz.shape == (3,), "pose")
        self.target = np.asarray(xyz, np.float32)
        self.debug["used_xyz"] = self.debug["predicted_xyz"] = self.target.tolist()

    def identify(self, top, req, info):
        super().identify(top, req, info)
        self.phase_xyz = np.asarray(self.debug["predicted_xyz"]).copy()
        if self.mode in ("point", "raw", "simple"):
            props, scene = self.ensemble.locate(top, self)
            self.candidates = props
            self.details = self.ensemble.rank(self, scene, props, self.debug["span"], self.mode != "raw")
            chosen = self.details["heuristic" if self.mode == "simple" else "selected"]
            self.details["used"] = chosen
            self.replace(props["xyz"][chosen])

    def query(self, top, wrist, state, hist, req, noise, disable=False):
        raw, info = super().query(top, wrist, state, hist, req, noise, disable)
        # Simulate a change in positive vertical actuator gain, outside the policy. The network
        # is never told which disturbance is active. Instrument exactly the commands sent.
        return gain(raw, GAINS.get(self.mode, 1.0)), info


class Diagnostic(Policy):
    """Explicitly privileged interventions in the separate coordinate experiment only."""

    def start(self, frames, variant="phase", *, point=None, axes=0):
        self.privileged = None
        if variant not in ("height", "nearest"):
            return super().start(frames, variant, point=point, axes=axes)
        expect = 1 if variant == "height" else 3
        require(
            axes == 0 and point is not None and point.shape == (expect,) and np.isfinite(point).all(),
            "oracle scope",
        )
        super().start(frames)
        self.mode = variant
        self.privileged = point.copy()

    def identify(self, top, req, info):
        super().identify(top, req, info)
        if self.mode == "height":
            xyz = self.phase_xyz.copy()
            xyz[2] = self.privileged[0]
            self.replace(xyz)
        elif self.mode == "nearest":
            props, _ = self.ensemble.locate(top, self)
            self.candidates = props
            j = int(np.linalg.norm(props["xyz"] - self.privileged, axis=-1).argmin())
            self.details = {"used": j}
            self.replace(props["xyz"][j])
        self.privileged = None
