"""Clocked stop logic. All calls receive observations available at the current physical step."""

from __future__ import annotations

from dataclasses import dataclass

import heads
import numpy as np
import phase4
import verify_rgb
from protocol import require

DELAYS = (0, 1, 5)
LABELS = {0: "phase", 1: "one", 5: "next"}


@dataclass
class Confirmation:
    delay: int
    pending: int | None = None
    first: int | None = None
    last: int = -1
    terminal: str | None = None
    confirmed_from: int | None = None
    cancelled: int = 0

    def advance(self, t, raw):
        require(self.delay in DELAYS and self.terminal is None and self.last < t, "noncausal update")
        require(raw in ("DONE", "READY", "EXECUTING", "NOT_READY", "INVALID"), "raw state")
        self.last = t
        if self.pending is not None:
            require(t == self.pending + self.delay, "missed confirmation")
            proposal, self.pending = self.pending, None
            if raw == "DONE":
                self.confirmed_from = proposal
                self.terminal = "DONE"
                return self.terminal
            self.cancelled += 1
        if raw in ("NOT_READY", "INVALID"):
            self.terminal = raw
        elif raw == "DONE":
            if self.first is None:
                self.first = t
            if self.delay:
                self.pending = t
            else:
                self.confirmed_from = t
                self.terminal = "DONE"
        return self.terminal or "CONTINUE"


def fresh(four, states, wrist, target):
    """Side-effect-free check between replans; retain 5-step feature spacing."""
    t = len(states) - 1
    require(t >= 5, "no past step")
    history = states[t % 5 : t : 5]
    obs = phase4.signals(states[-1], history, wrist)
    val = phase4.vector(obs, target)
    probs = phase4.softmax(heads.apply(four, four, val[None]))[0]
    action, _ = phase4.decide(probs, True, float(obs[-1]), 0)
    return action, probs


def finalize(status, params, requested, observed):
    """This terminal-only intervention neither releases the grasp nor changes controls."""
    if status != "DONE":
        return status, None
    token = verify_rgb.verdict(params, requested, observed)
    return ("DONE" if token["reason"] == "verified" else "REJECT"), token


def intervene(predicted, point, axes):
    require(axes in (0, 2, 3), "invalid axes")
    if axes == 0:
        require(point is None, "unexpected privileged input")
        return predicted
    require(point is not None and point.shape == (3,) and np.isfinite(point).all(), "oracle point")
    out = np.asarray(predicted).copy()
    out[:axes] = point[:axes]
    return out
