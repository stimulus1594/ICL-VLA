"""Freeze Phase. Only the explicitly named diagnostic arms override initial coordinates."""

import confirm_control
import numpy as np
from open_policy import Policy
from protocol import require


class Frozen(Policy):
    def start(self, frames, variant="phase", *, point=None, axes=0):
        self.variant(variant)
        self.enabled = True
        self.auto_mode = False
        self.set_demo(frames, True)
        self.clock(0)
        self.replacement = point
        self.axes = axes

    def identify(self, top, req, info):
        super().identify(top, req, info)
        if self.axes:
            self.target = confirm_control.intervene(self.target, self.replacement, self.axes)
        else:
            require(self.replacement is None, "oracle carry-over")
        self.debug["used_xyz"] = np.asarray(self.target).tolist()
        self.replacement = None
