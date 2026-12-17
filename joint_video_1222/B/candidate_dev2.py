"""Thin loader for A candidate-dev2's unified runtime facade."""
from __future__ import annotations
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
A_CODE = Path(os.environ.get(
    "J22_A_CODE",
    "/high_perf_store3/users/fuhu/zero-wam/joint_video_release_1222/A/code",
)).resolve()
J22_SRC = Path(os.environ.get(
    "J22_SRC",
    "/high_perf_store3/users/fuhu/zero-wam/joint_video_1222",
)).resolve()
sys.path.insert(0, str(A_CODE))
sys.path.insert(1, str(J22_SRC))


def load(bundle):
    from unified_runtime import UnifiedPolicy
    import jax
    import numpy as np

    # candidate-dev2's A facade indexed a scalar argmax with [0].  Keep this
    # compatibility shim local to B's development smoke; it does not alter A's
    # candidate tree or make a final-model claim.
    def inspect_demo_scalar_safe(self):
        if self.encoded is None:
            raise RuntimeError("set_demo must be called first")
        count = int(np.asarray(jax.numpy.argmax(self.encoded["count_logits"]) + 1))
        start = np.asarray(self.encoded["start"]).reshape(-1)[:count]
        end = np.asarray(self.encoded["end"]).reshape(-1)[:count]
        import policy_bridge
        import runtime as api
        weights = policy_bridge.weights(self.model)
        verbs = np.asarray(jax.nn.softmax(self.encoded["global_video"] @ weights["verb"], axis=-1))[0]
        verb = api.NAMES[int(np.argmax(verbs))]
        return dict(count=count, segments=[dict(index=i + 1, start=float(start[i]), end=float(end[i]),
                                                 verb=verb, confidence=float(np.max(verbs)))
                                           for i in range(count)])

    UnifiedPolicy.inspect_demo = inspect_demo_scalar_safe
    base = Path(os.environ.get(
        "VID_ROBOT_CHECKPOINT",
        "/high_perf_store3/users/fuhu/zero-wam/video_icl/outputs/checkpoints/vid_a_robot/s42/19999",
    )).resolve()
    return UnifiedPolicy.load(Path(bundle).resolve(), base, seed=1222)
