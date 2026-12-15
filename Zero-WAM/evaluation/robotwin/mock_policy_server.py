"""CPU stand-in for the Zero-WAM policy server, for testing RoboTwin clients.

Speaks the same websocket protocol as wan_va_server (reset / compute_kv_cache /
infer).  ``infer`` returns a 16-d end-effector action chunk shaped like the real
server's output, ``(16, frames=2, actions_per_frame=16)``: relative to the
episode's initial pose, with a small random drift so repeated attempts differ.

    python -m evaluation.robotwin.mock_policy_server --port 29056
"""

import argparse
import logging

import numpy as np

from wan_va.utils.Simple_Remote_Infer.deploy.websocket_policy_server import (
    WebsocketPolicyServer,
)

IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0])


class MockPolicy:
    def __init__(self, drift=0.002, seed=None):
        self.drift = drift
        self.rng = np.random.default_rng(seed)
        self.offset = np.zeros(6)
        self.calls = {"reset": 0, "infer": 0, "kv": 0}

    def infer(self, obs):
        if obs.get("reset", False):
            self.calls["reset"] += 1
            self.offset = np.zeros(6)
            return {}
        if obs.get("compute_kv_cache", False):
            self.calls["kv"] += 1
            return {}
        self.calls["infer"] += 1
        chunk = np.zeros((16, 2, 16), dtype=np.float32)
        for f in range(2):
            for n in range(16):
                self.offset += self.rng.normal(0.0, self.drift, size=6)
                left = np.concatenate([self.offset[:3], IDENTITY_QUAT, [1.0]])
                right = np.concatenate([self.offset[3:], IDENTITY_QUAT, [1.0]])
                chunk[:, f, n] = np.concatenate([left, right])
        return {"action": chunk}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=29056)
    parser.add_argument("--drift", type=float, default=0.002)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    WebsocketPolicyServer(MockPolicy(args.drift), host="0.0.0.0", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
