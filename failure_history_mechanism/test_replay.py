"""Check stimulus.source against the original multi_attempt runner, with CPU fixtures."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ll = Path(os.environ["LL_ROOT"]).resolve()
sys.path[:0] = [str(ll/s) for s in ("lib","code_cf","tests")]
import helpers
import multi_attempt as m
import latent
from libero_icl import common
from stimulus import source
from controls import counter_command
from plan import TEST_ANGLES, signs, require


class ToyPolicy:
    def __init__(self):
        self.key = 7

    def get_rng_state(self):
        return self.key

    def set_rng_state(self, v):
        self.key = v

    def reseed(self, v):
        self.key = v

    def set_history_arrays(self, items):
        require(not items, "expected empty history")

    def infer(self, image, wrist, state, prompt):
        a = np.random.default_rng(self.key).normal(0,.04,(5,7))
        self.key += 1
        a[:,0] += .1
        return a, {}


def build():
    env = helpers.FakeEnv(goal_dist=10.)
    suite = helpers.FakeSuite(50)
    return m.Task(env,ToyPolicy(),helpers.args_for("libero_goal",15),m.Options(attempts=2,theta=0),
                  "libero_goal",7,suite.get_task(7),suite.get_task_init_states(7),
                  l2=latent.RotatedActions(env,0))


def main():
    with patch.object(common, "obs_to_images", helpers.fake_images):
        a, b = build(), build()
        try:
            n, d, audit = source(m,a,"goal07",35,signs(TEST_ANGLES))
            _, _, other = source(m,b,"goal07",35,signs((15,37,45)))
            require(audit == other and audit["r_minus"] != audit["r_plus"], "A/B mismatch")
            require(a.policy.key == b.policy.key == 7, "policy RNG not restored")
            require(np.array_equal(n["actions"], d[37]["actions"]), "commands changed")
            require(not np.array_equal(d[37]["state"],d[-37]["state"]), "response did not change")
            for z in (-37,37):
                new = counter_command(n["actions"],z)
                np.testing.assert_allclose([latent.rotate_translation(x,z) for x in new],
                                           n["actions"],atol=1e-12,rtol=0)
        finally:
            a.env.close()
            b.env.close()
    print("CPU fake-environment replay passed. Real EGL and GPU runs still required.")


if __name__ == "__main__":
    main()
