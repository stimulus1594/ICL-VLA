"""Optional CPU check with the real history input path and two small Flax vector compressors.
Synthetic tensors only. No checkpoint, SigLIP, language model, action decoder or simulator.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"


def main():
    from types import SimpleNamespace
    import jax
    from flax import nnx
    import numpy as np
    from contextflow import history, model
    from openpi.shared.nnx_utils import module_jit
    import worker
    from protocol import MASKS, mask_slots

    orig = model._resample_pos
    model._resample_pos = worker.position_lookup(orig)
    try:
        nn = []
        for dim in (8, 7):
            net = model.Perceiver(dim, 32, 32, 2, 2, 4, 128, 1, nnx.Rngs(dim))
            nn.append(module_jit(net.__call__))

        def cache(obs):
            return [np.array(f(x[:, :, None, :])) for f, x in zip(nn, (obs.demo_state, obs.demo_actions))]

        policy = history.HistoryPolicy.__new__(history.HistoryPolicy)
        policy.mc = SimpleNamespace(demo_steps=128, demo_frames=8)
        policy.norm_stats = {
            k: {"q01": -np.ones(n, np.float32), "q99": np.ones(n, np.float32)}
            for k, n in [("state", 8), ("actions", 7)]
        }
        policy._demo_cache = cache
        probe = worker.TemporalProbe(policy, None)
        rng = np.random.default_rng(1)
        for arm, n in MASKS.items():
            sample = {
                "top": np.zeros((n, 4, 4, 3), np.uint8),
                "wrist": np.zeros((n, 4, 4, 3), np.uint8),
                "state": rng.normal(size=(n, 8)),
                "actions": rng.normal(size=(n, 7)),
                "attempt": 1,
                "branch": None,
                "success": False,
            }
            policy.set_context_arrays(sample)
            baseline = policy.cache
            probe.arm = arm
            probe.set_context_arrays(sample)
            result = policy.cache
            table = jax.numpy.arange(128 * 32).reshape(128, 32)
            np.testing.assert_array_equal(model._resample_pos(table, n), np.asarray(table)[mask_slots(n)])
            assert all(t.shape == (1, 4, 32) and np.isfinite(t).all() for t in result)
            assert all(not np.array_equal(x, y) for x, y in zip(result, baseline))
            policy.set_context_arrays(sample)
            for x, y in zip(baseline, policy.cache):
                np.testing.assert_array_equal(x, y)
            print(arm, "state/action OK, original path recovered", flush=True)
    finally:
        model._resample_pos = orig


if __name__ == "__main__":
    main()
