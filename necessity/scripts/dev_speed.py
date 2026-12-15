"""Development aid: time compute_loss called directly on a batch vs the vmapped batch-of-one form of nec.loss.

  source necessity/env_demo_swap_m1.sh; CUDA_VISIBLE_DEVICES=3 python necessity/scripts/dev_speed.py --run cf_a_s42
"""

from __future__ import annotations

import argparse
import logging
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from contextflow.model import CFObservation
from nec import queries as Q
from nec.loss import LossModel
from nec.registry import RUNS


def timeit(f, *a, reps=3):
    out = f(*a)
    jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(reps):
        out = f(*a)
    jax.block_until_ready(out)
    return (time.time() - t0) / reps, out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--rows", type=int, default=64)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    r = RUNS[args.run]
    qs = Q.load()
    lm = LossModel(r.config, r.kind, qs)
    lm.load(f"{r.ckpt_dir}/{r.steps[-1]}")
    units = lm.units()
    keys, cur, act, demo = lm.batch_inputs(units[:1])  # [1, 8, ...]
    graphdef, state = lm.graphdef, lm.state
    n = args.rows
    # direct: one compute_loss call on a batch of n rows (the unit's 8 frames tiled, demo tiled)
    rep = n // 8
    cur_n = jax.tree.map(lambda x: np.concatenate([x[0]] * rep), cur)
    act_n = np.concatenate([act[0]] * rep)
    demo_n = jax.tree.map(lambda x: np.stack([x[0]] * n), demo)

    @jax.jit
    def direct(state, rng, c, a, d):
        model = nnx.merge(graphdef, state)
        obs = CFObservation.from_dict({**c, **d})
        return model.compute_loss(rng, obs, a, train=False).mean(-1)

    dt, out = timeit(direct, state, jax.random.PRNGKey(0), cur_n, act_n, demo_n)
    print(f"direct batch {n}: {dt:.3f} s, {dt / n * 1e3:.2f} ms/row, mean {float(out.mean()):.4f}", flush=True)
    dt, out = timeit(lm._fn, state, keys, cur, act, demo)
    print(f"vmap G=1 (64 rows): {dt:.3f} s, {dt / 64 * 1e3:.2f} ms/row, mean {float(out.mean()):.4f}", flush=True)

    # vmap only over noise, current/demo unbatched (8 rows)
    @jax.jit
    def vnoise(state, keys, c, a, d):
        model = nnx.merge(graphdef, state)

        def one(key):
            obs = CFObservation.from_dict(jax.tree.map(lambda x: x[None], {**c, **d}))
            return jnp.mean(model.compute_loss(key, obs, a[None], train=False), axis=-1)[0]

        return jax.vmap(one)(keys)

    c1 = jax.tree.map(lambda x: x[0, 0], cur)
    d1 = jax.tree.map(lambda x: x[0], demo)
    dt, out = timeit(vnoise, state, keys[0, 0], c1, act[0, 0], d1)
    print(f"vmap noise only (8 rows): {dt:.3f} s, {dt / 8 * 1e3:.2f} ms/row", flush=True)

    # direct batch of 8 copies of one row
    c8 = jax.tree.map(lambda x: np.stack([x[0, 0]] * 8), cur)
    d8 = jax.tree.map(lambda x: np.stack([x[0]] * 8), demo)
    dt, out = timeit(direct, state, jax.random.PRNGKey(0), c8, np.stack([act[0, 0]] * 8), d8)
    print(f"direct batch 8: {dt:.3f} s, {dt / 8 * 1e3:.2f} ms/row", flush=True)


if __name__ == "__main__":
    main()
