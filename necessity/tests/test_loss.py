"""M1 unit tests of nec.loss on real checkpoints (GPU). Run once per code version with its env script:

  source necessity/env_demo_swap_m1.sh;   CUDA_VISIBLE_DEVICES=0 NEC_TEST_RUNS=cf_a2_s42,b0_s42 pytest -q necessity/tests
  source necessity/env_video_icl_m2.sh;   CUDA_VISIBLE_DEVICES=1 NEC_TEST_RUNS=vid_a_s42,vid_b_robot_s42 pytest -q necessity/tests
  source necessity/env_video_icl_D_m2.sh; CUDA_VISIBLE_DEVICES=2 NEC_TEST_RUNS=vid_b_ds_s42 pytest -q necessity/tests

Tests (GOAL.md 6, M1):
  - same model, same demo, computed twice: bitwise identical losses;
  - demo masked: replacing the demo content (empty_demo placeholder, the group's correct demo, a swapped demo) leaves
    the loss bitwise unchanged; the unmasked correct demo gives a different loss (the demo is read at all);
  - the vmapped batch-of-one form equals compute_loss called directly with a batch of one and the same key, up to
    the bf16 rounding of differently shaped kernels: relative difference below 2% per value, while the direct call
    with the query's next key (another (epsilon, tau)) differs by far more (negative control);
  - the noise keys depend only on the query id (same for every model and condition).
"""

from __future__ import annotations

import os

import flax.nnx as nnx
import jax
import numpy as np
import pytest

from contextflow.model import CFObservation
from nec import queries as Q
from nec.loss import LossModel, Unit, check_mask_invariance, check_repeat, noise_keys
from nec.registry import RUNS

RUN_KEYS = [k for k in os.environ.get("NEC_TEST_RUNS", "").split(",") if k]
QS = Q.load()


@pytest.fixture(scope="module", params=RUN_KEYS)
def lm(request):
    r = RUNS[request.param]
    assert r.code == os.environ["NE_CODE"], "source the env script of the run's code version"
    m = LossModel(r.config, r.kind, QS)
    m.load(f"{r.ckpt_dir}/{r.steps[-1]}")
    return m


def _gid(split: str) -> int:
    return next(g["gid"] for g in QS["groups"] if g["split"] == split)


def test_noise_keys_depend_only_on_qid():
    a = noise_keys([5, 17, 3000])
    b = noise_keys(np.arange(3200))[[5, 17, 3000]]
    assert np.array_equal(a, b)
    assert len({tuple(x) for x in noise_keys(np.arange(64)).reshape(-1, 2).tolist()}) == 64 * Q.NUM_NOISE


@pytest.mark.parametrize("split", ["train", "held"])
def test_repeat_bitwise(lm, split):
    units = [u for u in lm.units() if QS["groups"][u.gid]["split"] == split][:2]
    res = check_repeat(lm, units, 2)
    assert res["bitwise_equal"], res


@pytest.mark.parametrize("split", ["train", "held"])
def test_masked_demo_content_irrelevant(lm, split):
    if lm.kind is None:
        pytest.skip("B0 has no demo input")
    res = check_mask_invariance(lm, _gid(split), 2)
    assert res["contents_differ"], res
    assert res["bitwise_equal"], res
    assert res["mean_loss_masked"] != res["mean_loss_correct_unmasked"], res


def test_vmap_equals_direct_call(lm):
    """nec.loss's value for (query, key) vs model.compute_loss(key, obs[None], actions[None]) called on its own."""
    g = QS["groups"][_gid("held")]
    cond = "correct" if lm.kind is not None else "model"
    u = Unit(g["gid"], cond, True)
    keys, cur, act, demo = lm.batch_inputs([u])
    vm = lm.run_batch(keys, cur, act, demo)[0]  # [8, K]
    graphdef = lm.graphdef

    @jax.jit
    def direct(state, key, c, a, d):
        model = nnx.merge(graphdef, state)
        obs = CFObservation.from_dict(jax.tree.map(lambda x: x[None], {**c, **d}))
        return model.compute_loss(key, obs, a[None], train=False).mean()

    d1 = jax.tree.map(lambda x: x[0], demo) if demo else {}
    rel, rel_other = [], []
    for j in (0, 5):
        for k in (0, 7):
            c1 = jax.tree.map(lambda x: x[0, j], cur)
            v = float(direct(lm.state, keys[0, j, k], c1, act[0, j], d1))
            w = float(direct(lm.state, keys[0, j, (k + 1) % Q.NUM_NOISE], c1, act[0, j], d1))
            rel.append(abs(v - vm[j, k]) / abs(v))
            rel_other.append(abs(w - vm[j, k]) / abs(v))
            print(f"query {j} key {k}: direct {v:.6f} vmapped {vm[j, k]:.6f} relative difference {rel[-1]:.2e}; "
                  f"direct with key {(k + 1) % Q.NUM_NOISE}: {w:.6f} ({rel_other[-1]:.2e})")
    assert max(rel) < 2e-2, rel
    assert np.mean(rel_other) > 5 * np.mean(rel), (rel, rel_other)
    # the 8 keys of a query give different tau, so the loss varies across them far more than the rounding above
    assert np.ptp(vm[0]) / np.mean(vm[0]) > 0.1
