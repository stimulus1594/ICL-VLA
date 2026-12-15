"""M1 tests of the training inputs and the micro-demonstration model (CPU, dummy model sizes):

  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q psr/tests/test_model_data.py
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CFObservation
from psr import consts as C
from psr import library as L
from psr import train_data as TD


@functools.lru_cache(maxsize=None)
def transform(model: str):
    cfg = _config.get_config(f"debug_psr_{model.lower()}")
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    return cfg, _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)


@functools.lru_cache(maxsize=None)
def dataset(model: str):
    cfg, tf = transform(model)
    return TD.PSRDataset(model, tf, cfg.model.action_horizon)


def batch_of(model: str, idx):
    ds = dataset(model)
    items = [ds[i] for i in idx]
    b = jax.tree.map(lambda *x: np.stack(x), *items)
    b.pop("query_index")
    return b


def test_same_queries_all_models():
    shas = {m: dataset(m).queries_sha256 for m in TD.MODELS}
    assert len(set(shas.values())) == 1
    q = np.load(C.PSR_DATA / "queries" / "policy_queries.npy")
    assert L.sha256_array(q) == shas["K"]


def test_current_inputs_identical_across_models():
    """Target frame, actions, prompt and state of a query do not depend on the model."""
    for i in (0, 12345, 99999):
        ref = dataset("B")[i]
        for m in ("G", "R", "K"):
            x = dataset(m)[i]
            for k in ("tokens", "token_mask", "actions", "state"):
                assert np.array_equal(ref[k], x[k]), (m, k)
            for cam in ref["image"]:
                assert np.array_equal(ref["image"][cam], x["image"][cam])


def test_shapes_and_masks():
    b = dataset("B")[5]
    assert b["demo_images"]["base_0_rgb"].shape == (3, 224, 224, 3) and b["demo_actions"].shape == (3, 25, 7)
    assert not b["demo_slot_mask"].any() and not b["demo_mask"]
    g = dataset("G")[5]
    assert g["demo_images"]["base_0_rgb"].shape == (8, 224, 224, 3) and g["demo_actions"].shape == (128, 7) and g["demo_mask"]
    for m in ("R", "K"):
        x = dataset(m)[5]
        assert x["demo_slot_mask"].all() and x["demo_mask"] and x["demo_state"].shape == (3, 8)


def test_ids_match_fed_content():
    """Index ids == images / state / actions actually fed (GOAL.md M1), for R and K."""
    ent = TD.entry_table()
    ns = transform("K")[1].norm_stats
    for m in ("R", "K"):
        ds = dataset(m)
        for i in (3, 777, 50000, 145000):
            x = ds[i]
            for k, sid in enumerate(ds.ctx[i]):
                le, s = int(ent["lerobot_episode"][sid]), int(ent["start_frame"][sid])
                top = np.load(f"{TD.episode_dirs()[le]}/top_image.npy", mmap_mode="r")[s]
                assert np.array_equal(x["demo_images"]["base_0_rgb"][k], top)
                st = np.load(f"{TD.episode_dirs()[le]}/state.npy")[s]
                assert np.allclose(x["demo_state"][k], _data.quantile_normalize(st, ns["state"]))
                a = np.load(f"{TD.episode_dirs()[le]}/actions.npy")
                ref, n = L.seg_actions(a, s)
                assert n == int(ent["real_action_length"][sid])
                assert np.allclose(x["demo_actions"][k], _data.quantile_normalize(ref, ns["actions"]))


def test_g_uses_task_library_episode():
    from psr import episodes as E

    rows = E.by_lerobot()
    ds = dataset("G")
    for i in (0, 1000, 70000):
        le = int(ds.ctx[i])
        assert rows[le]["split"] == "library" and rows[le]["task_index"] == int(ds.queries[i, 1])


def test_sampler_deterministic_and_resumable():
    s1 = TD.StepSampler(1000, 32, 42, 0, 100)
    s2 = TD.StepSampler(1000, 32, 42, 37, 100)
    a = np.fromiter(iter(s1), np.int64).reshape(100, 32)
    b = np.fromiter(iter(s2), np.int64).reshape(63, 32)
    assert np.array_equal(a[37:], b)
    assert not np.array_equal(a, np.fromiter(iter(TD.StepSampler(1000, 32, 43, 0, 100)), np.int64).reshape(100, 32))
    # epochs: every index once per pass
    full = np.fromiter(iter(TD.StepSampler(320, 32, 42, 0, 10)), np.int64)
    assert sorted(full) == list(range(320))


def _model(name, seed=0):
    cfg = _config.get_config(name)
    return cfg, cfg.model.create(jax.random.key(seed))


def test_r_k_b_same_shapes_and_init():
    from flax import nnx

    states = {}
    for m in ("b", "r", "k"):
        _, mod = _model(f"debug_psr_{m}")
        states[m] = nnx.state(mod).to_pure_dict()
    flat = {m: jax.tree_util.tree_leaves_with_path(s) for m, s in states.items()}
    for m in ("b", "r"):
        assert len(flat[m]) == len(flat["k"])
        for (p1, v1), (p2, v2) in zip(flat[m], flat["k"]):
            assert p1 == p2 and v1.shape == v2.shape and np.array_equal(np.asarray(v1), np.asarray(v2))


def test_r_k_same_loss_and_actions_on_same_inputs():
    """R and K models with the same init, the same ids (hence inputs) and the same noise: identical loss / actions."""
    cfg_r, mr = _model("debug_psr_r")
    cfg_k, mk = _model("debug_psr_k")
    b = batch_of("K", [11, 22])
    obs = CFObservation.from_dict(jax.tree.map(jnp.asarray, b))
    rng = jax.random.key(5)
    lr = mr.compute_loss(rng, obs, jnp.asarray(b["actions"]), train=True)
    lk = mk.compute_loss(rng, obs, jnp.asarray(b["actions"]), train=True)
    assert np.array_equal(np.asarray(lr), np.asarray(lk)) and np.isfinite(np.asarray(lr)).all()
    ar = mr.sample_actions(rng, obs, num_steps=2)
    ak = mk.sample_actions(rng, obs, num_steps=2)
    assert np.array_equal(np.asarray(ar), np.asarray(ak))


def test_cache_equals_full_prefix_and_empty_slots_finite():
    _, m = _model("debug_psr_k")
    b = batch_of("K", [3, 4])
    obs = CFObservation.from_dict(jax.tree.map(jnp.asarray, b))
    rng = jax.random.key(1)
    a1 = m.sample_actions(rng, obs, num_steps=2)
    a2 = m.sample_actions(rng, obs, num_steps=2, cache=m.demo_cache(obs))
    assert np.allclose(np.asarray(a1), np.asarray(a2), atol=1e-5)
    # one empty slot, and no slot at all: finite tokens, losses and actions
    for keep in ([True, True, False], [False, False, False]):
        bb = dict(b)
        sm = np.array([keep, keep])
        bb["demo_slot_mask"] = sm
        bb["demo_mask"] = sm.any(axis=1)
        o = CFObservation.from_dict(jax.tree.map(jnp.asarray, bb))
        tok, mask = m.embed_demo(o)
        assert np.isfinite(np.asarray(tok, np.float32)).all()
        assert bool(np.asarray(mask).any()) == any(keep)
        assert np.isfinite(np.asarray(m.compute_loss(rng, o, jnp.asarray(bb["actions"])))).all()
        assert np.isfinite(np.asarray(m.sample_actions(rng, o, num_steps=2))).all()


def test_empty_slot_content_is_ignored():
    """A masked slot's content does not change the output (attention masking, not zero tokens)."""
    _, m = _model("debug_psr_k")
    b = batch_of("K", [9, 10])
    b["demo_slot_mask"] = np.array([[True, True, False]] * 2)
    o1 = CFObservation.from_dict(jax.tree.map(jnp.asarray, b))
    b2 = jax.tree.map(lambda x: x.copy() if isinstance(x, np.ndarray) else x, b)
    b2["demo_images"]["base_0_rgb"][:, 2] = 255 - b2["demo_images"]["base_0_rgb"][:, 2]
    b2["demo_actions"][:, 2] = -b2["demo_actions"][:, 2] + 0.3
    b2["demo_state"][:, 2] = 0.7
    o2 = CFObservation.from_dict(jax.tree.map(jnp.asarray, b2))
    t1, _ = m.embed_demo(o1)
    t2, _ = m.embed_demo(o2)
    assert np.array_equal(np.asarray(t1, np.float32), np.asarray(t2, np.float32))
    # and an unmasked slot's content does change it
    b2["demo_slot_mask"] = np.array([[True, True, True]] * 2)
    t3, _ = m.embed_demo(CFObservation.from_dict(jax.tree.map(jnp.asarray, b2)))
    assert not np.array_equal(np.asarray(t1, np.float32), np.asarray(t3, np.float32))


def test_b_masked_demo_does_not_matter():
    """B: every demo token masked -> the demo content cannot change the actions."""
    _, m = _model("debug_psr_b")
    b = batch_of("B", [1, 2])
    o1 = CFObservation.from_dict(jax.tree.map(jnp.asarray, b))
    bk = batch_of("K", [1, 2])
    b2 = dict(b, demo_images=bk["demo_images"], demo_state=bk["demo_state"], demo_actions=bk["demo_actions"])
    o2 = CFObservation.from_dict(jax.tree.map(jnp.asarray, b2))
    rng = jax.random.key(3)
    assert np.allclose(np.asarray(m.sample_actions(rng, o1, num_steps=2)), np.asarray(m.sample_actions(rng, o2, num_steps=2)),
                       atol=1e-6)


def test_g_global_layout_param_shapes():
    _, g = _model("debug_psr_g")
    _, k = _model("debug_psr_k")
    assert g.demo_image_comp.pos.value.shape[0] == 8 and g.demo_state_comp.pos.value.shape[0] == 128
    assert k.demo_image_comp.seg.value.shape[0] == 3 and k.demo_image_comp.step is None
    assert k.demo_action_comp.seg.value.shape[0] == 3 and k.demo_action_comp.step.value.shape[0] == 25
    assert k.demo_state_comp.step is None
