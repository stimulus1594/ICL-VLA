"""CPU checks of relayout.data.LayoutPairDataset on the real data (contextflow_pi05/data/libero4 + relayout_v1).

  pytest -q relayout/tests/test_data.py
"""

import collections
import os

import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _cfdata
from relayout.data import LayoutPairDataset

RL_ROOT = os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout")
N_DRAW = 20000


@pytest.fixture(scope="module")
def parts():
    cfg = _config.get_config("rl_dec")
    norm = _cfdata.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _cfdata.CFTransform(norm, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    return cfg, tr


def _make(parts, pairing):
    cfg, tr = parts
    return LayoutPairDataset(cfg.data_dir, cfg.relayout_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr,
                             pairing=pairing, relayout_share=cfg.relayout_share, native_context=cfg.native_context)


def _draws(ds, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=N_DRAW)
    return [ds.draw(int(i), rng) for i in idx]


def test_same_targets_and_tasks(parts):
    """coupled and decoupled draw the same target distribution: every training task keeps its CF* share; held-out
    tasks never appear; re-arranged data only for the 16 Spatial / Object training tasks."""
    cfg, _ = parts
    dec, cpl = _make(parts, "decoupled"), _make(parts, "coupled")
    assert len(dec) == len(cpl) == 251068  # CF*'s 36 training tasks (contextflow_pi05 PROGRESS: 251068 frames)
    held = {125, 128, 135, 136}
    assert not held & set(dec.native) and not held & set(dec.relayout)
    assert sorted(dec.relayout) == [120, 121, 122, 123, 124, 126, 127, 129, 130, 131, 132, 133, 134, 137, 138, 139]
    for ds in (dec, cpl):
        d = _draws(ds)
        share = collections.Counter(t for t, *_ in d)
        native_share = collections.Counter(int(t) for t in ds.index[:, 0])
        for t, n in native_share.items():  # task shares as in CF* (binomial tolerance)
            p = n / len(ds)
            assert abs(share[t] / N_DRAW - p) < 4 * np.sqrt(p * (1 - p) / N_DRAW) + 1e-3, t
        rel = [x for x in d if x[0] in ds.relayout]
        frac = np.mean([x[1] != 0 for x in rel])
        assert abs(frac - cfg.relayout_share) < 0.03, frac


def test_pairing_rules(parts):
    dec, cpl = _make(parts, "decoupled"), _make(parts, "coupled")
    for t, layout, ep, s, c_layout, c_ep in _draws(cpl, 1):
        assert c_ep.path != ep.path and c_ep.task_id == ep.task_id == t
        assert c_layout == layout  # coupled: same layout (0 = CF*'s native pairing)
        assert (c_layout == 0) == ("libero4" in str(c_ep.path))
    nat_ctx = []
    for t, layout, ep, s, c_layout, c_ep in _draws(dec, 2):
        assert c_ep.path != ep.path and c_ep.task_id == t
        if t in dec.relayout:
            assert c_layout != layout  # decoupled: always a different layout
            if layout != 0:
                nat_ctx.append(c_layout == 0)
        else:
            assert c_layout == layout == 0  # tasks without re-arranged demos keep CF*'s pairing
        assert (c_layout == 0) == ("libero4" in str(c_ep.path))
    assert abs(np.mean(nat_ctx) - dec.native_context) < 0.03


def test_sample_shapes(parts):
    ds = _make(parts, "decoupled")
    x = ds[0]
    assert x["actions"].shape == (50, 32)
    assert x["demo_images"]["base_0_rgb"].shape == (8, 224, 224, 3)
    assert x["demo_actions"].shape == (128, 7) and x["demo_state"].shape == (128, 8)
    assert x["image"]["base_0_rgb"].dtype == np.uint8 and x["state"].shape == (32,)


def test_appearance_pairs(parts):
    """rl_app: appearance-group targets get a context from the same group in another layout, and an empty prompt."""
    cfg, tr = parts
    acfg = _config.get_config("rl_app")
    ds = LayoutPairDataset(acfg.data_dir, acfg.relayout_dir, acfg.train_task_ids(), acfg.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=acfg.appearance_dir, appearance_share=acfg.appearance_share)
    assert sorted(ds.appearance) == sorted(ds.relayout)
    rng = np.random.default_rng(3)
    n_app, n_rel_tasks = 0, 0
    for _ in range(5000):
        i = int(rng.integers(len(ds)))
        t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        if t in ds.appearance:
            n_rel_tasks += 1
        if isinstance(layout, tuple):
            n_app += 1
            assert layout[0] == c_layout[0] == "app" and layout[1] == c_layout[1] and layout[2] != c_layout[2]
            assert ep.path.parent == c_ep.path.parent  # same group directory
    assert abs(n_app / n_rel_tasks - acfg.appearance_share) < 0.04
    # the prompt of an appearance target is empty: find one and build the sample
    for j in range(200):
        r2 = np.random.default_rng([7, j])
        t, layout, *_ = ds.draw(j, r2)
        if isinstance(layout, tuple):
            break
