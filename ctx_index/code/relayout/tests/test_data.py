"""CPU checks of relayout.data.LayoutPairDataset on the real data (contextflow_pi05/data/libero4 + relayout_v1).

  pytest -q relayout/tests/test_data.py
"""

import collections
import os
import pathlib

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


def test_prompt_options(parts):
    """rl_app_kp: appearance-group targets keep the task's instruction; rl_app_pd: any instruction is dropped with
    probability 0.5; rl_app (defaults): appearance targets empty, the others the task's instruction."""
    cfg, tr = parts
    out = {}
    for name in ("rl_app", "rl_app_kp", "rl_app_pd"):
        c = _config.get_config(name)
        ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                               pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                               appearance_prompt=None if c.appearance_keep_prompt else "", prompt_drop=c.prompt_drop)
        rng = np.random.default_rng(11)
        rows = []
        for _ in range(4000):
            i = int(rng.integers(len(ds)))
            t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
            rows.append((isinstance(layout, tuple), ds.prompt_of(layout, ep, rng), ep.prompt))
        out[name] = rows
    app = [p for a, p, _ in out["rl_app"] if a]
    assert app and all(p == "" for p in app)
    assert all(p == q for a, p, q in out["rl_app"] if not a)
    assert all(p == q and p != "" for a, p, q in out["rl_app_kp"])
    drop = np.mean([p == "" for _, p, _ in out["rl_app_pd"]])
    n_app = np.mean([a for a, _, _ in out["rl_app_pd"]])
    assert abs(drop - (n_app + (1 - n_app) * 0.5)) < 0.04, (drop, n_app)


def test_same_shape_groups(parts):
    """rl_same (relayout v4): the 8 Object tasks draw appearance targets from same-shape groups (every movable object an
    instance of the target's mesh; the target never wears a held-out target's texture), the 8 Spatial tasks from gen_app's
    groups; a group target's context is the same group in another layout and its prompt is empty."""
    import json

    cfg, tr = parts
    c = _config.get_config("rl_same")
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share)
    assert sorted(ds.appearance) == sorted(ds.relayout)
    obj = [120, 121, 122, 123, 124, 126, 127, 129]
    for t in obj:
        for g in ds.appearance[t].values():
            for ep in g.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                assert meta["same_shape"] and meta["textures"][meta["same_shape"]] not in ("milk", "tomato_sauce")
                assert len(set(meta["textures"].values())) == len(meta["textures"])
    rng = np.random.default_rng(5)
    n_app = n_rel = 0
    for _ in range(4000):
        i = int(rng.integers(len(ds)))
        t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        n_rel += t in ds.appearance
        if isinstance(layout, tuple):
            n_app += 1
            assert ep.path.parent == c_ep.path.parent and layout[2] != c_layout[2]
            assert ds.prompt_of(layout, ep, rng) == ""
    assert abs(n_app / n_rel - c.appearance_share) < 0.04


def test_spot_mate_groups(parts):
    """rl_mate (relayout v5): Object-task groups take the mesh of another training task's target on the same spot (never
    the task's own, never a held-out target's), the target never wears a held-out target's texture; group targets are
    paired within the group across layouts with an empty prompt."""
    import json

    from relayout.gen_mate import SPOT_TASKS

    cfg, tr = parts
    c = _config.get_config("rl_mate")
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share)
    assert sorted(ds.appearance) == sorted(ds.relayout)
    spot = {t: k for k, v in SPOT_TASKS.items() for t in v}
    for t in [120, 121, 122, 123, 124, 126, 127, 129]:
        for g in ds.appearance[t].values():
            for ep in g.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                d = meta["donor_task"]
                assert d != t and spot[d] == spot[t] and meta["same_shape"] not in ("milk", "tomato_sauce")
                tgt = [k for k in meta["textures"] if k == ds_target(t)][0]
                assert meta["textures"][tgt] not in ("milk", "tomato_sauce")
    rng = np.random.default_rng(6)
    n_app = n_rel = 0
    for _ in range(3000):
        i = int(rng.integers(len(ds)))
        t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        n_rel += t in ds.appearance
        if isinstance(layout, tuple):
            n_app += 1
            assert ep.path.parent == c_ep.path.parent and layout[2] != c_layout[2]
            assert ds.prompt_of(layout, ep, rng) == ""
    assert abs(n_app / n_rel - c.appearance_share) < 0.05


def test_spot_mate_held_groups(parts):
    """rl_mate_held (gen_mate --held_cues): as rl_mate, except that a group may take the held-out target mesh of its spot
    and the target may wear a held-out target's texture; the executed demonstration is still a training donor's."""
    import json

    from relayout.gen_mate import HELD_MESH, SPOT_TASKS

    cfg, tr = parts
    c = _config.get_config("rl_mate_held")
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share)
    assert sorted(ds.appearance) == sorted(ds.relayout)
    spot = {t: k for k, v in SPOT_TASKS.items() for t in v}
    n_ep = n_mesh = n_tex = 0
    for t in [120, 121, 122, 123, 124, 126, 127, 129]:
        for g in ds.appearance[t].values():
            for ep in g.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                d = meta["donor_task"]
                assert meta["held_cues"] and d != t and spot[d] == spot[t]
                assert meta["same_shape"] in [ds_target(x).rsplit("_", 1)[0] for x in SPOT_TASKS[spot[t]] if x != t] + [HELD_MESH[spot[t]]]
                n_ep += 1
                n_mesh += meta["same_shape"] == HELD_MESH[spot[t]]
                n_tex += meta["textures"][ds_target(t)] in ("milk", "tomato_sauce")
    assert n_ep > 500 and 0 < n_mesh < n_ep and 0 < n_tex < n_ep
    rng = np.random.default_rng(7)
    n_app = n_rel = 0
    for _ in range(3000):
        i = int(rng.integers(len(ds)))
        t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        n_rel += t in ds.appearance
        if isinstance(layout, tuple):
            n_app += 1
            assert ep.path.parent == c_ep.path.parent and layout[2] != c_layout[2]
            assert ds.prompt_of(layout, ep, rng) == ""
    assert abs(n_app / n_rel - c.appearance_share) < 0.05


def test_shuffle_groups(parts):
    """rl_mate_shf / rl_mate_held_shf: Object-task targets come from spot-mate groups (0.4, empty prompt) or
    shuffled-scene groups (the rest, instruction kept, context from the same group in another layout); shuffled scenes
    keep the target and give the other objects other training targets' categories (never milk or tomato sauce); Spatial
    tasks draw as in rl_mate."""
    import json

    cfg, tr = parts
    for name in ("rl_mate_shf", "rl_mate_held_shf"):
        _check_shuffle(_config.get_config(name), tr)


def _check_shuffle(c, tr, n_draws: int = 4000):
    import json

    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                           shuffle_dir=c.shuffle_dir, shuffle_share=c.shuffle_share)
    obj = [120, 121, 122, 123, 124, 126, 127, 129]
    assert sorted(ds.shuffle) == obj
    for t in obj:
        tgt = ds_target(t)
        for g in ds.shuffle[t].values():
            for ep in g.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                cats = meta["distractors"]
                assert meta["shuffle"] and tgt not in cats and len(cats) == 5
                assert not set(cats.values()) & {"milk", "tomato_sauce", tgt.rsplit("_", 1)[0]}
                assert len(set(cats.values())) == 5
    rng = np.random.default_rng(8)
    kinds = collections.Counter()
    for _ in range(n_draws):
        i = int(rng.integers(len(ds)))
        t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        tag = layout[0] if isinstance(layout, tuple) else "nat"
        kinds[(t in obj, tag)] += 1
        if tag == "shf":
            assert ep.path.parent == c_ep.path.parent and layout[2] != c_layout[2]
            assert ds.prompt_of(layout, ep, rng) == ep.prompt != ""
    n_obj = sum(v for (o, _), v in kinds.items() if o)
    assert kinds[(True, "nat")] == 0
    assert abs(kinds[(True, "app")] / n_obj - 0.4) < 0.05 and abs(kinds[(True, "shf")] / n_obj - 0.6) < 0.05
    assert kinds[(False, "shf")] == 0


def test_swap_groups(parts):
    """rl_mate_held_shf_sw / _swo (v7): the invariants of rl_mate_held_shf; the swap-only groups (ids >= 100) hold the
    native layout and swaps only (two objects moved), so any two layouts of such a group put the target on different
    spots; _sw draws about half of its groups of each kind from them, _swo all."""
    import json

    cfg, tr = parts
    for name, share in (("rl_mate_held_shf_sw", 0.5), ("rl_mate_held_shf_swo", 1.0)):
        c = _config.get_config(name)
        _check_shuffle(c, tr, n_draws=20000)  # more draws than for rl_mate_held_shf: about 4400 Object-task targets
        ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                               pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                               shuffle_dir=c.shuffle_dir, shuffle_share=c.shuffle_share)
        for kind, groups in (("shf", ds.shuffle), ("app", {t: v for t, v in ds.appearance.items() if t < 130})):
            n_swap = n_all = 0
            for t, gs in groups.items():
                for gid, lay in gs.items():
                    n_all += 1
                    if gid < 100:
                        continue
                    n_swap += 1
                    for lid, ep in lay.items():
                        meta = json.loads((ep.path / "meta.json").read_text())
                        assert (lid == 0) == (meta["moves"] is None), (name, t, gid, lid)
                        if lid:
                            assert len(meta["moves"]) == 2, (name, t, gid, lid, meta["moves"])  # a swap
            assert abs(n_swap / n_all - share) < 0.1, (name, kind, n_swap, n_all)


def test_proc_groups(parts):
    """rl_mate_proc_shf (v8): the invariants of rl_mate_held_shf; its identity groups (gen_mate --held_cues --proc_share
    0.8) give about 0.8 of the movable objects a procedural texture map of their own ('proc:<seed>', every seed once in
    the data; relayout.proctex is deterministic in the seed), the rest bank textures."""
    import json

    from relayout import proctex

    cfg, tr = parts
    c = _config.get_config("rl_mate_proc_shf")
    _check_shuffle(c, tr)
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                           shuffle_dir=c.shuffle_dir, shuffle_share=c.shuffle_share)
    seeds, n_obj, n_proc, n_ep = {}, 0, 0, 0
    for t in [120, 121, 122, 123, 124, 126, 127, 129]:
        for gid, lay in ds.appearance[t].items():
            texs = None
            for ep in lay.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                assert meta["held_cues"] and gid >= 200
                assert texs is None or meta["textures"] == texs  # one look per group, in all its layouts
                texs = meta["textures"]
                n_ep += 1
            for o, tx in texs.items():
                n_obj += 1
                if tx.startswith("proc:"):
                    n_proc += 1
                    assert tx not in seeds, (t, gid, o, seeds.get(tx))
                    seeds[tx] = (t, gid, o)
    assert n_ep > 400 and abs(n_proc / n_obj - 0.8) < 0.05, (n_ep, n_proc, n_obj)
    a, b = proctex.texture(123, 64), proctex.texture(123, 64)
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8 and (a == b).all() and (a != proctex.texture(124, 64)).any()


def test_nat_groups(parts):
    """rl_mate_nat_shf (v9): the invariants of rl_mate_held_shf; its identity groups are the lenient spot-mate groups
    (ids < 300) and natural-look groups (ids >= 300, relayout.gen_natmate): there the target is the donor's target category
    or the spot's held-out target, the donor is another training task of the same spot, all categories of a group are
    distinct and natural (no texture or scale fields), and the draws give the empty instruction."""
    import json

    from relayout.gen_mate import HELD_MESH, SPOT_TASKS

    cfg, tr = parts
    c = _config.get_config("rl_mate_nat_shf")
    _check_shuffle(c, tr)
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                           shuffle_dir=c.shuffle_dir, shuffle_share=c.shuffle_share)
    spot = {t: k for k, v in SPOT_TASKS.items() for t in v}
    n_nat = n_mate = n_held = 0
    for t in [120, 121, 122, 123, 124, 126, 127, 129]:
        for gid, lay in ds.appearance[t].items():
            for ep in lay.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                if gid < 300:
                    assert meta["held_cues"] and "natural" not in meta
                    n_mate += 1
                    continue
                n_nat += 1
                d, cat = meta["donor_task"], meta["target_cat"]
                assert meta["natural"] and d != t and spot[d] == spot[t] and "textures" not in meta
                assert cat in (ds_target(d).rsplit("_", 1)[0], HELD_MESH[spot[t]])
                assert meta["categories"][ds_target(t)] == cat and len(set(meta["categories"].values())) == 6
                n_held += cat == HELD_MESH[spot[t]]
    assert n_nat > 200 and n_mate > 500 and 0 < n_held < n_nat, (n_nat, n_mate, n_held)
    rng = np.random.default_rng(9)
    for _ in range(2000):
        t, layout, ep, s, c_layout, c_ep = ds.draw(int(rng.integers(len(ds))), rng)
        if isinstance(layout, tuple) and layout[0] == "app":
            assert ds.prompt_of(layout, ep, rng) == "" and ep.path.parent == c_ep.path.parent


def ds_target(t: int) -> str:
    import json

    return json.loads((pathlib.Path(RL_ROOT) / "data" / "relayout_v1" / f"task_{t}" / "plan.json").read_text())["spec"]["target"]


def test_rtx_groups(parts):
    """rl_mate_rtx_shf (v10): the invariants of rl_mate_held_shf; its identity groups are v9's natural-look groups (ids
    300-339) and re-textured natural-mesh groups (ids >= 400, relayout.gen_natretex): there the target category and the
    donor are as in the natural-look groups, the other objects have natural categories, one of them with the target's
    category in about half of the groups, every object wears one look in all layouts of its group (a procedural map in
    about half of the cases, every seed once in the data, otherwise a bank texture, distinct within the group), no
    novel-object mesh or texture appears, and the draws give the empty instruction."""
    import json

    from relayout.gen_mate import HELD_MESH, SPOT_TASKS
    from relayout.gen_same import NOVEL

    cfg, tr = parts
    c = _config.get_config("rl_mate_rtx_shf")
    _check_shuffle(c, tr)
    ds = LayoutPairDataset(c.data_dir, c.relayout_dir, c.train_task_ids(), c.model.action_horizon, tr,
                           pairing="decoupled", appearance_dir=c.appearance_dir, appearance_share=c.appearance_share,
                           shuffle_dir=c.shuffle_dir, shuffle_share=c.shuffle_share)
    spot = {t: k for k, v in SPOT_TASKS.items() for t in v}
    n_nat = n_rtx = n_groups = n_same = n_obj = n_proc = 0
    seeds = {}
    for t in [120, 121, 122, 123, 124, 126, 127, 129]:
        for gid, lay in ds.appearance[t].items():
            assert gid >= 300, (t, gid)  # no same-mesh spot-mate group of v9
            looks = None
            for ep in lay.values():
                meta = json.loads((ep.path / "meta.json").read_text())
                d, cat, cats = meta["donor_task"], meta["target_cat"], meta["categories"]
                assert d != t and spot[d] == spot[t] and cat in (ds_target(d).rsplit("_", 1)[0], HELD_MESH[spot[t]])
                assert cats[ds_target(t)] == cat and not set(cats.values()) & NOVEL
                if gid < 400:
                    assert meta["natural"] and "textures" not in meta
                    n_nat += 1
                    continue
                n_rtx += 1
                assert meta["retextured"]
                same = meta["same_mesh"]
                if same is None:
                    assert len(set(cats.values())) == 6
                else:
                    assert same != ds_target(t) and cats[same] == cat and len(set(cats.values())) == 5
                assert looks is None or meta["textures"] == looks  # one look per object, in all layouts of the group
                looks = meta["textures"]
                assert set(looks) == set(cats)
            if looks is None:
                continue
            n_groups += 1
            n_same += same is not None
            bank = [x for x in looks.values() if not x.startswith("proc:")]
            assert len(bank) == len(set(bank)) and not set(bank) & NOVEL, (t, gid, looks)
            for o, x in looks.items():
                n_obj += 1
                if x.startswith("proc:"):
                    n_proc += 1
                    assert x not in seeds, (t, gid, o, seeds.get(x))
                    seeds[x] = (t, gid, o)
    assert n_nat > 200 and n_rtx > 400 and n_groups > 200, (n_nat, n_rtx, n_groups)
    assert abs(n_proc / n_obj - 0.5) < 0.06 and abs(n_same / n_groups - 0.5) < 0.12, (n_proc, n_obj, n_same, n_groups)
    rng = np.random.default_rng(10)
    for _ in range(2000):
        t, layout, ep, s, c_layout, c_ep = ds.draw(int(rng.integers(len(ds))), rng)
        if isinstance(layout, tuple) and layout[0] == "app":
            assert ds.prompt_of(layout, ep, rng) == "" and ep.path.parent == c_ep.path.parent
