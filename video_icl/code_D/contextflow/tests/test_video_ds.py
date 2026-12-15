"""Machine D unit tests (GOAL_D.md 5): vid_a_ds / vid_b_ds = vid_a / vid_b with a separate SigLIP for the demo frames
(demo_img). CPU, dummy Gemma sizes for the small model (both SigLIPs keep their real size). Run with all other tests:

  source $VID/env_D.sh; cd $VID/code_D
  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests
"""

from __future__ import annotations

import dataclasses
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from contextflow import config as _config
from contextflow.model import VIDEO_CAMERA, merge_pretrained
from contextflow.tests.test_video import HELD, _actions, _randomize_adarms, _vcfg, _vobs

PAIRS = (("vid_a", "vid_a_ds"), ("vid_b", "vid_b_ds"))


def _flat(tree) -> dict:
    return {"/".join(map(str, k)): v for k, v in traverse_util.flatten_dict(tree).items()}


def _randomize(m, seed=0):
    """test_video._randomize_adarms, plus random weights for demo_img's zero-initialised output projection (a fresh
    SigLIP outputs zeros for every image; the real models load pi05_base's trained SigLIP)."""
    _randomize_adarms(m, seed)
    state = nnx.state(m)
    flat = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    k = "demo_img/head/kernel"
    flat[k] = jnp.asarray(np.random.default_rng(seed + 1).normal(size=flat[k].shape) * 0.02, flat[k].dtype)
    state.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    nnx.update(m, state)
    return m


@pytest.fixture(scope="module")
def dsmodel():
    return _randomize(_vcfg(demo_siglip=True).create(jax.random.key(0)))


def test_real_size_counts_ds():
    """Shapes only: two SigLIPs of 414.8M each, both trained; still 64 demo tokens; no state / action compressors; and
    vid_x_ds = vid_x plus demo_img (same other parameters, same trainable set, same training config)."""
    for base_name, name in PAIRS:
        base, cfg = _config.get_config(base_name), _config.get_config(name)
        assert dataclasses.replace(cfg, name=base_name, model=dataclasses.replace(cfg.model, demo_siglip=False)) == base
        assert cfg.model.demo_siglip and not base.model.demo_siglip and cfg.lock_dir == base.lock_dir
        assert str(cfg.checkpoint_dir).endswith(f"video_icl/outputs/checkpoints/{name}/run")
        shapes, trainable = {}, {}
        for n, c in ((base_name, base), (name, cfg)):
            m = nnx.eval_shape(c.model.create, jax.random.key(0))
            shapes[n] = {k: v.shape for k, v in _flat(nnx.state(m, nnx.Param).to_pure_dict()).items()}
            trainable[n] = set(_flat(nnx.state(m, c.trainable_filter).to_pure_dict()))
            graphdef, state = nnx.split(m)
            tok = jax.eval_shape(lambda st: nnx.merge(graphdef, st).embed_demo(_vobs(frames=16))[0], state)
            assert c.model.num_demo_tokens == 64 and tok.shape == (2, 64, 2048), (n, tok.shape)
        s, tr = shapes[name], trainable[name]
        img = {k[len("PaliGemma/img/"):]: v for k, v in s.items() if k.startswith("PaliGemma/img/")}
        dimg = {k[len("demo_img/"):]: v for k, v in s.items() if k.startswith("demo_img/")}
        assert img and dimg == img, "demo_img has the shapes of PaliGemma/img"
        n_img, n_dimg = (sum(int(np.prod(v)) for v in d.values()) for d in (img, dimg))
        assert round(n_img / 1e6, 1) == round(n_dimg / 1e6, 1) == 414.8, (n_img, n_dimg)
        assert {k for k in s if k.startswith(("PaliGemma/img/", "demo_img/"))} <= tr, "both SigLIPs are trained"
        assert not any(k.startswith(("demo_state_comp", "demo_action_comp")) for k in s), "no state / action compressor"
        extra = set(s) - set(shapes[base_name])
        assert extra == {"demo_img/" + k for k in dimg} and set(shapes[base_name]) <= set(s)
        assert all(s[k] == v for k, v in shapes[base_name].items()), "the other parameters are unchanged"
        assert tr == trainable[base_name] | extra, "the trainable set only gains demo_img"
        n_tr = lambda n: sum(int(np.prod(shapes[n][k])) for k in trainable[n])  # noqa: E731
        print(f"\n{name}: SigLIP {n_img / 1e6:.1f}M + demo SigLIP {n_dimg / 1e6:.1f}M, both trainable ({len(dimg)} tensors "
              f"each); trainable {n_tr(base_name) / 1e6:.1f}M ({base_name}) -> {n_tr(name) / 1e6:.1f}M; 64 demo tokens")


def test_demo_token_gradient_only_on_demo_img(dsmodel):
    """The gradient of the demo tokens alone is non-zero on demo_img and exactly zero on PaliGemma/img; the current
    images give PaliGemma/img its gradient and nothing to demo_img; demo_siglip_grad has no effect with demo_siglip."""
    obs = _vobs()

    def grads(m, fn):
        return _flat(nnx.grad(fn, argnums=nnx.DiffState(0, nnx.Param))(m, obs).to_pure_dict())

    def split(g):
        return ({k: v for k, v in g.items() if k.startswith("demo_img/")},
                {k: v for k, v in g.items() if k.startswith("PaliGemma/img/")})

    demo_only = lambda m, o: jnp.sum(m.embed_demo(o)[0].astype(jnp.float32))  # noqa: E731
    g_demo, g_img = split(grads(dsmodel, demo_only))
    n_demo = float(optax.global_norm(g_demo))
    nonzero = sum(bool(jnp.any(v != 0)) for v in g_demo.values())
    print(f"\n|d sum(demo tokens) / d demo_img| = {n_demo:.4g} ({nonzero}/{len(g_demo)} tensors non-zero); "
          f"PaliGemma/img: {sum(bool(jnp.any(v != 0)) for v in g_img.values())}/{len(g_img)} tensors non-zero")
    assert len(g_demo) == len(g_img) == 23 and np.isfinite(n_demo) and n_demo > 0
    assert bool(jnp.any(g_demo["demo_img/embedding/kernel"] != 0)), "the gradient goes through the whole demo tower"
    assert all(not bool(jnp.any(v != 0)) for v in g_img.values()), "PaliGemma/img gets no gradient from the demo path"

    def current_only(m, o):
        return jnp.sum(m.embed_current(o, m._current_images(None, o, train=False))[0].astype(jnp.float32))

    c_demo, c_img = split(grads(dsmodel, current_only))
    assert all(not bool(jnp.any(v != 0)) for v in c_demo.values()), "the current images never reach demo_img"
    assert float(optax.global_norm(c_img)) > 0

    # demo_siglip_grad=False changes nothing when demo_siglip is on (same init, same randomisation, same gradient)
    off = _randomize(_vcfg(demo_siglip=True, demo_siglip_grad=False).create(jax.random.key(0)))
    o_demo, o_img = split(grads(off, demo_only))
    assert all(np.array_equal(np.asarray(o_demo[k]), np.asarray(g_demo[k])) for k in g_demo)
    assert all(not bool(jnp.any(v != 0)) for v in o_img.values())

    # the training loss reaches both towers, and demo_img is in the trainable set of the debug config
    loss = lambda m, o: jnp.mean(m.compute_loss(jax.random.key(5), o, _actions(), train=False))  # noqa: E731
    l_demo, l_img = split(grads(dsmodel, loss))
    assert float(optax.global_norm(l_demo)) > 0 and float(optax.global_norm(l_img)) > 0
    cfg = _config.get_config("debug_vid_ds")
    m = nnx.eval_shape(cfg.model.create, jax.random.key(0))
    assert {k for k in _flat(nnx.state(m, nnx.Param).to_pure_dict()) if k.startswith("demo_img/")} <= set(
        _flat(nnx.state(m, cfg.trainable_filter).to_pure_dict()))

    # without demo_siglip the model is A's: same random init of every shared parameter (demo_img is created last)
    a = _flat(nnx.state(_vcfg().create(jax.random.key(0)), nnx.Param).to_pure_dict())
    d = _flat(nnx.state(_vcfg(demo_siglip=True).create(jax.random.key(0)), nnx.Param).to_pure_dict())
    assert set(d) - set(a) == {k for k in d if k.startswith("demo_img/")} and set(a) <= set(d)
    assert all(np.array_equal(np.asarray(a[k]), np.asarray(d[k])) for k in a)


def test_merge_pretrained_demo_img_from_checkpoint_siglip():
    """After merge_pretrained, demo_img equals the pi05_base checkpoint's PaliGemma/img tensor by tensor (real sizes;
    the model side is shapes only), and so does PaliGemma/img."""
    from openpi.models import model as _model

    ckpt = _model.restore_params(_config.PI05_BASE, restore_type=np.ndarray)
    ck = _flat(ckpt)
    ck_img = {k[len("PaliGemma/img/"):]: v for k, v in ck.items() if k.startswith("PaliGemma/img/")}
    assert len(ck_img) == 23
    for _, name in PAIRS:
        cfg = _config.get_config(name)
        m = nnx.eval_shape(cfg.model.create, jax.random.key(0))
        merged = _flat(merge_pretrained(cfg.model, nnx.state(m).to_pure_dict(), ckpt))
        dimg = {k[len("demo_img/"):]: v for k, v in merged.items() if k.startswith("demo_img/")}
        assert set(dimg) == set(ck_img)
        for k, v in ck_img.items():
            for got in (dimg[k], merged["PaliGemma/img/" + k]):
                assert isinstance(got, np.ndarray), (name, k)  # taken from the checkpoint, not left at its init
                assert got.shape == v.shape and np.array_equal(got, np.asarray(v).astype(got.dtype)), (name, k)
        print(f"\n{name}: demo_img = pi05_base PaliGemma/img for all {len(dimg)} tensors "
              f"(checkpoint dtype {next(iter(ck_img.values())).dtype}, model dtype {next(iter(dimg.values())).dtype})")


def test_masked_demo_content_irrelevant_ds(dsmodel):
    noise = jax.random.normal(jax.random.key(3), (2, 5, 32))
    o1 = _vobs(demo_mask=False, seed=1)
    r = np.random.default_rng(99)
    o2 = dataclasses.replace(o1, demo_images={VIDEO_CAMERA: jnp.asarray(r.integers(0, 255, o1.demo_images[VIDEO_CAMERA].shape, dtype=np.uint8))})
    a = dsmodel.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2)
    b = dsmodel.sample_actions(jax.random.key(0), o2, noise=noise, num_steps=2)
    assert np.array_equal(np.asarray(a), np.asarray(b)), "masked demo content must not change the output"
    l1 = dsmodel.compute_loss(jax.random.key(5), o1, _actions())
    l2 = dsmodel.compute_loss(jax.random.key(5), o2, _actions())
    assert np.array_equal(np.asarray(l1), np.asarray(l2))
    # the content matters when the demo is not masked (it goes through demo_img)
    on1 = dsmodel.sample_actions(jax.random.key(0), dataclasses.replace(o1, demo_mask=jnp.ones(2, bool)), noise=noise, num_steps=2)
    on2 = dsmodel.sample_actions(jax.random.key(0), dataclasses.replace(o2, demo_mask=jnp.ones(2, bool)), noise=noise, num_steps=2)
    assert not np.allclose(np.asarray(on1), np.asarray(on2), atol=1e-6)
    c = dsmodel.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2, cache=dsmodel.demo_cache(o1))
    np.testing.assert_allclose(np.asarray(a), np.asarray(c), atol=1e-5)


def test_debug_vid_ds_train_save_reload_and_policy(tmp_path):
    from contextflow import policy as _policy
    from contextflow import train as _train
    from openpi.models import model as _model

    cfg = dataclasses.replace(_config.get_config("debug_vid_ds"), checkpoint_base_dir=str(tmp_path), exp_name="t",
                              num_train_steps=3, save_interval=2)
    _train.main(cfg)
    ckpt = tmp_path / "debug_vid_ds" / "t"
    steps = sorted(int(p.name) for p in ckpt.iterdir() if p.name.isdigit())
    assert steps and steps[-1] == 2, steps
    written = json.loads((ckpt / "train_config.json").read_text().splitlines()[-1])
    assert written["model"]["demo_siglip"] is True and written["model"]["num_demo_tokens"] == 64
    params = _model.restore_params(ckpt / "2" / "params", dtype=jnp.float32)
    assert jax.tree.map(np.shape, params["demo_img"]) == jax.tree.map(np.shape, params["PaliGemma"]["img"])
    assert "demo_state_comp" not in params and "demo_action_comp" not in params
    reloaded = cfg.model.load(params)
    out = reloaded.sample_actions(jax.random.key(0), _vobs(frames=16), num_steps=2)
    assert np.isfinite(np.asarray(out)).all()

    # evaluation policy (as in eval_libero): --demo human / human_mismatch / none, with and without the instruction
    r = np.random.default_rng(0)
    img = r.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    state = r.normal(size=8).astype(np.float32)
    want = {"human": "libero_spatial/task03/demo_00", "human_mismatch": "libero_spatial/task08/demo_00", "none": None}
    for mode, src in want.items():
        pol = _policy.ContextFlowPolicy("debug_vid_ds", str(ckpt / "2"), demo=mode, no_prompt=True)
        assert pol.mc.demo_siglip
        pol.set_task(*HELD["S1"])
        assert pol.demo_info.get("ego_video") == src and pol.demo_info["no_prompt"] is True, pol.demo_info
        for no_prompt in (True, False):
            pol.no_prompt = no_prompt
            actions, _ = pol.infer(img, img, state, "pick up the black bowl on the cookie box and place it on the plate")
            assert actions.shape == (5, 7) and np.isfinite(actions).all(), (mode, no_prompt)


def _training_dataset(name: str, monkeypatch):
    """The CFDataset and loader arguments that contextflow.train builds for config `name` with --seed 42 (the torch
    loader is replaced by a stub that only records them)."""
    from contextflow import train as _train

    got = {}

    class _Stub:
        def __init__(self, dataset, **kw):
            got["dataset"], got["kw"] = dataset, kw

    monkeypatch.setattr(_train._data_loader, "TorchDataLoader", _Stub)
    _train.CFDataLoader(dataclasses.replace(_config.get_config(name), exp_name="s42", seed=42), None)
    return got["dataset"], got["kw"]


def test_same_training_data_as_control(monkeypatch):
    """Seed 42: vid_a_ds / vid_b_ds get exactly the training samples of vid_a / vid_b. The first 200 samples in training
    order have the same task, frame, LIBERO-Ego video and instruction dropout, and identical arrays."""
    for base_name, name in PAIRS:
        (ds0, kw0), (ds1, kw1) = _training_dataset(base_name, monkeypatch), _training_dataset(name, monkeypatch)
        assert {k: v for k, v in kw0.items() if k != "sampler"} == {k: v for k, v in kw1.items() if k != "sampler"}
        assert kw0["seed"] == 42 and kw0["local_batch_size"] == 32 and ds0.seed == ds1.seed == 42
        order0, order1 = list(iter(kw0["sampler"]))[:200], list(iter(kw1["sampler"]))[:200]
        assert order0 == order1 and len(ds0) == len(ds1)
        rows = []
        for i in order0:
            meta = []
            for ds in (ds0, ds1):
                rng, j = ds.rng(i)  # the draws of CFDataset.__getitem__, in its order
                t, e, s = (int(x) for x in ds.index[j])
                drop = bool(rng.random() < ds.prompt_dropout)
                video = ds.demo_choice(t, e, rng)
                meta.append((t, e, s, drop, str(video.relative_to(video.parents[2]))))
                x = ds[i]  # the training sample itself agrees with these draws
                ep = ds.episodes[(t, e)]
                cur = [ds.transform.current(ep.load("top_image")[s], ep.load("wrist_image")[s], ds.state[(t, e)][s], p)
                       for p in ("", ep.prompt)]
                assert not np.array_equal(cur[0]["tokens"], cur[1]["tokens"])
                assert np.array_equal(x["tokens"], cur[0 if drop else 1]["tokens"]), (name, i)
                with np.load(video) as z:
                    assert np.array_equal(x["demo_images"][VIDEO_CAMERA], z["frames16"]), (name, i)
                meta.append(x)
            (m0, x0, m1, x1) = meta
            assert m0 == m1, (base_name, name, i, m0, m1)
            f0, f1 = traverse_util.flatten_dict(x0), traverse_util.flatten_dict(x1)
            assert set(f0) == set(f1) and all(np.array_equal(np.asarray(f0[k]), np.asarray(f1[k])) for k in f0), (name, i)
            rows.append(m0)
        print(f"\n{base_name} vs {name}, seed 42, first 200 training samples identical: {len({r[0] for r in rows})} tasks, "
              f"{len({r[4] for r in rows})} distinct videos, instruction dropped in {sum(r[3] for r in rows)}; "
              f"first 3 (task, episode, frame, dropped, video): {rows[:3]}")
