"""M2 unit tests (CPU, dummy Gemma sizes; the SigLIP tower keeps its real size). Run:

  JAX_PLATFORMS=cpu python -m pytest -s code/contextflow/tests/test_contextflow.py
"""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from contextflow import config as _config
from contextflow.model import CAMERAS, CFObservation, ContextFlowConfig, merge_pretrained
from openpi.models import pi0

B, H, F, T = 2, 5, 8, 128


def _cfg(**kw) -> ContextFlowConfig:
    base = dict(paligemma_variant="dummy", action_expert_variant="dummy_lora", num_queries=32, comp_width=32, comp_heads=2,
                img_layers=1, vec_layers=1, action_horizon=H, max_token_len=16)
    base.update(kw)
    return ContextFlowConfig(**base)


def _randomize_adarms(m, seed=0):
    """The adaRMS modulation layers are zero-initialised (gate = 0), so a fresh model's action expert ignores the whole
    prefix. Give them random weights so that the tests can see information flow."""
    state = nnx.state(m)
    flat = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    r = np.random.default_rng(seed)
    for k, v in flat.items():
        if "_1/Dense_0" in k:
            flat[k] = jnp.asarray(r.normal(size=v.shape) * 0.1, v.dtype)
    state.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    nnx.update(m, state)
    return m


@pytest.fixture(scope="module")
def model():
    return _randomize_adarms(_cfg().create(jax.random.key(0)))


def _obs(seed=0, demo=True, demo_mask=True, frames=F):
    r = np.random.default_rng(seed)
    d = {
        "image": {c: r.integers(0, 255, (B, 224, 224, 3), dtype=np.uint8) for c in CAMERAS},
        "image_mask": {c: np.ones(B, bool) for c in CAMERAS},
        "tokens": r.integers(1, 1000, (B, 16)).astype(np.int32),
        "token_mask": np.array([[True] * 12 + [False] * 4] * B),
    }
    if demo:
        d["demo_images"] = {c: r.integers(0, 255, (B, frames, 224, 224, 3), dtype=np.uint8) for c in CAMERAS}
        d["demo_state"] = r.normal(size=(B, T, 8)).astype(np.float32)
        d["demo_actions"] = r.normal(size=(B, T, 7)).astype(np.float32)
        d["demo_mask"] = np.full(B, demo_mask)
    return CFObservation.from_dict(jax.tree.map(jnp.asarray, d))


def _actions(seed=1):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(B, H, 32)).astype(np.float32))


def test_compressor_outputs_128_tokens(model):
    tokens, mask = model.embed_demo(_obs())
    assert tokens.shape == (B, 128, 64) and mask.shape == (B, 128)  # 2 x 32 image + 32 state + 32 action tokens
    assert model.cfg.num_demo_tokens == 128


def test_attention_mask(model):
    obs = _obs()
    images = model._current_images(None, obs, train=False)
    tok, mask, ar = model.prefix(obs, images)
    sd, sc = 128, tok.shape[1] - 128
    assert sc == 512 + 16
    # suffix: noisy action tokens (first one starts a new segment)
    s_ar = jnp.array([True] + [False] * (H - 1))
    m = np.asarray(pi0.make_attn_mask(jnp.concatenate([mask, jnp.ones((B, H), bool)], 1), jnp.concatenate([ar, s_ar])))[0]
    demo, cur, act = slice(0, sd), slice(sd, sd + sc), slice(sd + sc, sd + sc + H)
    assert m[demo, demo].all(), "demo block is bidirectional"
    assert not m[demo, cur].any() and not m[demo, act].any(), "demo tokens must not see the current block or actions"
    valid = np.asarray(mask)[0][cur]
    assert m[cur, demo][valid].all(), "current block sees the demo"
    assert m[cur, cur][np.ix_(valid, valid)].all(), "current block is bidirectional"
    assert not m[cur, act].any(), "prefix never sees the action tokens"
    assert m[act, demo].all() and m[act, cur][:, valid].all() and m[act, act].all(), "actions see the whole prefix"
    assert not m[act, cur][:, ~valid].any() and not m[cur, cur][:, ~valid].any(), "padding is masked"


def test_demo_cache_independent_of_current_block_and_matches_full_pass(model):
    obs = _obs()
    kv, dmask = model.demo_cache(obs)
    # the cached demo KV equals the demo part of the full prefix pass
    images = model._current_images(None, obs, train=False)
    tok, mask, ar = model.prefix(obs, images)
    attn = pi0.make_attn_mask(mask, ar)
    _, kv_full = model.PaliGemma.llm([tok, None], mask=attn, positions=jnp.cumsum(mask, 1) - 1)
    np.testing.assert_allclose(np.asarray(kv[0], np.float32), np.asarray(kv_full[0][:, :, :128], np.float32), atol=2e-2)
    # sampling with the cache == sampling without it, and == a reference single full-prefix pass
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    a = model.sample_actions(jax.random.key(0), obs, noise=noise, num_steps=3)
    b = model.sample_actions(jax.random.key(0), obs, noise=noise, num_steps=3, cache=(kv, dmask))
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5)


def test_no_demo_mask_makes_content_irrelevant(model):
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    outs = [model.sample_actions(jax.random.key(0), _obs(demo_mask=False, seed=1), noise=noise, num_steps=2)]
    o2 = _obs(demo_mask=False, seed=1)
    r = np.random.default_rng(99)
    o2 = dataclasses.replace(
        o2, demo_images={c: jnp.asarray(r.integers(0, 255, v.shape, dtype=np.uint8)) for c, v in o2.demo_images.items()},
        demo_state=jnp.asarray(r.normal(size=o2.demo_state.shape) * 5, jnp.float32),
        demo_actions=jnp.asarray(r.normal(size=o2.demo_actions.shape) * 5, jnp.float32))
    outs.append(model.sample_actions(jax.random.key(0), o2, noise=noise, num_steps=2))
    assert np.array_equal(np.asarray(outs[0]), np.asarray(outs[1])), "masked demo content must not change the output"
    # and the content does matter when it is not masked
    on = model.sample_actions(jax.random.key(0), _obs(demo_mask=True, seed=1), noise=noise, num_steps=2)
    on2 = model.sample_actions(jax.random.key(0), dataclasses.replace(o2, demo_mask=jnp.ones(B, bool)), noise=noise, num_steps=2)
    assert not np.allclose(np.asarray(on), np.asarray(on2), atol=1e-6)
    # same for the training loss
    l1 = model.compute_loss(jax.random.key(5), _obs(demo_mask=False, seed=1), _actions())
    l2 = model.compute_loss(jax.random.key(5), o2, _actions())
    assert np.array_equal(np.asarray(l1), np.asarray(l2))


def test_padding_tokens_are_masked(model):
    obs = _obs()
    tokens = np.asarray(obs.tokens).copy()
    tokens[:, 12:] = 7  # padded positions
    o2 = dataclasses.replace(obs, tokens=jnp.asarray(tokens))
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    a = model.sample_actions(jax.random.key(0), obs, noise=noise, num_steps=2)
    b = model.sample_actions(jax.random.key(0), o2, noise=noise, num_steps=2)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)


def _group(path: str) -> str:
    if path.startswith("demo_img/"):
        return "demo siglip"
    if "PaliGemma/img" in path:
        return "siglip"
    if "PaliGemma/llm" in path:
        if "lora" in path:
            return "action expert (LoRA)"
        if re.search(r"_1(/|$)", path):
            return "action expert (base, frozen)"
        return "context expert"
    if "demo_" in path:
        return "compressors"
    return "action in/out/time projections"


import re  # noqa: E402


def test_freeze_scopes_and_param_counts(model):
    cfg = model.cfg
    state = nnx.state(model, nnx.Param)
    frozen = nnx.state(model, nnx.All(nnx.Param, cfg.get_freeze_filter()))
    flat = {"/".join(map(str, k)): v for k, v in traverse_util.flatten_dict(state.to_pure_dict()).items()}
    fro = {"/".join(map(str, k)) for k in traverse_util.flatten_dict(frozen.to_pure_dict())}
    counts: dict[str, list[int]] = {}
    for k, v in flat.items():
        g = _group(k)
        c = counts.setdefault(g, [0, 0])
        c[0 if k in fro else 1] += int(np.prod(v.shape))
    print("\nparameter counts (frozen, trainable) per part [dummy Gemma sizes, real SigLIP]:")
    for g, (f, t) in sorted(counts.items()):
        print(f"  {g:34s} frozen {f:>12,d}  trainable {t:>12,d}")
    assert counts["siglip"][1] == 0 and counts["siglip"][0] > 0
    assert counts["action expert (LoRA)"][0] == 0 and counts["action expert (LoRA)"][1] > 0
    assert counts["action expert (base, frozen)"][1] == 0 and counts["action expert (base, frozen)"][0] > 0
    assert counts["context expert"][0] == 0 and counts["context expert"][1] > 0
    assert counts["compressors"][0] == 0 and counts["compressors"][1] > 0


def test_real_size_param_counts():
    """Parameter counts of the real configuration (shapes only, nothing is allocated)."""
    for name, cfg in (("cf", ContextFlowConfig()), ("b0", _config.get_config("b0").model),
                      ("cf_a2_demo_siglip", _config.get_config("cf_a2_demo_siglip").model)):
        m = nnx.eval_shape(cfg.create, jax.random.key(0))
        state = nnx.state(m, nnx.Param)
        frozen = {"/".join(map(str, k)) for k in traverse_util.flatten_dict(nnx.state(m, nnx.All(nnx.Param, cfg.get_freeze_filter())).to_pure_dict())}
        counts: dict[str, list[int]] = {}
        for k, v in traverse_util.flatten_dict(state.to_pure_dict()).items():
            k = "/".join(map(str, k))
            c = counts.setdefault(_group(k), [0, 0])
            c[0 if k in frozen else 1] += int(np.prod(v.shape))
        print(f"\n{name}: parameters (frozen, trainable)")
        for g, (f, t) in sorted(counts.items()):
            print(f"  {g:34s} frozen {f / 1e6:>9.1f}M  trainable {t / 1e6:>9.1f}M")
        if name == "cf":
            assert counts["siglip"][1] == 0 and counts["context expert"][0] == 0 and counts["compressors"][0] == 0
            assert counts["action expert (LoRA)"][0] == 0 and counts["action expert (base, frozen)"][1] == 0
        if name == "cf_a2_demo_siglip":  # two SigLIPs of the same size, both trained
            assert counts["siglip"][0] == 0 and counts["demo siglip"] == [0, counts["siglip"][1]]


def test_variant_a_vs_b_context_expert_init():
    cfg_a, cfg_b = _cfg(ctx_init="random"), _cfg(ctx_init="pretrained")
    base_model = cfg_a.create(jax.random.key(11))  # stands in for pi05_base (different seed)
    base = nnx.state(base_model).to_pure_dict()
    flat = traverse_util.flatten_dict(base, sep="/")
    # pi05_base has neither LoRA nor compressor parameters
    base = traverse_util.unflatten_dict({k: v for k, v in flat.items() if "lora" not in k and "demo_" not in k}, sep="/")
    fresh = nnx.state(cfg_a.create(jax.random.key(22))).to_pure_dict()
    ffresh = traverse_util.flatten_dict(fresh, sep="/")
    fbase = traverse_util.flatten_dict(base, sep="/")
    res = {}
    for tag, cfg in (("A", cfg_a), ("B", cfg_b)):
        merged = traverse_util.flatten_dict(merge_pretrained(cfg, fresh, base), sep="/")
        ctx = [k for k in merged if cfg.is_random_ctx_param(k)] if tag == "A" else [
            k for k in merged if k.startswith("PaliGemma/llm/") and "/embedder/" not in k and not re.search(r"_1(/|$)", k)]
        assert ctx
        # norm scales are zero in every fresh init (identical by construction), so compare the weight matrices only
        same = [np.array_equal(np.asarray(merged[k]), np.asarray(fbase[k])) for k in ctx if not k.endswith("/scale")]
        res[tag] = all(same), not any(same)
        # always taken from pi05_base: embedder, SigLIP, action expert base weights, projections
        for k in merged:
            if k in fbase and k not in ctx:
                assert np.array_equal(np.asarray(merged[k]), np.asarray(fbase[k])), k
        # new modules keep their own init
        for k in merged:
            if "lora" in k or "demo_" in k:
                assert np.array_equal(np.asarray(merged[k]), np.asarray(ffresh[k])), k
    print("\nvariant A: context-expert layers equal pi05_base:", res["A"][0], "| variant B:", res["B"][0])
    assert res["B"][0] and res["A"][1]


def test_loss_finite_and_train_3_steps_save_reload(tmp_path):
    from contextflow import train as _train

    cfg = dataclasses.replace(_config.get_config("debug_cf"), checkpoint_base_dir=str(tmp_path), exp_name="t", num_train_steps=3,
                              save_interval=2)
    m = cfg.model.create(jax.random.key(0))
    loss = m.compute_loss(jax.random.key(1), _obs(), _actions(), train=True)
    assert loss.shape == (B, H) and np.isfinite(np.asarray(loss)).all()
    _train.main(cfg)
    ckpt = tmp_path / "debug_cf" / "t"
    steps = sorted(int(p.name) for p in ckpt.iterdir() if p.name.isdigit())
    assert steps and steps[-1] == 2, steps
    from openpi.models import model as _model

    params = _model.restore_params(ckpt / str(steps[-1]) / "params", dtype=jnp.float32)
    reloaded = cfg.model.load(params)
    assert reloaded.cfg.use_demo
    out = reloaded.sample_actions(jax.random.key(0), _obs(), num_steps=2)
    assert np.isfinite(np.asarray(out)).all()


def test_baseline_b0_loss_and_no_demo_path():
    cfg = _config.get_config("debug_b0").model
    m = cfg.create(jax.random.key(0))
    obs = _obs(demo=False)
    loss = m.compute_loss(jax.random.key(1), obs, _actions(), train=True)
    assert np.isfinite(np.asarray(loss)).all()
    out = m.sample_actions(jax.random.key(0), obs, num_steps=2)
    assert out.shape == (B, H, 32)
    assert cfg.get_freeze_filter() is nnx.Nothing  # B0 trains everything


def test_continuous_state_token_reaches_actions():
    m = _randomize_adarms(_cfg(continuous_state=True, freeze_siglip=False).create(jax.random.key(0)))
    # state_proj is zero-free (random init) and the state token is a suffix token that the actions can see
    o1 = dataclasses.replace(_obs(), state=jnp.zeros((B, 32)))
    o2 = dataclasses.replace(o1, state=jnp.ones((B, 32)))
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    a = m.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2)
    b = m.sample_actions(jax.random.key(0), o2, noise=noise, num_steps=2)
    assert a.shape == (B, H, 32) and float(jnp.abs(a - b).max()) > 1e-6
    loss = m.compute_loss(jax.random.key(1), o1, _actions())
    assert loss.shape == (B, H) and bool(jnp.isfinite(loss).all())
    # cached demo path equals the uncached one
    kv = m.demo_cache(o1)
    c = m.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2, cache=kv)
    np.testing.assert_allclose(np.asarray(a), np.asarray(c), atol=1e-5)


def test_demo_siglip_separate_pretrained_and_trained():
    """demo_siglip: the demo frames have their own SigLIP (demo_img) with the shapes of PaliGemma/img; it is initialised
    from pi05_base's SigLIP, trainable (frozen only with freeze_siglip), and the loss gradient reaches it."""
    cfg = _cfg(continuous_state=True, freeze_siglip=False, demo_siglip=True, demo_frames=2)
    m = _randomize_adarms(cfg.create(jax.random.key(0)))
    fresh = nnx.state(m).to_pure_dict()
    flat = traverse_util.flatten_dict(fresh, sep="/")
    img = {k[len("PaliGemma/img/"):]: v for k, v in flat.items() if k.startswith("PaliGemma/img/")}
    dimg = {k[len("demo_img/"):]: v for k, v in flat.items() if k.startswith("demo_img/")}
    assert img and {k: v.shape for k, v in dimg.items()} == {k: v.shape for k, v in img.items()}

    def keys(filt):
        return {"/".join(map(str, k)) for k in traverse_util.flatten_dict(nnx.state(m, filt).to_pure_dict())}

    dkeys = {"demo_img/" + k for k in dimg}
    assert dkeys <= keys(cfg.trainable_filter())
    assert dkeys <= keys(nnx.All(nnx.Param, dataclasses.replace(cfg, freeze_siglip=True).get_freeze_filter()))

    # pi05_base stand-in (other seed, no demo_img / LoRA / compressors): both SigLIPs start from its PaliGemma/img
    base_flat = traverse_util.flatten_dict(nnx.state(_cfg(continuous_state=True).create(jax.random.key(11))).to_pure_dict(),
                                           sep="/")
    base = traverse_util.unflatten_dict({k: v for k, v in base_flat.items() if "lora" not in k and "demo_" not in k}, sep="/")
    merged = traverse_util.flatten_dict(merge_pretrained(cfg, fresh, base), sep="/")
    for k in img:
        assert np.array_equal(np.asarray(merged["demo_img/" + k]), np.asarray(base_flat["PaliGemma/img/" + k])), k
        assert np.array_equal(np.asarray(merged["PaliGemma/img/" + k]), np.asarray(base_flat["PaliGemma/img/" + k])), k
    assert not np.array_equal(np.asarray(dimg["embedding/kernel"]), np.asarray(base_flat["PaliGemma/img/embedding/kernel"]))

    # no stop_gradient on the demo path: the demo SigLIP gets a gradient
    obs = dataclasses.replace(_obs(frames=2), state=jnp.zeros((B, 32)))
    grads = nnx.grad(lambda mod: jnp.mean(mod.compute_loss(jax.random.key(1), obs, _actions())),
                     argnums=nnx.DiffState(0, cfg.trainable_filter()))(m)
    g = traverse_util.flatten_dict(grads.to_pure_dict(), sep="/")
    gmax = max(float(jnp.abs(v).max()) for k, v in g.items() if k.startswith("demo_img/"))
    print(f"\nmax |grad| on demo_img: {gmax:.3e}")
    assert np.isfinite(gmax) and gmax > 0


def test_paper_variant_shapes():
    from openpi.models import gemma as g

    c = g.get_config("gemma_2b_mlp4096")
    assert (c.width, c.mlp_dim, c.depth) == (2048, 4096, 18) and g.get_config("gemma_2b").mlp_dim == 16_384
