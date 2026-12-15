"""video_icl M2 unit tests (GOAL.md 6.4), CPU, dummy Gemma sizes (SigLIP keeps its real size). Run with the original
tests:

  source $VID/env.sh; cd $VID/code
  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CAMERAS, VIDEO_CAMERA, CFObservation, ContextFlowConfig
from openpi.models import pi0
import openpi.shared.nnx_utils as nnx_utils

B, H, F = 2, 5, 4  # batch, action horizon, demo frames of the small test model (the real configs use 16)
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}


def _vcfg(**kw) -> ContextFlowConfig:
    base = dict(paligemma_variant="dummy", action_expert_variant="dummy_lora", num_queries=8, comp_width=32, comp_heads=2,
                img_layers=1, vec_layers=1, action_horizon=H, max_token_len=16, continuous_state=True,
                freeze_siglip=False, demo_modalities=("image",), demo_cameras=(VIDEO_CAMERA,), demo_image_queries=64,
                demo_frames=F, demo_siglip_grad=True)
    base.update(kw)
    return ContextFlowConfig(**base)


def _randomize_adarms(m, seed=0):
    """As in test_contextflow: the zero-initialised adaRMS gates would make the action expert ignore the prefix. Also
    the SigLIP output projection (img/head) is zero-initialised, so a fresh SigLIP outputs zeros for every image; give it
    random weights so that the demo pixels matter (the real models load pi05_base's trained SigLIP)."""
    state = nnx.state(m)
    flat = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    r = np.random.default_rng(seed)
    for k, v in flat.items():
        if "_1/Dense_0" in k or k == "PaliGemma/img/head/kernel":
            flat[k] = jnp.asarray(r.normal(size=v.shape) * (0.02 if "img/head" in k else 0.1), v.dtype)
    state.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    nnx.update(m, state)
    return m


@pytest.fixture(scope="module")
def vmodel():
    return _randomize_adarms(_vcfg().create(jax.random.key(0)))


def _vobs(seed=0, demo_mask=True, frames=F):
    r = np.random.default_rng(seed)
    d = {
        "image": {c: r.integers(0, 255, (B, 224, 224, 3), dtype=np.uint8) for c in CAMERAS},
        "image_mask": {c: np.ones(B, bool) for c in CAMERAS},
        "tokens": r.integers(1, 1000, (B, 16)).astype(np.int32),
        "token_mask": np.array([[True] * 12 + [False] * 4] * B),
        "state": r.normal(size=(B, 32)).astype(np.float32),
        "demo_images": {VIDEO_CAMERA: r.integers(0, 255, (B, frames, 224, 224, 3), dtype=np.uint8)},
        "demo_mask": np.full(B, demo_mask),
    }
    return CFObservation.from_dict(jax.tree.map(jnp.asarray, d))


def _actions(seed=1):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(B, H, 32)).astype(np.float32))


def _flat_params(m) -> dict:
    return {"/".join(map(str, k)): v for k, v in traverse_util.flatten_dict(nnx.state(m, nnx.Param).to_pure_dict()).items()}


def test_demo_tokens_64(vmodel):
    # the four real configs (shapes only): 64 demo tokens from one 16-frame stream, image compressor only
    for name in ("vid_a", "vid_b", "vid_a_robot", "vid_b_robot"):
        cfg = _config.get_config(name)
        mc = cfg.model
        assert mc.num_demo_tokens == 64 and mc.demo_frames == 16 and tuple(mc.demo_cameras) == (VIDEO_CAMERA,)
        assert mc.demo_siglip_grad and not mc.freeze_siglip and mc.action_expert_variant == "gemma_300m_lora"
        assert (mc.img_layers, mc.image_queries, mc.comp_width, mc.comp_heads) == (4, 64, 1024, 16)
        assert cfg.prompt_dropout == 0.5 and cfg.ema_decay is None and cfg.num_train_steps == 20_000 and cfg.batch_size == 32
        assert cfg.checkpoint_base_dir.endswith("video_icl/outputs/checkpoints") and cfg.data_dir.endswith("contextflow_pi05/data/libero4")
        m = nnx.eval_shape(mc.create, jax.random.key(0))
        flat = _flat_params(m)
        assert not any("demo_state_comp" in k or "demo_action_comp" in k for k in flat), name
        assert flat["demo_image_comp/query"].shape == (64, 1024) and flat["demo_image_comp/pos"].shape == (16, 1024)
        assert flat["demo_image_comp/cam"].shape == (1, 1024)
        assert flat["demo_image_comp/layers/l3/cross/q/kernel"].shape == (1024, 1024) and "demo_image_comp/layers/l4/up/bias" not in flat
        graphdef, state = nnx.split(m)
        obs = _vobs(frames=16)
        tok = jax.eval_shape(lambda st: nnx.merge(graphdef, st).embed_demo(obs)[0], state)
        assert tok.shape == (B, 64, 2048), (name, tok.shape)
    assert _config.get_config("vid_a").model.paligemma_variant == "gemma_2b_mlp4096" and _config.get_config("vid_a").model.continuous_state
    assert _config.get_config("vid_b").model.paligemma_variant == "gemma_2b" and not _config.get_config("vid_b").model.continuous_state
    assert _config.get_config("vid_a").model.ctx_init == "random" and _config.get_config("vid_b").model.ctx_init == "pretrained"
    assert {_config.get_config(n).demo_source for n in ("vid_a", "vid_b")} == {"human"}
    assert {_config.get_config(n).demo_source for n in ("vid_a_robot", "vid_b_robot")} == {"robot_video"}
    # the small model
    tokens, mask = vmodel.embed_demo(_vobs())
    assert tokens.shape[:2] == (B, 64) and mask.shape == (B, 64) and vmodel.cfg.num_demo_tokens == 64


def test_attention_mask_video(vmodel):
    obs = _vobs()
    images = vmodel._current_images(None, obs, train=False)
    tok, mask, ar = vmodel.prefix(obs, images)
    sd, sc = 64, tok.shape[1] - 64
    assert sc == 512 + 16
    # suffix: continuous state token + H noisy action tokens (state and first action start new segments)
    s_tok, s_mask, s_ar, _ = vmodel._embed_actions(_actions(), jnp.full((B,), 0.5), obs.state)
    m = np.asarray(pi0.make_attn_mask(jnp.concatenate([mask, s_mask], 1), jnp.concatenate([ar, s_ar])))[0]
    demo, cur, suf = slice(0, sd), slice(sd, sd + sc), slice(sd + sc, sd + sc + 1 + H)
    act = slice(sd + sc + 1, sd + sc + 1 + H)
    assert m[demo, demo].all(), "demo block is bidirectional"
    assert not m[demo, cur].any() and not m[demo, suf].any(), "demo tokens must not see the current block or actions"
    valid = np.asarray(mask)[0][cur]
    assert m[cur, demo][valid].all(), "current block sees the demo"
    assert m[cur, cur][np.ix_(valid, valid)].all(), "current block is bidirectional"
    assert not m[cur, suf].any(), "prefix never sees the state / action tokens"
    assert m[act, demo].all() and m[act, cur][:, valid].all() and m[act, suf].all(), "actions see everything"
    assert not m[act, cur][:, ~valid].any() and not m[cur, cur][:, ~valid].any(), "padding is masked"
    # a masked demo is invisible to every token
    tok2, mask2, ar2 = vmodel.prefix(_vobs(demo_mask=False), images)
    m2 = np.asarray(pi0.make_attn_mask(jnp.concatenate([mask2, s_mask], 1), jnp.concatenate([ar2, s_ar])))[0]
    assert not m2[sd:, demo].any()


def test_masked_demo_content_irrelevant_video(vmodel):
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    o1 = _vobs(demo_mask=False, seed=1)
    r = np.random.default_rng(99)
    o2 = dataclasses.replace(o1, demo_images={VIDEO_CAMERA: jnp.asarray(r.integers(0, 255, o1.demo_images[VIDEO_CAMERA].shape, dtype=np.uint8))})
    a = vmodel.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2)
    b = vmodel.sample_actions(jax.random.key(0), o2, noise=noise, num_steps=2)
    assert np.array_equal(np.asarray(a), np.asarray(b)), "masked demo content must not change the output"
    l1 = vmodel.compute_loss(jax.random.key(5), o1, _actions())
    l2 = vmodel.compute_loss(jax.random.key(5), o2, _actions())
    assert np.array_equal(np.asarray(l1), np.asarray(l2))
    # the content matters when the demo is not masked
    on1 = vmodel.sample_actions(jax.random.key(0), dataclasses.replace(o1, demo_mask=jnp.ones(B, bool)), noise=noise, num_steps=2)
    on2 = vmodel.sample_actions(jax.random.key(0), dataclasses.replace(o2, demo_mask=jnp.ones(B, bool)), noise=noise, num_steps=2)
    assert not np.allclose(np.asarray(on1), np.asarray(on2), atol=1e-6)
    # cached demo KV gives the same actions as the uncached pass
    c = vmodel.sample_actions(jax.random.key(0), o1, noise=noise, num_steps=2, cache=vmodel.demo_cache(o1))
    np.testing.assert_allclose(np.asarray(a), np.asarray(c), atol=1e-5)


def _siglip_grads(model, fn, obs):
    siglip = nnx.All(nnx.Param, nnx_utils.PathRegex(".*PaliGemma/img.*"))
    return nnx.grad(fn, argnums=nnx.DiffState(0, siglip))(model, obs)


def test_demo_siglip_grad():
    on = _randomize_adarms(_vcfg(demo_siglip_grad=True).create(jax.random.key(0)))
    off = _randomize_adarms(_vcfg(demo_siglip_grad=False).create(jax.random.key(0)))
    obs = _vobs()
    # gradient of the demo tokens alone: only the demo path can carry it
    demo_only = lambda m, o: jnp.sum(m.embed_demo(o)[0].astype(jnp.float32))  # noqa: E731
    g_on = float(optax.global_norm(_siglip_grads(on, demo_only, obs)))
    g_off = float(optax.global_norm(_siglip_grads(off, demo_only, obs)))
    print(f"\n|d sum(demo tokens) / d SigLIP|: demo_siglip_grad on {g_on:.4g}, off {g_off:.4g}")
    assert g_on > 0 and np.isfinite(g_on) and g_off == 0.0
    # in the training loss the demo path adds to SigLIP's gradient (the current images give the rest)
    loss = lambda m, o: jnp.mean(m.compute_loss(jax.random.key(5), o, _actions(), train=False))  # noqa: E731
    gd_on, gd_off = _siglip_grads(on, loss, obs), _siglip_grads(off, loss, obs)
    l_on, l_off = float(optax.global_norm(gd_on)), float(optax.global_norm(gd_off))
    diff = float(optax.global_norm(jax.tree.map(lambda a, b: a - b, gd_on, gd_off)))
    print(f"|d loss / d SigLIP|: on {l_on:.4g}, off {l_off:.4g}, |on - off| {diff:.4g}")
    assert l_off > 0 and diff > 0
    # the trainable filter of the video configs includes SigLIP (it is trained)
    m = nnx.eval_shape(_config.get_config("vid_a").model.create, jax.random.key(0))
    trainable = nnx.state(m, _config.get_config("vid_a").trainable_filter)
    assert any("PaliGemma/img" in "/".join(map(str, k)) for k in traverse_util.flatten_dict(trainable.to_pure_dict()))


def test_train_3_steps_save_reload_and_policy_modes(tmp_path):
    from contextflow import policy as _policy
    from contextflow import train as _train
    from openpi.models import model as _model

    cfg = dataclasses.replace(_config.get_config("debug_vid"), checkpoint_base_dir=str(tmp_path), exp_name="t",
                              num_train_steps=3, save_interval=2)
    _train.main(cfg)
    ckpt = tmp_path / "debug_vid" / "t"
    steps = sorted(int(p.name) for p in ckpt.iterdir() if p.name.isdigit())
    assert steps and steps[-1] == 2, steps
    written = json.loads((ckpt / "train_config.json").read_text().splitlines()[-1])
    assert written["demo_source"] == "human" and written["prompt_dropout"] == 0.5 and written["model"]["num_demo_tokens"] == 64
    params = _model.restore_params(ckpt / "2" / "params", dtype=jnp.float32)
    assert params["demo_image_comp"]["pos"].shape[0] == 16 and "demo_state_comp" not in params
    reloaded = cfg.model.load(params)
    out = reloaded.sample_actions(jax.random.key(0), _vobs(frames=16), num_steps=2)
    assert np.isfinite(np.asarray(out)).all()

    # evaluation policy: every demo mode of a video model picks the right demonstration
    ego = cfg.ego_frames_dir
    r = np.random.default_rng(0)
    img = r.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    state = r.normal(size=8).astype(np.float32)
    expect = {  # (mode, demo_index) on S1 -> source
        ("human", 0): "libero_spatial/task03/demo_00", ("human", 2): "libero_spatial/task03/demo_02",
        ("human_mismatch", 0): "libero_spatial/task08/demo_00", ("robot_video", 0): 1278, ("robot_video_mismatch", 0): 1280,
        ("none", 0): None,
    }
    tasks = _policy.TaskInfo()
    for (mode, k), src in expect.items():
        pol = _policy.ContextFlowPolicy("debug_vid", str(ckpt / "2"), demo=mode, demo_index=k, no_prompt=True)
        pol.set_task(*HELD["S1"])
        info = pol.demo_info
        if mode.startswith("human"):
            assert info["ego_video"] == src and info["demo_index"] == k
            want = np.load(f"{ego}/{src}.npz")["frames16"]
            np.testing.assert_array_equal(_data.human_demo_arrays(info["file"], 16)["demo_images"][VIDEO_CAMERA], want)
        elif mode.startswith("robot_video"):
            assert info["lerobot_episode"] == src
            ep = _data.find_episode(tasks.data_dir, src)
            got = _data.robot_video_demo_arrays(ep, 16)["demo_images"][VIDEO_CAMERA]
            np.testing.assert_array_equal(got, ep.load("top_image")[_data.uniform_indices(ep.length, 16)])
        else:
            assert info["lerobot_episode"] is None
        actions, _ = pol.infer(img, img, state, "pick up the black bowl")
        assert actions.shape == (5, 7) and np.isfinite(actions).all(), mode
    # O2's mismatch is O1, and the CF demo modes are refused for a video model
    pol = _policy.ContextFlowPolicy("debug_vid", str(ckpt / "2"), demo="human_mismatch")
    pol.set_task(*HELD["O2"])
    assert pol.demo_info["ego_video"] == "libero_object/task07/demo_00"
    with pytest.raises(AssertionError):
        _policy.ContextFlowPolicy("debug_vid", str(ckpt / "2"), demo="task")


def _dataset(name: str, seed: int, task_limit=None, **kw) -> _data.CFDataset:
    cfg = _config.get_config(name)
    tr = _data.CFTransform(_data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json"), cfg.model.max_token_len,
                           cfg.model.action_dim, cfg.model.continuous_state)
    ids = cfg.train_task_ids()[:task_limit] if task_limit else cfg.train_task_ids()
    return _data.CFDataset(cfg.data_dir, ids, cfg.model.action_horizon, tr, use_demo=True, demo_frames=cfg.model.demo_frames,
                           demo_source=cfg.demo_source, prompt_dropout=cfg.prompt_dropout, seed=seed,
                           ego_frames_dir=cfg.ego_frames_dir, **kw)


def test_no_held_out_tasks_or_videos_in_training():
    splits = json.load(open(f"{_config.CF_ROOT}/data/splits.json"))
    held_ids = {v["cf_task_id"] for v in splits["held_out"].values()}
    held_dirs = {f"{s}/task{t:02d}" for s, t in HELD.values()}
    dirs = _data.ego_task_dirs(_config.get_config("vid_a").data_dir)
    assert {dirs[i] for i in held_ids} == held_dirs
    for name in ("vid_a", "vid_a_robot"):  # human and robot_video sources (vid_b* use the same data code)
        ds = _dataset(name, 42)
        tasks = set(np.unique(ds.index[:, 0]).tolist())
        assert len(tasks) == 36 and not tasks & held_ids, name
        rng = np.random.default_rng(0)
        for i in rng.integers(0, len(ds), 3000):
            t, e, _ = (int(x) for x in ds.index[i])
            choice = ds.demo_choice(t, e, ds.rng(int(i))[0])
            if ds.demo_source == "human":
                d = str(choice.parent.relative_to(ds.ego_videos[t][0].parent.parent.parent))
                assert d == dirs[t] and d not in held_dirs, (name, choice)
            else:
                assert choice.task_id == t and choice.ep != e and choice.task_id not in held_ids
        if ds.demo_source == "human":
            videos = [p for t in ds.ego_videos for p in ds.ego_videos[t]]
            assert len(videos) == 36 * 50 == len(set(videos))
            assert not {str(p.parent.relative_to(p.parents[2])) for p in videos} & held_dirs
        print(f"\n{name}: {len(ds)} training frames from {len(tasks)} tasks, no held-out task or video")
    # a held-out task in the training tasks is refused by both video sources
    for src in ("human", "robot_video"):
        cfg = _config.get_config("vid_a")
        tr = _data.CFTransform(_data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json"), 128, 32, True)
        with pytest.raises(AssertionError):
            _data.CFDataset(cfg.data_dir, [100, min(held_ids)], 5, tr, use_demo=True, demo_source=src, demo_frames=16)


def test_seeds_change_demos_and_dropout_reproducibly():
    def draws(seed, epochs=2, n=600):
        ds = _dataset("vid_a", seed, task_limit=2)
        sampler = _data.EpochSampler(len(ds), seed)
        out = []
        for _ in range(epochs):
            idx = list(iter(sampler))[:n]
            for i in idx:
                rng, j = ds.rng(i)
                t, e, _ = (int(x) for x in ds.index[j])
                drop = rng.random() < ds.prompt_dropout
                out.append((j, drop, ds.demo_choice(t, e, rng).name))
        return ds, out

    ds, a1 = draws(42)
    _, a2 = draws(42)
    _, b = draws(43)
    assert a1 == a2, "same seed, same order, dropout and demos"
    assert a1 != b and [x[2] for x in a1] != [x[2] for x in b], "another seed changes them"
    # the demo of a frame changes between epochs (index = epoch * n + frame)
    n = len(ds)
    same = sum(ds.demo_choice(*map(int, ds.index[j][:2]), ds.rng(j)[0]).name ==
               ds.demo_choice(*map(int, ds.index[j][:2]), ds.rng(n + j)[0]).name for j in range(300))
    assert same < 60, same  # 50 videos per task: about 6 of 300 agree by chance
    frac = np.mean([x[1] for x in a1])
    assert 0.4 < frac < 0.6, frac
    # a full sample: video demo only, dropped instruction = the evaluation's --no_prompt input
    s = ds[5]
    assert set(s) >= {"image", "tokens", "token_mask", "state", "actions", "demo_images", "demo_mask"}
    assert "demo_state" not in s and s["demo_images"][VIDEO_CAMERA].shape == (16, 224, 224, 3)
    empty = ds.transform.current(s["image"]["base_0_rgb"], s["image"]["left_wrist_0_rgb"], np.zeros(8), "")
    flags = []
    for i in range(40):
        x = ds[i]
        rng, _ = ds.rng(i)
        dropped = rng.random() < 0.5
        flags.append(dropped)
        assert np.array_equal(x["tokens"], empty["tokens"]) == dropped
    assert any(flags) and not all(flags)
    # the state-as-text variant keeps the state when the instruction is dropped: "Task: , State: ...;\nAction: "
    from openpi.models import tokenizer as _tok

    tok = _tok.PaligemmaTokenizer(128)
    t, m = tok.tokenize("", np.zeros(8, np.float32))
    text = tok._tokenizer.decode(np.asarray(t)[np.asarray(m)].tolist())
    assert text.startswith("Task: , State: "), text
