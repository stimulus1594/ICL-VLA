"""cappro M3 unit tests (GOAL.md 10, M3): held-out tasks never reach training; CapPro and the baseline get the same robot
samples in the same order (and the same as B0); a masked video's content does not change the loss or the actions
(bit for bit); the caption of a frame is the one of the phase its progress falls in; plus the model configs against
the release, the parameter list, the unused chunk_progress, and a debug train / save / reload / policy run.
CPU; the small model has dummy Gemma sizes (SigLIP keeps its real size).

  source $CP/env.sh; cd $CP/code
  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_cappro.py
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
import pytest

from contextflow import cappro_config as _config
from contextflow import cappro_data, cappro_model, cappro_phases
from openpi.models import model as _model

CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
HELD_IDS = {135, 136, 125, 128}


def _flat(tree) -> dict:
    return traverse_util.flatten_dict(tree, sep="/")


def _randomize(m, seed=0):
    """A fresh model has zero-initialised adaRMS gates (the action expert then ignores the prefix) and a zero SigLIP
    output projection (every image gives zero tokens); give them random weights so that inputs matter (the trained
    model loads pi05_base's)."""
    state = nnx.state(m)
    flat = _flat(state.to_pure_dict())
    r = np.random.default_rng(seed)
    for k, v in flat.items():
        if "_1/Dense_0" in k or k == "PaliGemma/img/head/kernel":
            flat[k] = jnp.asarray(r.normal(size=v.shape) * (0.02 if "img/head" in k else 0.1), v.dtype)
    state.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    nnx.update(m, state)
    return m


@pytest.fixture(scope="module")
def small():
    cfg = _config.get_config("debug_cappro")
    return cfg, _randomize(cfg.model.create(jax.random.key(0)))


@pytest.fixture(scope="module")
def real_datasets():
    """The datasets that cappro_train builds for cappro_l36 and pi05lora_l36 (seed 42), and their loader arguments."""
    from contextflow import cappro_train

    out = {}
    for name in ("cappro_l36", "pi05lora_l36"):
        got = {}

        class _Stub:
            def __init__(self, dataset, **kw):
                got["dataset"], got["kw"] = dataset, kw

        orig = cappro_train._data_loader.TorchDataLoader
        cappro_train._data_loader.TorchDataLoader = _Stub
        try:
            cappro_train.CapproDataLoader(dataclasses.replace(_config.get_config(name), seed=42), None)
        finally:
            cappro_train._data_loader.TorchDataLoader = orig
        out[name] = (got["dataset"], got["kw"])
    return out


def _batch(ds: cappro_data.CapproDataset, idx: list[int]) -> dict:
    items = [ds[i] for i in idx]
    return jax.tree.map(lambda *x: np.stack(x), *items)


def _small_obs(cfg, ds=None, *, seed=0, video_mask=True):
    """A batch of 2 observations for the small model: real frames, videos and captions from the training data,
    prompt / caption shortened to the debug lengths."""
    d = _batch(ds, [0, 1000]) if ds is not None else None
    m = cfg.model
    r = np.random.default_rng(seed)
    b = 2
    obs = {
        "image": {k: (d["image"][k] if d else r.integers(0, 255, (b, 224, 224, 3), dtype=np.uint8))
                  for k in cappro_model.CAMERA_KEYS},
        "image_mask": {k: np.asarray([k != "right_wrist_0_rgb"] * b) for k in cappro_model.CAMERA_KEYS},
        "state": np.zeros((b, 32), np.float32),
        "tokenized_prompt": (d["tokenized_prompt"][:, : m.max_token_len] if d else r.integers(1, 1000, (b, m.max_token_len))).astype(np.int32),
        "tokenized_prompt_mask": np.ones((b, m.max_token_len), bool),
        "support_images": d["support_images"] if d else r.integers(0, 255, (b, 8, 224, 224, 3), dtype=np.uint8),
        "support_image_mask": np.full((b, 8), video_mask),
        "support_frame_progress": d["support_frame_progress"] if d else np.tile(np.linspace(0, 1, 8, dtype=np.float32), (b, 1)),
        "chunk_progress": np.full((b, 1), 0.3, np.float32),
    }
    if m.use_caption_supervision:
        L = m.caption_max_len
        for k in cappro_data.CAPTION_FIELDS:
            obs[k] = d[k][:, :L] if d else (np.ones((b, L), bool) if "mask" in k else r.integers(1, 1000, (b, L)).astype(np.int32))
    if not video_mask:
        obs["support_frame_progress"] = np.zeros((b, 8), np.float32)
    acts = (d["actions"][:, : m.action_horizon] if d else r.normal(size=(b, m.action_horizon, 32))).astype(np.float32)
    return obs, acts


def _obs(o: dict) -> _model.Observation:
    return _model.Observation.from_dict(jax.tree.map(jnp.asarray, dict(o, image=dict(o["image"]))))


# ---------------------------------------------------------------------------------------------------------------------
# configs and parameters


def test_model_config_matches_release():
    """cappro_l36 = the released _CONFIG.model with LIBERO's input format; the baseline differs only in the two
    switches, the T2 model only in caption_loss_weight; the recipe is B0's."""
    from contextflow import config as cf_config
    from openpi.training import config as released

    rel = dataclasses.asdict(released.get_config(released.CONFIG_NAME).model)
    ours = dataclasses.asdict(_config.get_config("cappro_l36").model)
    diff = {k for k in rel if rel[k] != ours[k]}
    assert diff <= {"action_dim", "action_horizon", "max_token_len"}, diff
    assert (ours["action_dim"], ours["action_horizon"], ours["max_token_len"]) == (32, 50, 128)
    for k, v in cappro_model.CAPPRO_FIELDS.items():
        assert ours[k] == rel[k] == v, k
    base = dataclasses.asdict(_config.get_config("pi05lora_l36").model)
    assert {k for k in ours if ours[k] != base[k]} == {"use_support_context", "use_caption_supervision"}
    assert not base["use_support_context"] and not base["use_caption_supervision"]
    nocap = dataclasses.asdict(_config.get_config("cappro_l36_nocap").model)
    assert {k for k in ours if ours[k] != nocap[k]} == {"caption_loss_weight"} and nocap["caption_loss_weight"] == 0.0
    b0 = cf_config.get_config("b0")
    for name in ("cappro_l36", "pi05lora_l36", "cappro_l36_nocap"):
        c = _config.get_config(name)
        assert (c.batch_size, c.num_train_steps, c.seed, c.ema_decay) == (b0.batch_size, b0.num_train_steps, b0.seed, None) == (32, 30_000, 42, None)
        assert c.lr_schedule == b0.lr_schedule and c.optimizer == b0.optimizer
        assert (c.data_dir, c.norm_stats_dir, c.split) == (b0.data_dir, b0.norm_stats_dir, b0.split)
        assert c.train_task_ids() == b0.train_task_ids() and len(c.train_task_ids()) == 36
        assert c.save_interval == 2000 and c.keep_period == 10_000
        assert str(c.checkpoint_dir).endswith(f"cappro/checkpoints/{name}/run")
    print(f"\ncappro_l36 vs the release: only {sorted(diff)} differ (LIBERO format); baseline: 2 switches; recipe = b0")


def test_param_list_real_sizes():
    """Shapes only (real sizes): which tensors come from pi05_base and which are new, and the trainable set (the
    config's freeze filter: .*llm.* frozen except LoRA)."""
    from openpi.models import model as m_

    ckpt = m_.restore_params(_config.PI05_BASE, restore_type=np.ndarray)
    for name, want_new in (("cappro_l36", ("support_", "caption_query_tokens", "caption_action_gate")), ("pi05lora_l36", ())):
        cfg = _config.get_config(name)
        m = nnx.eval_shape(cfg.model.create, jax.random.key(0))
        rep = cappro_model.merge_report(nnx.state(m).to_pure_dict(), ckpt)
        assert not rep["shape_mismatch"] and not rep["unused_checkpoint_keys"], rep["unused_checkpoint_keys"]
        non_lora_new = {k for k in rep["new"] if "lora" not in k}
        assert all(k.startswith(want_new) for k in non_lora_new) and (bool(non_lora_new) == bool(want_new)), non_lora_new
        assert all(k.endswith(("lora_a", "lora_b")) for k in rep["new"] if "lora" in k)
        assert sum("lora" in k for k in rep["new"]) == 20
        tr = set(_flat(nnx.state(m, cfg.trainable_filter).to_pure_dict()))
        allp = set(_flat(nnx.state(m, nnx.Param).to_pure_dict()))
        frozen = allp - tr
        assert all(k.startswith("PaliGemma/llm/") and "lora" not in k for k in frozen)
        assert all(k in tr for k in allp if k.startswith("PaliGemma/img/")), "SigLIP is trained"
        assert set(rep["new"]) <= tr, "every new tensor is trained"
        print(f"\n{name}: {len(rep['loaded'])} tensors from pi05_base, {len(rep['new'])} new "
              f"{cappro_model.param_groups(rep['new'])}; {len(tr)} trainable, {len(frozen)} frozen")


# ---------------------------------------------------------------------------------------------------------------------
# data


def test_held_out_tasks_never_in_training(real_datasets):
    ds, _ = real_datasets["cappro_l36"]
    tasks = {int(t) for t in np.unique(ds.index[:, 0])}
    assert len(tasks) == 36 and not tasks & HELD_IDS
    assert not {t for t, _ in ds.episodes} & HELD_IDS
    held_ego = cappro_data.held_out_ego_tasks()
    assert held_ego == {f"{s}_task{i:02d}" for s, i in HELD.values()}
    pool = {p.parts[-4] for v in ds.videos.values() for p in v}
    assert len(pool) == 36 and not pool & held_ego and sum(len(v) for v in ds.videos.values()) == 1800
    assert not set(ds.captions.text) & HELD_IDS
    assert not {k for k in ds.captions.episodes if int(k.split("/")[0]) in HELD_IDS}
    # the first 2000 training samples (all drawn videos included) never touch a held-out task
    for i in range(2000):
        t, e, s, video = ds.sample_key(i)
        assert t not in HELD_IDS and video.parts[-4] not in held_ego
    # asking for a held-out task fails
    with pytest.raises(AssertionError):
        cappro_data.CapproDataset(f"{CF_ROOT}/data/libero4", [100, 135], 50, ds.norm_stats, use_video=True,
                                  use_captions=True, seed=42)
    print(f"\n36 tasks, {len(ds)} frames, {len(ds.episodes)} episodes, 1800 videos; no held-out task or video")


def test_same_training_data_as_control_and_b0(real_datasets):
    """Seed 42: the first 200 samples in training order have the same task, episode and frame for cappro_l36,
    pi05lora_l36 and B0, and identical robot arrays; only CapPro has the video and caption fields."""
    from contextflow import config as cf_config
    from contextflow import data as cfdata

    (ds0, kw0), (ds1, kw1) = real_datasets["cappro_l36"], real_datasets["pi05lora_l36"]
    assert {k: v for k, v in kw0.items() if k != "sampler"} == {k: v for k, v in kw1.items() if k != "sampler"}
    assert kw0["seed"] == 42 and kw0["local_batch_size"] == 32 and ds0.seed == ds1.seed == 42
    order0, order1 = list(iter(kw0["sampler"]))[:200], list(iter(kw1["sampler"]))[:200]
    assert order0 == order1 and len(ds0) == len(ds1) and np.array_equal(ds0.index, ds1.index)
    # B0's dataset (contextflow.config b0, seed 42): same index and sampler, same current observation
    b0 = cf_config.get_config("b0")
    norm = cfdata.load_norm_stats(f"{b0.norm_stats_dir}/norm_stats.json")
    tr = cfdata.CFTransform(norm, b0.model.max_token_len, b0.model.action_dim, b0.model.continuous_state)
    dsb = cfdata.CFDataset(b0.data_dir, b0.train_task_ids(), b0.model.action_horizon, tr, use_demo=False, seed=b0.seed)
    assert np.array_equal(dsb.index, ds0.index)
    assert list(iter(cfdata.EpochSampler(len(dsb), b0.seed)))[:200] == order0
    robot = ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask", "actions")
    rows = []
    for i in order0:
        k0, k1 = ds0.sample_key(i), ds1.sample_key(i)
        assert k0[:3] == k1[:3]
        x0, x1, xb = ds0[i], ds1[i], dsb[i]
        f0, f1 = _flat({k: x0[k] for k in robot}), _flat({k: x1[k] for k in robot})
        assert set(f0) == set(f1) and all(np.array_equal(np.asarray(f0[k]), np.asarray(f1[k])) for k in f0), i
        assert set(x1) == set(robot) and set(x0) == set(robot) | set(cappro_data.SUPPORT_FIELDS) | set(cappro_data.CAPTION_FIELDS)
        # = B0's sample: images, tokens (prompt + discretised state), actions (7 dims, padded to 32)
        assert np.array_equal(x0["image"]["base_0_rgb"], xb["image"]["base_0_rgb"])
        assert np.array_equal(x0["image"]["left_wrist_0_rgb"], xb["image"]["left_wrist_0_rgb"])
        assert np.array_equal(x0["tokenized_prompt"], xb["tokens"]) and np.array_equal(x0["tokenized_prompt_mask"], xb["token_mask"])
        assert np.array_equal(x0["actions"], xb["actions"])
        assert not x0["image_mask"]["right_wrist_0_rgb"] and not x0["image"]["right_wrist_0_rgb"].any()
        # the video is the one drawn by sample_key and loaded from the bank
        assert np.array_equal(x0["support_images"], np.load(k0[3] / "frames.npy"))
        rows.append((*k0[:3], k0[3].parts[-4] + "/" + k0[3].parts[-2]))
    print(f"\nseed 42, first 200 samples identical for cappro_l36, pi05lora_l36 and B0: {len({r[0] for r in rows})} "
          f"tasks, {len({r[3] for r in rows})} distinct videos; first 3 {rows[:3]}")


def test_video_choice_matches_video_icl(real_datasets):
    """With seed 42 the drawn LIBERO-Ego video of a sample is video_icl's (contextflow.data.CFDataset, demo human)."""
    from contextflow import data as cfdata

    ds, _ = real_datasets["cappro_l36"]
    for i in list(iter(cfdata.EpochSampler(len(ds), 42)))[:300]:
        rng, j = ds.rng(i)
        t = int(ds.index[j][0])
        rng.random()
        n = len(ds.videos[t])
        k = int(rng.integers(n))
        assert ds.sample_key(i)[3] == ds.videos[t][k] and ds.videos[t][k].parts[-2] == f"demo_{k:02d}"


def test_caption_phase_selection(real_datasets):
    """phase_of on synthetic boundaries, then real episodes: every frame's caption is the one of the subtask whose
    [start, next start) / T_orig range holds t / (T - 1), re-derived here from the label files; the sample's caption
    tokens are the tokenisation of that text."""
    from contextflow import cappro_labels as L
    from openpi.models import tokenizer as _tok

    b = [0.0, 0.3, 0.7]
    got = [int(cappro_phases.phase_of(p, b)) for p in (0.0, 0.29, 0.3, 0.5, 0.69999, 0.7, 0.99, 1.0)]
    assert got == [0, 0, 1, 1, 1, 2, 2, 2]
    assert int(cappro_phases.phase_of(0.0, [0.0, 0.0, 0.5])) == 1  # an empty phase is never selected
    ds, _ = real_datasets["cappro_l36"]
    tok = _tok.PaligemmaTokenizer(96)
    phases = json.loads(pathlib.Path(_config.get_config("cappro_l36").phases_path).read_text())["episodes"]
    assert phases == ds.captions.episodes
    checked, per_phase = 0, {}
    for key in ("130/0", "120/3", "100/5", "112/10", "101/0", "119/2", "115/4", "116/7", "106/24"):
        tid, ep = (int(x) for x in key.split("/"))
        e = ds.episodes[(tid, ep)]
        rec, demo = L.demo_labels(phases[key]["lerobot_episode"])
        T = demo["T"]
        if tid in (115, 116, 119):  # single-subtask tasks: split at the first contact
            fc = json.loads(cappro_phases.CONTACT.read_text())["tasks"]
            fc = next(v for v in fc.values() if rec["demo_key"] in v["demos"] and v["task"] in rec["hdf5_file"])
            starts, names = [0, fc["demos"][rec["demo_key"]]["first_contact"]], ["approach", "complete"]
        else:
            subs = cappro_phases.merge_held_grasp_runs(
                demo["subtasks"], demo["grasps"], cappro_phases.raw_gripper_closed(rec["suite"], rec["hdf5_file"], rec["demo_key"]))[0]
            starts, names = [s["start"] for s in subs], [s["name"] for s in subs]
        for s in range(e.length):
            p = s / (e.length - 1)
            k = max(i for i, st in enumerate(starts) if st / T <= p)
            text = ds.captions.text[tid][names[k]]
            assert ds.captions.caption_text(tid, ep, s) == text, (key, s)
            f = ds.captions.sample_fields(tid, ep, s)
            want = tok.tokenize_caption_teacher_forcing(text)
            assert all(np.array_equal(f[n], w) for n, w in zip(cappro_data.CAPTION_FIELDS, want)), (key, s)
            per_phase.setdefault(key, set()).add(k)
            checked += 1
        assert per_phase[key] == set(range(len(names))), (key, per_phase[key])  # every phase is reached
    # a full sample carries the same fields, and the decoded targets are the caption
    i = int(np.nonzero((ds.index[:, 0] == 130) & (ds.index[:, 1] == 0))[0][-1])
    x = ds[i]
    text = ds.captions.caption_text(130, 0, int(ds.index[i][2]))
    assert tok._tokenizer.decode(x["caption_target_tokens"][x["caption_loss_mask"]].tolist()) == text
    assert int(x["caption_hand_side_mask"].sum()) == ("right hand" in text or "left hand" in text)
    print(f"\n{checked} frames of 9 episodes: caption = the phase of t/(T-1); last frame of 130/0: {text!r}")


# ---------------------------------------------------------------------------------------------------------------------
# model


def test_masked_video_content_irrelevant(small):
    """With the released null video (mask all False) the video pixels do not change the loss, the caption metrics or
    the actions, bit for bit; with the mask on they do."""
    cfg, m = small
    o, a = _small_obs(cfg, video_mask=False)
    r = np.random.default_rng(99)
    o2 = dict(o, support_images=r.integers(0, 255, o["support_images"].shape, dtype=np.uint8))
    l1, m1 = m.compute_loss_with_metrics(jax.random.key(5), _obs(o), jnp.asarray(a), train=True)
    l2, m2 = m.compute_loss_with_metrics(jax.random.key(5), _obs(o2), jnp.asarray(a), train=True)
    assert np.array_equal(np.asarray(l1), np.asarray(l2))
    assert all(np.array_equal(np.asarray(m1[k]), np.asarray(m2[k])) for k in m1)
    noise = jax.random.normal(jax.random.key(3), (2, cfg.model.action_horizon, 32))
    s1 = m.sample_actions(jax.random.key(0), _obs(o), noise=noise, num_steps=2)
    s2 = m.sample_actions(jax.random.key(0), _obs(o2), noise=noise, num_steps=2)
    assert np.array_equal(np.asarray(s1), np.asarray(s2))
    on1, on2 = dict(o, support_image_mask=np.ones((2, 8), bool)), dict(o2, support_image_mask=np.ones((2, 8), bool))
    lo1 = m.compute_loss(jax.random.key(5), _obs(on1), jnp.asarray(a), train=True)
    lo2 = m.compute_loss(jax.random.key(5), _obs(on2), jnp.asarray(a), train=True)
    assert not np.allclose(np.asarray(lo1), np.asarray(lo2), atol=1e-6), "unmasked video content must matter"
    print(f"\nmasked video: loss {float(jnp.mean(l1)):.6f} identical with other pixels; unmasked: "
          f"{float(jnp.mean(lo1)):.6f} vs {float(jnp.mean(lo2)):.6f}")


def test_chunk_progress_unused(small):
    """The released model never reads chunk_progress (the policy passes 0)."""
    cfg, m = small
    o, a = _small_obs(cfg)
    o2 = dict(o, chunk_progress=np.full((2, 1), 0.9, np.float32))
    assert np.array_equal(np.asarray(m.compute_loss(jax.random.key(5), _obs(o), jnp.asarray(a))),
                          np.asarray(m.compute_loss(jax.random.key(5), _obs(o2), jnp.asarray(a))))
    noise = jax.random.normal(jax.random.key(3), (2, cfg.model.action_horizon, 32))
    assert np.array_equal(np.asarray(m.sample_actions(jax.random.key(0), _obs(o), noise=noise, num_steps=2)),
                          np.asarray(m.sample_actions(jax.random.key(0), _obs(o2), noise=noise, num_steps=2)))


def test_debug_train_save_reload_and_policy(tmp_path, monkeypatch):
    """debug_cappro trains 3 steps (the gate parameter is float32 and moves), saves, reloads; the evaluation policy
    gives finite actions with --demo human / human_mismatch / none, with and without the instruction; the baseline
    policy only takes --demo none."""
    from contextflow import cappro_policy, cappro_train

    cfgs = {name: dataclasses.replace(_config.get_config(name), checkpoint_base_dir=str(tmp_path), exp_name="t",
                                      num_train_steps=3, save_interval=2, lr_schedule=_config._optimizer.CosineDecaySchedule(
                                          warmup_steps=0, peak_lr=1e-3, decay_steps=3, decay_lr=1e-4))
            for name in ("debug_cappro", "debug_pi05lora")}  # before get_config is monkeypatched below
    for name, cfg in cfgs.items():
        cappro_train.main(cfg)
        ckpt = tmp_path / name / "t"
        steps = sorted(int(p.name) for p in ckpt.iterdir() if p.name.isdigit())
        assert steps and steps[-1] == 2, steps
        lines = [json.loads(x) for x in (ckpt / "metrics.jsonl").read_text().splitlines()]
        assert all(np.isfinite(r["loss"]) for r in lines)
        params = _model.restore_params(ckpt / "2" / "params", restore_type=np.ndarray)
        if name == "debug_cappro":
            assert "caption_action_gate" in lines[0]
            gate = params["caption_action_gate"]
            assert gate.dtype == np.float32 and float(gate) != np.float32(0.1), float(gate)
        reloaded = cfg.model.load(jax.tree.map(jnp.asarray, params))
        o, _ = _small_obs(cfg)
        if not cfg.model.use_support_context:
            o = {k: v for k, v in o.items() if k in ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask")}
        assert np.isfinite(np.asarray(reloaded.sample_actions(jax.random.key(0), _obs(o), num_steps=2))).all()
        # the policy, as eval_libero builds it
        monkeypatch.setattr(cappro_policy._config, "get_config", lambda n, _c=cfg: _c)
        r = np.random.default_rng(0)
        img = r.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        state = r.normal(size=8).astype(np.float32)
        modes = {"human": "libero_spatial/task03/demo_00", "human_mismatch": "libero_spatial/task08/demo_00", "none": None}
        for mode, src in modes.items():
            if not cfg.model.use_support_context and mode != "none":
                with pytest.raises(AssertionError):
                    cappro_policy.CapproPolicy(name, str(ckpt / "2"), demo=mode)
                continue
            pol = cappro_policy.CapproPolicy(name, str(ckpt / "2"), demo=mode, no_prompt=True)
            pol.set_task(*HELD["S1"])
            assert pol.demo_info.get("ego_video") == src and pol.demo_info["no_prompt"] is True, pol.demo_info
            for no_prompt in (True, False):
                pol.no_prompt = no_prompt
                actions, _ = pol.infer(img, img, state, "pick up the black bowl on the cookie box and place it on the plate")
                assert actions.shape == (cfg.model.action_horizon, 7) and np.isfinite(actions).all(), (mode, no_prompt)
        print(f"\n{name}: 3 steps, checkpoint 2 reloaded, policy ok; metrics {sorted(lines[-1])[:6]}...")


def test_nhat_action_error_matches_release(small):
    """contextflow.cappro_nhat.action_error repeats the released compute_loss_with_metrics: its mean over all 32 action
    dims equals the released action_loss bit for bit, and its caption metrics equal the released ones."""
    from contextflow import cappro_nhat

    cfg, m = small
    o, a = _small_obs(cfg)
    for train in (False, True):
        loss, metrics = m.compute_loss_with_metrics(jax.random.key(7), _obs(o), jnp.asarray(a), train=train)
        err, cap = cappro_nhat.action_error(m, jax.random.key(7), _obs(o), jnp.asarray(a), train=train)
        ours = np.asarray(jnp.mean(jnp.mean(err, axis=-1)))  # the released reduction order: dims, then steps / batch
        assert np.array_equal(ours, np.asarray(metrics["action_loss"])), (train, float(ours), float(metrics["action_loss"]))
        for k in ("caption_loss", "caption_token_accuracy"):
            assert np.isclose(float(np.sum(np.asarray(cap[k]) * np.asarray(cap["caption_token_count"])) /
                                    np.sum(np.asarray(cap["caption_token_count"]))), float(metrics[k]), rtol=1e-6), k
    print(f"\naction_error: 32-dim mean = released action_loss {float(metrics['action_loss']):.6f}; "
          f"7-dim mean {float(jnp.mean(err[..., :7])):.6f}")
