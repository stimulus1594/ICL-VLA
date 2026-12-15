"""E7.1 unit tests (libero_latent GOAL_e71.md section 4), CPU:

  - the context function (contextflow.history.attempt_context) gives bit for bit contextflow.data.demo_arrays for a
    whole attempt, also from float64 records and from the stored 8 frames of a failed attempt;
  - E71Dataset: contexts only from failures of the same scene, no validation / test scene and no held-out task, the
    shares of section 1.3, H and NH draw the same targets;
  - the parameter report names exactly what merge_pretrained loads, and only the compressors are new;
  - empty context: the E7.1 structure with B0's weights gives B0's loss and actions (fp32 debug configs, < 1e-5);
  - HistoryPolicy: set_history_arrays uses the most recent failure; an empty history gives back the empty cache;
  - train.py runs the debug E7.1 config on a small E7.1 directory.

  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_e71.py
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

from contextflow import config as _config
from contextflow import data as _data
from contextflow import e71_config
from contextflow import e71_data
from contextflow.history import attempt_context, attempt_frames, last_failure
from contextflow.model import CAMERAS, CFObservation, merge_pretrained

NORM = _data.load_norm_stats(f"{_config.CF_ROOT}/data/norm_stats.json")


def _attempt(T: int, seed: int = 0, success: bool = False, attempt: int = 1, dtype=np.float32) -> dict:
    r = np.random.default_rng(seed)
    return {"top": r.integers(0, 255, (T, 224, 224, 3), dtype=np.uint8),
            "wrist": r.integers(0, 255, (T, 224, 224, 3), dtype=np.uint8),
            "state": r.normal(size=(T, 8)).astype(np.float32).astype(dtype),
            "actions": np.clip(r.normal(size=(T, 7)), -1, 1).astype(np.float32).astype(dtype),
            "success": success, "attempt": attempt}


def _episode(tmp_path: pathlib.Path, a: dict):
    """The attempt as a libero4-format episode (task_100/ep_00) -> libero_icl.episodes.Episode."""
    from libero_icl.episodes import list_episodes

    d = tmp_path / "task_100" / "ep_00"
    d.mkdir(parents=True)
    np.save(d / "top_image.npy", a["top"])
    np.save(d / "wrist_image.npy", a["wrist"])
    np.save(d / "state.npy", a["state"].astype(np.float32))
    np.save(d / "actions.npy", a["actions"].astype(np.float32))
    (d / "meta.json").write_text(json.dumps({"prompt": "p", "length": len(a["state"])}))
    return list_episodes(tmp_path, [100])[0]


def _equal(x: dict, y: dict) -> None:
    assert set(x) == set(y) and set(x["demo_images"]) == set(y["demo_images"]) == set(CAMERAS)
    for c in CAMERAS:
        assert x["demo_images"][c].dtype == y["demo_images"][c].dtype and np.array_equal(x["demo_images"][c], y["demo_images"][c])
    for k in ("demo_state", "demo_actions"):
        assert x[k].dtype == y[k].dtype == np.float32 and x[k].shape == y[k].shape and np.array_equal(x[k], y[k]), k
    assert bool(x["demo_mask"]) and bool(y["demo_mask"])


@pytest.mark.parametrize("T", [400, 237, 31, 5])
def test_attempt_context_equals_demo_arrays(tmp_path, T):
    a = _attempt(T, seed=T)
    ref = _data.demo_arrays(_episode(tmp_path, a), NORM)
    _equal(attempt_context(a, NORM), ref)
    # the runner's records are float64 (exactly float32 values): same context
    _equal(attempt_context(dict(a, state=a["state"].astype(np.float64), actions=a["actions"].astype(np.float64)), NORM), ref)


@pytest.mark.parametrize("T", [400, 120, 5])
def test_stored_8_frames_give_the_same_context(T):
    a = _attempt(T, seed=1)
    fi = _data.uniform_indices(T, 8)
    stored = dict(a, top=a["top"][fi], wrist=a["wrist"][fi], frame_index=fi)
    _equal(attempt_context(stored, NORM), attempt_context(a, NORM))
    with pytest.raises(ValueError):
        attempt_frames(dict(stored, frame_index=fi[::-1].copy()) if T > 8 else dict(stored, frame_index=fi + 1))
    with pytest.raises(ValueError):
        attempt_frames(dict(a, top=a["top"][:-1]))


def test_last_failure():
    a = [_attempt(3, success=False, attempt=1), _attempt(3, success=True, attempt=2), _attempt(3, success=False, attempt=3),
         _attempt(3, success=True, attempt=4)]
    assert last_failure(a)["attempt"] == 3 and last_failure(a[:2])["attempt"] == 1
    assert last_failure([a[1]]) is None and last_failure([]) is None


# ----------------------------------------------------------------------------------------------------------------------
# dataset

TASKS = (6, 49)


def make_e71_dir(root: pathlib.Path, inits=(0, 1, 2, 3, 26, 27, 28, 30), T=(9, 14, 23)) -> pathlib.Path:
    """A small E7.1 directory in lib/e71_data.py's layout. Outcomes per init state (attempts 1-4): init % 4 == 0 mixed
    (S F S F), 1 always_fail, 2 always_success, 3 mixed (F F F S); init 27, 28 validation, 30 a test scene (it must not
    exist in the real data; here it checks that only the training split is read)."""
    pattern = {0: [1, 0, 1, 0], 1: [0, 0, 0, 0], 2: [1, 1, 1, 1], 3: [0, 0, 0, 1]}
    scenes = []
    r = np.random.default_rng(0)
    for t in TASKS:
        for i in inits:
            outc = pattern[i % 4]
            att = []
            for k, ok in enumerate(outc, start=1):
                L = int(T[(i + k) % len(T)]) if ok else 400 // 10
                d = root / f"task_{t:02d}" / f"init_{i:02d}" / f"a{k}"
                d.mkdir(parents=True)
                imgs = r.integers(0, 255, (L, 224, 224, 3), dtype=np.uint8)
                # a visible tag in the first pixel: task, init state, attempt (to trace samples back)
                imgs[:, 0, 0] = [t, i, k]
                meta = {"kind": "target" if ok else "context", "task_id": t, "init_state": i, "attempt": k,
                        "success": bool(ok), "length": L, "prompt": f"task {t}", "split": e71_split(i)}
                if ok:
                    np.save(d / "top_image.npy", imgs)
                    np.save(d / "wrist_image.npy", imgs)
                else:
                    fi = _data.uniform_indices(L, 8)
                    meta["frame_index"] = [int(x) for x in fi]
                    np.save(d / "top_image.npy", imgs[fi])
                    np.save(d / "wrist_image.npy", imgs[fi])
                st = np.full((L, 8), 0.01 * k, np.float32)
                st[:, 0] = 100 * t + i  # tag
                np.save(d / "state.npy", st)
                np.save(d / "actions.npy", np.clip(r.normal(size=(L, 7)), -1, 1).astype(np.float32))
                (d / "meta.json").write_text(json.dumps(meta))
                att.append({"attempt": k, "success": bool(ok), "kind": meta["kind"], "length": L,
                            "dir": str(d.relative_to(root))})
            n = sum(outc)
            scenes.append({"task": t, "init_state": i, "split": e71_split(i), "prompt": f"task {t}",
                           "class": "always_fail" if n == 0 else ("always_success" if n == 4 else "mixed"),
                           "attempts": att})
    (root / "index.json").write_text(json.dumps({"tasks": list(TASKS), "scenes": scenes}))
    return root


def e71_split(i: int) -> str:
    return "train" if i < 27 else ("val" if i < 30 else "test")


@pytest.fixture(scope="module")
def e71_dir(tmp_path_factory):
    return make_e71_dir(tmp_path_factory.mktemp("e71"))


def _transform():
    return _data.CFTransform(NORM, 128, 32)


def _ds(e71_dir, history: bool, length: int = 20_000, cf_tasks=(100, 101)):
    return e71_data.E71Dataset(str(e71_dir), f"{_config.CF_ROOT}/data/libero4", list(cf_tasks), 50, _transform(),
                               history=history, length=length, seed=42)


def test_dataset_sources_contexts_and_splits(e71_dir):
    ds = _ds(e71_dir, True)
    s = ds.summary()
    assert s["init_states"] == [0, 1, 2, 3, 26]  # training split only
    assert s["classes"] == {"always_fail": 2, "mixed": 4, "always_success": 4}
    assert s["libero4_tasks"] == [100, 101]
    seen_types = set()
    for i in range(3000):
        d = ds.draw(i)
        seen_types.add(d["type"])
        if d["type"] == 2:
            assert ds.cf_eps[d["target"]].task_id in (100, 101)
            assert d["context"] is None
            continue
        tgt = ds.targets[d["target"]]
        assert tgt["init_state"] < 27 and tgt["task"] in TASKS
        assert 0 <= d["step"] < tgt["length"]
        if d["type"] == 0:
            assert tgt["class"] == "mixed"
            c = d["context"]
            assert (c["task"], c["init_state"]) == (tgt["task"], tgt["init_state"])  # same scene
            assert c["dir"] in {a["dir"] for a in ds.failures[(tgt["task"], tgt["init_state"])]}
            assert c["init_state"] < 27
        else:
            assert tgt["class"] in ("mixed", "always_success") and d["context"] is None
    assert seen_types == {0, 1, 2}
    # every failure of a mixed training scene can be drawn as a context (uniform), none of another scene
    ctx = {ds.draw(i)["context"]["dir"] for i in range(3000) if ds.draw(i)["context"] is not None}
    mixed_fail = {a["dir"] for k, v in ds.failures.items() if ds.scene_class[k] == "mixed" for a in v}
    assert ctx == mixed_fail


def test_dataset_shares_and_same_targets_h_nh(e71_dir):
    h, nh = _ds(e71_dir, True), _ds(e71_dir, False)
    n = 20_000
    counts = h.type_counts(n)
    for c, share in zip(counts, e71_data.DEFAULT_SHARES):
        assert abs(c / n - share) < 0.015, (counts, share)
    assert counts == nh.type_counts(n)
    for i in range(n):
        a, b = h.draw(i), nh.draw(i)
        assert (a["type"], a["target"], a["step"]) == (b["type"], b["target"], b["step"])
        assert b["context"] is None and ((a["context"] is not None) == (a["type"] == 0))
    # the samples themselves: same current observation and actions, H has the failure as context, NH none
    for i in [i for i in range(200) if h.draw(i)["type"] == 0][:3] + [i for i in range(200) if h.draw(i)["type"] != 0][:3]:
        x, y = h[i], nh[i]
        for k in ("tokens", "token_mask", "actions"):
            assert np.array_equal(x[k], y[k]), k
        for c in CAMERAS:
            assert np.array_equal(x["image"][c], y["image"][c])
        assert x["e71_target"] == y["e71_target"] and x["e71_type"] == y["e71_type"]
        assert not bool(y["demo_mask"])
        d = h.draw(i)
        if d["type"] == 0:
            assert bool(x["demo_mask"])
            c = d["context"]
            frames = x["demo_images"]["base_0_rgb"]
            assert frames.shape == (8, 224, 224, 3)
            assert (frames[:, 0, 0] == [c["task"], c["init_state"], c["attempt"]]).all()  # the failure's own frames
            ref = attempt_context(e71_data.load_attempt(h.e71_dir, c), NORM)
            _equal({k: x[k] for k in ref}, ref)
        else:
            assert not bool(x["demo_mask"])


def test_dataset_rejects_held_out_and_other_splits(e71_dir):
    with pytest.raises(ValueError):
        _ds(e71_dir, True, cf_tasks=(100, 135))  # S1
    with pytest.raises(ValueError):
        e71_data.E71Dataset(str(e71_dir), f"{_config.CF_ROOT}/data/libero4", [100], 50, _transform(), history=True,
                            length=10, splits=("train", "val"))
    # the real training configs: libero4 tasks are B0's 36 training tasks, none of them held out
    ids = _config.get_config("e71_h").train_task_ids()
    assert len(ids) == 36 and not (set(ids) & e71_data.HELD_OUT_CF_IDS)


def test_e71_configs_differ_only_in_history():
    h, nh = _config.get_config("e71_h"), _config.get_config("e71_nh")
    assert h is e71_config.CONFIGS["e71_h"] and isinstance(h, e71_config.E71TrainConfig)
    dh, dnh = dataclasses.asdict(h), dataclasses.asdict(nh)
    assert {k for k in dh if dh[k] != dnh[k]} == {"name", "e71_history"}
    # every TrainConfig field other than the name, the model, init, recipe and output directory is B0's default
    b0 = _config.get_config("b0")
    same = {f.name for f in dataclasses.fields(_config.TrainConfig)} - {
        "name", "model", "init_params", "num_train_steps", "lr_schedule", "save_interval", "keep_period",
        "checkpoint_base_dir"}
    assert {k: getattr(h, k) for k in same} == {k: getattr(b0, k) for k in same}
    assert h.e71_history and not nh.e71_history
    assert h.model == dataclasses.replace(_config.get_config("b0").model, use_demo=True, ctx_init="pretrained")
    assert h.init_params.endswith("contextflow_pi05/outputs/checkpoints/b0/run/29999/params")
    # under LL_ROOT (libero_latent, or the latent_e51 clone that sets LL_ROOT to itself), never in contextflow_pi05
    assert h.checkpoint_base_dir == f"{e71_config.LL_ROOT}/outputs/checkpoints" and "contextflow_pi05" not in str(h.checkpoint_dir)
    assert (h.batch_size, h.num_train_steps, h.seed, h.ema_decay, h.save_interval, h.keep_period) == (32, 10_000, 42, None, 5000, 5000)
    s = h.lr_schedule
    assert (s.warmup_steps, s.peak_lr, s.decay_steps, s.decay_lr) == (500, 2.5e-5, 10_000, 2.5e-6)
    assert h.optimizer == _config.get_config("b0").optimizer


# ----------------------------------------------------------------------------------------------------------------------
# model: parameter report, empty context == B0

def _randomize(m, seed=0, pattern="_1/Dense_0"):
    """adaRMS modulation layers are zero-initialised; random weights make the action expert read the prefix."""
    state = nnx.state(m)
    flat = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    r = np.random.default_rng(seed)
    for k, v in flat.items():
        if pattern in k:
            flat[k] = jnp.asarray(r.normal(size=v.shape) * 0.1, v.dtype)
    state.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    nnx.update(m, state)
    return m


@pytest.fixture(scope="module")
def b0_and_e71():
    """Debug B0 (random weights, adaRMS randomised) and the debug E7.1 model initialised from it as train.py does."""
    b0 = _randomize(_config.get_config("debug_e71_b0").model.create(jax.random.key(1)))
    cfg = _config.get_config("debug_e71").model
    m = cfg.create(jax.random.key(2))
    graphdef, state = nnx.split(m)
    b0_params = nnx.state(b0).to_pure_dict()
    state.replace_by_pure_dict(merge_pretrained(cfg, state.to_pure_dict(), b0_params))
    return b0, nnx.merge(graphdef, state), b0_params


def test_param_report_all_b0_tensors_loaded_only_compressors_new(b0_and_e71):
    from contextflow.param_report import merge_report

    b0, m, b0_params = b0_and_e71
    cfg = _config.get_config("debug_e71").model
    fresh = nnx.state(cfg.create(jax.random.key(2))).to_pure_dict()
    rep = merge_report(cfg, fresh, b0_params)
    assert rep["all_checkpoint_tensors_loaded"] and not rep["shape_mismatch"] and rep["random_ctx"] == 0
    assert set(rep["new_by_module"]) == {"demo_image_comp", "demo_state_comp", "demo_action_comp"}
    # the report names exactly the tensors merge_pretrained took from the checkpoint
    merged = traverse_util.flatten_dict(nnx.state(m).to_pure_dict(), sep="/")
    ck = traverse_util.flatten_dict(b0_params, sep="/")
    fr = traverse_util.flatten_dict(fresh, sep="/")
    assert set(rep["loaded_tensors"]) == set(ck)
    for k, v in merged.items():
        if k in rep["loaded_tensors"]:
            assert np.array_equal(np.asarray(v), np.asarray(ck[k])), k
        else:
            assert k in rep["new_tensors"] and np.array_equal(np.asarray(v), np.asarray(fr[k])), k


def _obs(seed=0, demo=None, B=2):
    r = np.random.default_rng(seed)
    d = {"image": {c: r.integers(0, 255, (B, 224, 224, 3), dtype=np.uint8) for c in CAMERAS},
         "image_mask": {c: np.ones(B, bool) for c in CAMERAS},
         "tokens": r.integers(1, 1000, (B, 128)).astype(np.int32),
         "token_mask": np.array([[True] * 20 + [False] * 108] * B)}
    if demo is not None:
        d.update(jax.tree.map(lambda x: np.stack([x] * B), demo))
    return CFObservation.from_dict(jax.tree.map(jnp.asarray, d))


def test_empty_context_equals_b0_fp32(b0_and_e71):
    b0, m, _ = b0_and_e71
    H = m.action_horizon
    empty = _data.empty_demo(8, 128)
    acts = jnp.asarray(np.random.default_rng(3).normal(size=(2, H, 32)).astype(np.float32))
    noise = jax.random.normal(jax.random.key(4), (2, H, 32))
    for seed in (0, 1):
        l_b0 = b0.compute_loss(jax.random.key(5), _obs(seed), acts, train=True)
        l_m = m.compute_loss(jax.random.key(5), _obs(seed, empty), acts, train=True)
        a_b0 = b0.sample_actions(jax.random.key(6), _obs(seed), noise=noise, num_steps=3)
        a_m = m.sample_actions(jax.random.key(6), _obs(seed, empty), noise=noise, num_steps=3)
        dl, da = float(jnp.max(jnp.abs(l_b0 - l_m))), float(jnp.max(jnp.abs(a_b0 - a_m)))
        print(f"\nempty context vs B0 (fp32): loss max |diff| {dl:.2e}, actions max |diff| {da:.2e}")
        assert dl < 1e-5 and da < 1e-5
    # with a real context the output changes (the context is read)
    ctx = attempt_context(_attempt(40, seed=9), NORM)
    a_c = m.sample_actions(jax.random.key(6), _obs(0, ctx), noise=noise, num_steps=3)
    assert float(jnp.max(jnp.abs(a_c - b0.sample_actions(jax.random.key(6), _obs(0), noise=noise, num_steps=3)))) > 1e-4


# ----------------------------------------------------------------------------------------------------------------------
# policy

@pytest.fixture(scope="module")
def history_policy(b0_and_e71):
    from contextflow import history, policy

    _, m, _ = b0_and_e71
    params = nnx.state(m).to_pure_dict()
    mp = pytest.MonkeyPatch()
    mp.setattr(policy._model, "restore_params", lambda path, dtype=None: params)
    try:
        p = history.HistoryPolicy("debug_e71", "unused", seed=0)
    finally:
        mp.undo()
    return p


def _cache_equal(a, b) -> bool:
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_history_policy_cache_and_context_choice(history_policy):
    p = history_policy
    p.set_task("libero_90", 6)
    empty = p.cache
    assert p.history_info["context_attempt"] is None and not bool(np.asarray(empty[1]).any())
    f1, s2, f3 = _attempt(40, 1, False, 1), _attempt(30, 2, True, 2), _attempt(40, 3, False, 3)
    p.set_history_arrays([f1])
    c1 = p.cache
    assert p.history_info["context_attempt"] == 1 and np.asarray(c1[1]).all() and not _cache_equal(c1, empty)
    p.set_history_arrays([f1, s2, f3])
    assert p.history_info["context_attempt"] == 3 and not _cache_equal(p.cache, c1)
    p.set_history_arrays([f1, s2])  # most recent failure: attempt 1
    assert p.history_info["context_attempt"] == 1 and _cache_equal(p.cache, c1)
    p.set_history_arrays([])  # after a history: back to the empty context, bit for bit
    assert p.history_info["context_attempt"] is None and _cache_equal(p.cache, empty)
    p.set_history_arrays([s2])  # no failure: empty
    assert _cache_equal(p.cache, empty)
    # the context reaches the actions; the empty context gives the same actions as right after set_task
    img = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    st = np.zeros(8, np.float32)
    outs = {}
    for name, hist in (("empty", []), ("fail", [f1]), ("empty_again", [])):
        p.set_history_arrays(hist)
        p._rng = jax.random.key(0)
        outs[name] = p.infer(img, img, st, "open the drawer")[0]
    assert np.array_equal(outs["empty"], outs["empty_again"]) and not np.allclose(outs["empty"], outs["fail"])


# ----------------------------------------------------------------------------------------------------------------------
# train.py

def test_train_debug_e71(tmp_path, e71_dir):
    """train.py end to end on CPU: a debug B0 (B0's structure, libero4 data) trains 3 steps and saves step 2; the debug
    E7.1 model starts from that checkpoint as e71_h starts from B0 (init_params), on a small E7.1 directory, writes the
    parameter report next to its checkpoints and saves its step 2."""
    from contextflow import train as _train

    b0_cfg = dataclasses.replace(_config.get_config("debug_e71_b0"), checkpoint_base_dir=str(tmp_path), exp_name="b0",
                                 num_train_steps=3, save_interval=2)
    _train.main(b0_cfg)
    assert (b0_cfg.checkpoint_dir / "2" / "params").exists()
    assert not (b0_cfg.checkpoint_dir / "param_report.json").exists()  # random init: nothing to report
    cfg = dataclasses.replace(_config.get_config("debug_e71"), checkpoint_base_dir=str(tmp_path), exp_name="t",
                              e71_dir=str(e71_dir), num_train_steps=3, save_interval=2,
                              init_params=str(b0_cfg.checkpoint_dir / "2" / "params"))
    _train.main(cfg)
    steps = sorted(int(p.name) for p in cfg.checkpoint_dir.iterdir() if p.name.isdigit())
    assert steps == [2]
    rep = json.loads((cfg.checkpoint_dir / "param_report.json").read_text())
    assert rep["init_params"] == cfg.init_params
    assert rep["all_checkpoint_tensors_loaded"] and not rep["shape_mismatch"] and rep["random_ctx"] == 0
    assert set(rep["new_by_module"]) == {"demo_image_comp", "demo_state_comp", "demo_action_comp"}
    # the loaded tensors are the B0 checkpoint's (bit for bit before training): compare the E7.1 model's non-compressor
    # parameters after merge_pretrained with the checkpoint
    from openpi.models import model as _model

    ck = traverse_util.flatten_dict(_model.restore_params(cfg.init_params, restore_type=np.ndarray), sep="/")
    assert set(rep["loaded_tensors"]) == set(ck)
    # the training stayed finite (a NaN loss makes every saved tensor NaN)
    for run in (b0_cfg, cfg):
        saved = traverse_util.flatten_dict(_model.restore_params(run.checkpoint_dir / "2" / "params", restore_type=np.ndarray),
                                           sep="/")
        bad = [k for k, v in saved.items() if not np.isfinite(np.asarray(v, np.float64)).all()]
        assert not bad, (run.name, bad[:5])
