"""E5.1 unit tests (latent_e51/GOAL_train.md section 4), CPU:

  - E51Dataset: L1 contexts only from failures of the same scene under the same hidden goal, L2 contexts only from the
    same scene's B0 failures; L1 instruction ""; L2 targets are the stored commands; training split only; the shares of
    section 1.3 within 0.015 (20,000 samples); H and NH draw the same targets;
  - e51 configs: E7.1's recipe, only the data differ, no default LL_ROOT (unset or outside latent_e51: not registered,
    require() says why);
  - empty context: the E5.1 debug structure with B0's weights gives B0's loss and actions (fp32, < 1e-5);
  - HistoryPolicy.set_context_arrays: any outcome as context, None empty, and the empty history afterwards gives back
    the empty cache bit for bit;
  - the offline probe's frames and contexts;
  - train.py runs the debug E5.1 config on a small E5.1 directory (types logged, parameter report).

  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_e51.py
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow import e51_config, e51_data
from contextflow.history import attempt_context
from contextflow.model import CAMERAS, merge_pretrained
from contextflow.tests.test_e71 import NORM, _attempt, _cache_equal, _equal, _obs, _randomize

KIND_CODE = {"l1": 1, "l2": 2}


def _write(root: pathlib.Path, rel: str, kind: str, L: int, tag, meta: dict, rng) -> None:
    d = root / rel
    d.mkdir(parents=True)
    imgs = rng.integers(0, 255, (L, 224, 224, 3), dtype=np.uint8)
    imgs[:, 0, 0] = tag  # trace a sample back to its attempt
    st = np.full((L, 8), 0.01, np.float32)
    st[:, 0] = tag[0] * 1000 + tag[1] * 10 + tag[2]
    acts = np.clip(rng.normal(size=(L, 7)), -1, 1).astype(np.float32)
    meta = dict(meta, kind=kind, length=L)
    if kind == "context":
        fi = _data.uniform_indices(L, 8)
        meta["frame_index"] = [int(x) for x in fi]
        imgs = imgs[fi]
    np.save(d / "top_image.npy", imgs)
    np.save(d / "wrist_image.npy", imgs)
    np.save(d / "state.npy", st)
    np.save(d / "actions.npy", acts)
    (d / "meta.json").write_text(json.dumps(meta))


def make_e51_dir(root: pathlib.Path) -> pathlib.Path:
    """A small E5.1 directory in lib/e51_data.py's layout: L1 group bowl (3 candidates, 2 expert attempts each, one
    attempt of the cabinet expert completed nothing), L2 task TS1 at 25 degrees (B0 3 attempts, expert 2); init states
    0, 1, 29 train, 30, 31 val. Scene 1 of L2 has no B0 failure (no history sample there)."""
    rng = np.random.default_rng(0)
    scenes = []
    cands = ["stove", "cabinet", "plate"]
    for i in (0, 1, 29, 30, 31):
        split = "train" if i < 30 else "val"
        att = []
        for c in cands:
            for k in (1, 2):
                ok = not (c == "cabinet" and k == 2)
                rel = f"e51_l1/l1_bowl_{c}/libero_goal/task_01/init_{i:02d}/a{k}"
                L = 9 + 3 * len(att)
                meta = {"success": ok, "attempt": k, "init_state": i, "split": split, "cell": c, "prompt": ""}
                _write(root, rel, "target" if ok else "context", L if ok else 30, [1, i, len(att)], meta, rng)
                att.append({"cell": f"e51_l1/l1_bowl_{c}/libero_goal/1", "instruction": c, "attempt": k, "success": ok,
                            "first_goal": c if ok else None, "dir": rel, "kind": "target" if ok else "context",
                            "length": L if ok else 30})
        hidden = {}
        for g in cands:
            hidden[g] = {"targets": [j for j, a in enumerate(att) if a["instruction"] == g and a["success"]],
                         "failures": [{"attempt": j, "kind": "wrong_goal" if a["success"] else "none",
                                       "completed": a["first_goal"]} for j, a in enumerate(att)
                                      if not (a["instruction"] == g and a["success"])]}
        scenes.append({"scene_id": f"l1/bowl/i{i:02d}", "kind": "l1", "group": "bowl", "init_state": i, "split": split,
                       "candidates": cands, "prompt": "", "attempts": att, "hidden": hidden})
        att = []
        b0 = [True, False, False] if i != 1 else [True, True, True]
        for k, ok in enumerate(b0, start=1):
            rel = f"e51_l2/l2_t25/libero_spatial/task_06/init_{i:02d}/a{k}" if not ok else None
            if rel:
                _write(root, rel, "context", 40, [2, i, len(att)], {"success": ok, "attempt": k, "init_state": i,
                                                                    "split": split}, rng)
            att.append({"cell": "e51_l2/l2_t25/libero_spatial/6", "compensate": False, "attempt": k, "success": ok,
                        "dir": rel, "kind": None if ok else "context", "length": 40})
        for k in (1, 2):
            rel = f"e51_l2/l2_t25c/libero_spatial/task_06/init_{i:02d}/a{k}"
            _write(root, rel, "target", 12 + k, [2, i, len(att)], {"success": True, "attempt": k, "init_state": i,
                                                                    "split": split}, rng)
            att.append({"cell": "e51_l2/l2_t25c/libero_spatial/6", "compensate": True, "attempt": k, "success": True,
                        "dir": rel, "kind": "target", "length": 12 + k})
        scenes.append({"scene_id": f"l2/libero_spatial_06/t25/i{i:02d}", "kind": "l2", "task": "TS1", "init_state": i,
                       "split": split, "theta_abs": 25, "theta_deg": 25.0 if i % 2 == 0 else -25.0,
                       "prompt": "pick up the bowl", "attempts": att,
                       "targets": [3, 4], "failures": [j for j, a in enumerate(att[:3]) if not a["success"]]})
    (root / "index.json").write_text(json.dumps({"scenes": scenes}))
    return root


@pytest.fixture(scope="module")
def e51_dir(tmp_path_factory):
    return make_e51_dir(tmp_path_factory.mktemp("e51"))


def _ds(e51_dir, history: bool, length: int = 20_000, cf_tasks=(100, 101)):
    return e51_data.E51Dataset(str(e51_dir), f"{_config.CF_ROOT}/data/libero4", list(cf_tasks), 50,
                               _data.CFTransform(NORM, 128, 32), history=history, length=length, seed=42)


def test_dataset_contexts_prompts_and_splits(e51_dir):
    ds = _ds(e51_dir, True)
    s = ds.summary()
    assert s["init_states"] == [0, 1, 29]  # training split only
    assert s["l1_targets"] == 3 * 5 and s["l2_targets"] == 3 * 2
    assert s["frames"]["l1_history"] == s["frames"]["l1_nohist"]  # every L1 target scene has failures
    assert s["frames"]["l2_history"] < s["frames"]["l2_nohist"]  # L2 init 1 has no B0 failure
    scenes = {sc["scene_id"]: sc for sc in json.loads((e51_dir / "index.json").read_text())["scenes"]}
    seen = set()
    for i in range(4000):
        d = ds.draw(i)
        seen.add(d["type"])
        if d["type"] == 4:
            assert d["context"] is None and ds.cf_eps[d["target"]].task_id in (100, 101)
            continue
        t = ds.targets[d["target"]]
        assert t["init_state"] < 30 and 0 <= d["step"] < t["length"]
        assert t["kind"] == ("l1" if d["type"] in (0, 2) else "l2")
        if d["type"] in (2, 3):
            assert d["context"] is None
            continue
        c = d["context"]
        assert c["scene_id"] == t["scene_id"] and c["hidden"] == t["hidden"]
        sc = scenes[t["scene_id"]]
        if t["kind"] == "l1":  # a failure of the same scene under the target's hidden goal (never g's expert success)
            fails = {sc["attempts"][f["attempt"]]["dir"] for f in sc["hidden"][t["hidden"]]["failures"]}
            rec = next(a for a in sc["attempts"] if a["dir"] == c["dir"])
            assert c["dir"] in fails and not (rec["instruction"] == t["hidden"] and rec["success"])
        else:  # one of the same scene's B0 failures (no compensation)
            assert c["dir"] in {sc["attempts"][j]["dir"] for j in sc["failures"]} and "l2_t25/" in c["dir"]
            assert t["init_state"] != 1
    assert seen == {0, 1, 2, 3, 4}
    # every failure of every (scene, hidden goal) can be drawn (uniform), none of another scene
    ctx = {(ds.draw(i)["context"]["scene_id"], ds.draw(i)["context"]["dir"]) for i in range(4000)
           if ds.draw(i)["context"] is not None}
    want = {(k[0], a["dir"]) for k, v in ds.failures.items() for a in v}
    assert ctx == want
    # samples: L1 instruction "", L2 the task's; targets are the stored commands
    tok_empty = _data.CFTransform(NORM, 128, 32).tok.tokenize("", None)[0]
    for i in [i for i in range(300) if ds.draw(i)["type"] in (0, 1, 2, 3)][:8]:
        x, d = ds[i], ds.draw(i)
        t = ds.targets[d["target"]]
        st = np.load(e51_dir / t["dir"] / "state.npy")[d["step"]]
        cur = _data.CFTransform(NORM, 128, 32).current(x["image"]["base_0_rgb"], x["image"]["base_0_rgb"], st,
                                                        "" if t["kind"] == "l1" else "pick up the bowl")
        assert np.array_equal(x["tokens"], cur["tokens"])
        if t["kind"] == "l1":
            assert t["prompt"] == ""
            assert not np.array_equal(x["tokens"], tok_empty)  # the state is in the tokens too
        from libero_icl.episodes import action_chunk

        acts = np.load(e51_dir / t["dir"] / "actions.npy")
        assert np.array_equal(x["actions"], _data.CFTransform(NORM, 128, 32).actions(action_chunk(acts, d["step"], 50)[:, :7]))
        if d["context"] is not None:
            ref = attempt_context(e51_data.load_attempt(str(e51_dir), d["context"]), NORM)
            _equal({k: x[k] for k in ref}, ref)
            assert (x["demo_images"]["base_0_rgb"][:, 0, 0] == x["demo_images"]["base_0_rgb"][0, 0, 0]).all()


def test_dataset_shares_and_same_targets_h_nh(e51_dir):
    h, nh = _ds(e51_dir, True), _ds(e51_dir, False)
    n = 20_000
    counts = h.type_counts(n)
    for c, share in zip(counts, e51_data.DEFAULT_SHARES):
        assert abs(c / n - share) < 0.015, (counts, share)
    assert counts == nh.type_counts(n)
    for i in range(n):
        a, b = h.draw(i), nh.draw(i)
        assert (a["type"], a["target"], a["step"], a["pos"]) == (b["type"], b["target"], b["step"], b["pos"])
        assert b["context"] is None and ((a["context"] is not None) == (a["type"] in (0, 1)))
    for i in [i for i in range(200) if h.draw(i)["type"] in (0, 1)][:3] + [i for i in range(200) if h.draw(i)["type"] > 1][:3]:
        x, y = h[i], nh[i]
        for k in ("tokens", "token_mask", "actions"):
            assert np.array_equal(x[k], y[k]), k
        for c in CAMERAS:
            assert np.array_equal(x["image"][c], y["image"][c])
        assert x["e51_target"] == y["e51_target"] and x["e51_type"] == y["e51_type"]
        assert not bool(y["demo_mask"]) and bool(x["demo_mask"]) == (h.draw(i)["type"] in (0, 1))


def test_dataset_rejects_other_splits_and_bad_scenes(e51_dir, tmp_path):
    with pytest.raises(ValueError):
        e51_data.E51Dataset(str(e51_dir), f"{_config.CF_ROOT}/data/libero4", [100], 50, _data.CFTransform(NORM, 128, 32),
                            history=True, length=10, splits=("train", "val"))
    with pytest.raises(ValueError):
        _ds(e51_dir, True, cf_tasks=(100, 135))  # a held-out task (S1)
    idx = json.loads((e51_dir / "index.json").read_text())
    idx["scenes"][0]["init_state"] = 35  # a test init state marked as training
    bad = tmp_path / "bad"
    bad.mkdir()
    for p in e51_dir.iterdir():
        (bad / p.name).symlink_to(p)
    (bad / "index.json").unlink()
    (bad / "index.json").write_text(json.dumps(idx))
    with pytest.raises(ValueError):
        _ds(bad, True)


# ----------------------------------------------------------------------------------------------------------------------
# configs

def test_e51_configs_recipe_and_root():
    h, nh = _config.get_config("e51_h"), _config.get_config("e51_nh")
    e71 = _config.get_config("e71_h")
    assert isinstance(h, e51_config.E51TrainConfig) and h is e51_config.CONFIGS["e51_h"]
    dh, dnh = dataclasses.asdict(h), dataclasses.asdict(nh)
    assert {k for k in dh if dh[k] != dnh[k]} == {"name", "e51_history"} and h.e51_history and not nh.e51_history
    # E7.1's recipe: every TrainConfig field but the name and the checkpoint directory is e71_h's
    same = {f.name for f in dataclasses.fields(_config.TrainConfig)} - {"name", "checkpoint_base_dir"}
    assert {k: getattr(h, k) for k in same} == {k: getattr(e71, k) for k in same}
    root = os.environ["LL_ROOT"].rstrip("/")
    assert h.checkpoint_base_dir == f"{root}/outputs/checkpoints" and h.e51_dir == f"{root}/data/e51"
    assert "latent_e51" in str(h.checkpoint_dir) and "contextflow_pi05" not in str(h.checkpoint_dir)
    code = ("import contextflow.e51_config as c, contextflow.config as k; print(c.ROOT_PROBLEM); "
            "print('e51_h' in k._CONFIGS); c.require('debug_e51')\n"
            "try:\n    c.require('e51_h')\nexcept RuntimeError as e:\n    print('error', e)")
    for value, registered in ((None, False), ("/high_perf_store3/users/fuhu/zero-wam/libero_latent", False),
                              (os.environ["LL_ROOT"], True)):
        env = {k: v for k, v in os.environ.items() if k != "LL_ROOT"}
        if value is not None:
            env["LL_ROOT"] = value
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                           cwd=str(pathlib.Path(__file__).resolve().parents[2]))
        assert r.returncode == 0, r.stderr[-2000:]
        lines = r.stdout.strip().splitlines()
        assert lines[1] == str(registered), (value, lines)
        assert (lines[0] == "None") == registered and (len(lines) == 3) == (not registered), lines


# ----------------------------------------------------------------------------------------------------------------------
# model and policy

@pytest.fixture(scope="module")
def b0_and_e51():
    b0 = _randomize(_config.get_config("debug_e51_b0").model.create(jax.random.key(1)))
    cfg = _config.get_config("debug_e51").model
    m = cfg.create(jax.random.key(2))
    graphdef, state = nnx.split(m)
    b0_params = nnx.state(b0).to_pure_dict()
    state.replace_by_pure_dict(merge_pretrained(cfg, state.to_pure_dict(), b0_params))
    return b0, nnx.merge(graphdef, state), b0_params


def test_empty_context_equals_b0_fp32_e51(b0_and_e51):
    b0, m, _ = b0_and_e51
    empty = _data.empty_demo(8, 128)
    acts = jnp.asarray(np.random.default_rng(3).normal(size=(2, m.action_horizon, 32)).astype(np.float32))
    noise = jax.random.normal(jax.random.key(4), (2, m.action_horizon, 32))
    for seed in (0, 1):
        l_b0 = b0.compute_loss(jax.random.key(5), _obs(seed), acts, train=True)
        l_m = m.compute_loss(jax.random.key(5), _obs(seed, empty), acts, train=True)
        a_b0 = b0.sample_actions(jax.random.key(6), _obs(seed), noise=noise, num_steps=3)
        a_m = m.sample_actions(jax.random.key(6), _obs(seed, empty), noise=noise, num_steps=3)
        dl, da = float(jnp.max(jnp.abs(l_b0 - l_m))), float(jnp.max(jnp.abs(a_b0 - a_m)))
        print(f"\nE5.1 debug: empty context vs B0 (fp32): loss max |diff| {dl:.2e}, actions max |diff| {da:.2e}")
        assert dl < 1e-5 and da < 1e-5


@pytest.fixture(scope="module")
def history_policy_e51(b0_and_e51):
    from contextflow import history, policy

    _, m, _ = b0_and_e51
    params = nnx.state(m).to_pure_dict()
    mp = pytest.MonkeyPatch()
    mp.setattr(policy._model, "restore_params", lambda path, dtype=None: params)
    try:
        p = history.HistoryPolicy("debug_e51", "unused", seed=0)
    finally:
        mp.undo()
    return p


def test_set_context_arrays(history_policy_e51):
    p = history_policy_e51
    p.set_task("libero_goal", 1)
    empty = p.cache
    s1 = _attempt(40, 1, True, 1)  # a success: set_history_arrays would never use it
    p.set_history_arrays([s1])
    assert _cache_equal(p.cache, empty)
    p.set_context_arrays(s1)
    c1 = p.cache
    assert p.history_info == {"context_attempt": 1, "context_branch": None, "context_steps": 40, "context_source": "bank"}
    assert not _cache_equal(c1, empty) and np.asarray(c1[1]).all()
    p.set_history_arrays([])  # a bank context, then the empty history: back to the empty cache, bit for bit
    assert _cache_equal(p.cache, empty) and p.history_info["context_attempt"] is None
    p.set_context_arrays(s1)
    assert _cache_equal(p.cache, c1)
    p.set_context_arrays(None)
    assert _cache_equal(p.cache, empty) and p.history_info["context_source"] == "bank"
    # stored 8 frames of the runner's --save_context give the same cache as the whole attempt
    fi = _data.uniform_indices(40, 8)
    p.set_context_arrays(dict(s1, top=s1["top"][fi], wrist=s1["wrist"][fi], frame_index=fi))
    assert _cache_equal(p.cache, c1)


# ----------------------------------------------------------------------------------------------------------------------
# probe

def test_probe_items(e51_dir):
    from contextflow.e51_probe import L2_EVERY, probe_items

    items, info = probe_items(str(e51_dir), 50)
    l1, l2 = items["l1"], items["l2"]
    # L1: every frame of every target of the 2 validation scenes (5 targets each)
    idx = json.loads((e51_dir / "index.json").read_text())
    val = [s for s in idx["scenes"] if s["split"] == "val"]
    n1 = sum(s["attempts"][j]["length"] for s in val if s["kind"] == "l1" for g in s["hidden"].values() for j in g["targets"])
    assert len(l1) == n1 and info["frames"]["l1"] == n1
    for x in l1:
        sc = next(s for s in val if s["kind"] == "l1" and f"{s['group']}/{s['init_state']}" == x["scene"])
        fails = {sc["attempts"][f["attempt"]]["dir"] for f in sc["hidden"][x["hidden"]]["failures"]}
        assert x["a"]["dir"] in fails  # (a) a failure of the same scene under the same hidden goal
        assert f"init_{sc['init_state']:02d}" not in x["b"]["dir"]  # (b) another validation scene
        assert x["prompt"] == ""
    n2 = sum(len(range(0, s["attempts"][j]["length"], L2_EVERY)) for s in val if s["kind"] == "l2" and s["failures"]
             for j in s["targets"])
    assert len(l2) == n2 and all(x["step"] % L2_EVERY == 0 for x in l2)
    for x in l2:
        i = int(x["scene"].split("/")[1])
        assert "l2_t25/" in x["a"]["dir"] and f"init_{i:02d}/" in x["a"]["dir"]  # (a) a B0 failure of the same scene
        assert x["b"] is not None and "l2_t25/" in x["b"]["dir"] and f"init_{i:02d}/" not in x["b"]["dir"]  # (b) another


# ----------------------------------------------------------------------------------------------------------------------
# train.py

def test_train_debug_e51(tmp_path, e51_dir, caplog):
    """train.py end to end on CPU: debug B0 (3 steps, saves step 2), then the debug E5.1 model from it on the small E5.1
    directory: the five sample types are logged, the parameter report says only the compressors are new, training stays
    finite.

    train.main turns on JAX's persistent compilation cache (~/.cache/jax), and CPU executables read back from it
    compute wrong losses and crash (libero_latent PROGRESS.md, E7.1 M1). The debug B0 here is the same computation as
    test_e71's debug B0, so this test must not write cache entries: test_e71 read them back and got the losses
    2.2026 / 2.2142 / 2.4525 and a segfault (logs/train/m1/cf_tests_880ddac.log). Entries are written only for
    compilations longer than jax_persistent_cache_min_compile_time_secs; it is set out of reach while this test runs."""
    import logging

    import flax.traverse_util as traverse_util

    from contextflow import train as _train
    from openpi.models import model as _model

    cache = pathlib.Path("~/.cache/jax").expanduser()
    before = sorted(cache.iterdir()) if cache.exists() else []
    old = jax.config.jax_persistent_cache_min_compile_time_secs
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1e9)
    try:
        b0_cfg = dataclasses.replace(_config.get_config("debug_e51_b0"), checkpoint_base_dir=str(tmp_path),
                                     exp_name="b0", num_train_steps=3, save_interval=2)
        _train.main(b0_cfg)
        cfg = dataclasses.replace(_config.get_config("debug_e51"), checkpoint_base_dir=str(tmp_path), exp_name="t",
                                  e51_dir=str(e51_dir), num_train_steps=3, save_interval=2,
                                  init_params=str(b0_cfg.checkpoint_dir / "2" / "params"))
        with caplog.at_level(logging.INFO):
            _train.main(cfg)
    finally:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", old)
    assert (sorted(cache.iterdir()) if cache.exists() else []) == before  # no cache entry written by this test
    text = caplog.text
    assert "e51 sample types over all 6 indices (l1_history, l2_history, l1_nohist, l2_nohist, libero4)" in text
    assert "e51 batch 1: sample types" in text and "target digest" in text
    rep = json.loads((cfg.checkpoint_dir / "param_report.json").read_text())
    assert rep["all_checkpoint_tensors_loaded"] and not rep["shape_mismatch"] and rep["random_ctx"] == 0
    assert set(rep["new_by_module"]) == {"demo_image_comp", "demo_state_comp", "demo_action_comp"}
    for run in (b0_cfg, cfg):
        saved = traverse_util.flatten_dict(_model.restore_params(run.checkpoint_dir / "2" / "params", restore_type=np.ndarray),
                                           sep="/")
        assert all(np.isfinite(np.asarray(v, np.float64)).all() for v in saved.values()), run.name
