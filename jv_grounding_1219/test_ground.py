"""Tests do not require production weights or held demonstration videos."""

import ground_agent as ga
import ground_data as gd
import ground_eval as ge
import ground_model as gm
import ground_run as run
import jax
import jax.numpy as j
import numpy as np
import pytest
import teachers
from protocol import atomic


def tiny():
    rng = np.random.default_rng(23)
    batch = 48
    xy = rng.uniform(0.2, 0.8, (batch, 2, 2)).astype(np.float32)
    pos = np.concatenate([0.5 * (xy - 0.5), np.full((batch, 2, 1), 0.05)], axis=-1)
    obs = rng.normal(0, 0.02, (batch, 16, 6))
    for i in range(batch):
        for target in [0, 1]:
            obs[i, :, target] += np.exp(
                -np.sum(((np.asarray(gm.grid(16)) - xy[i, target]) * 4) ** 2, axis=-1)
            )
    labels = np.tile(np.eye(2), (batch, 1, 1))
    demos = np.tile(np.eye(2, 18), (batch, 1, 1)) + rng.normal(0, 0.1, (batch, 2, 18))
    cmds = np.zeros((batch, 2, 25, 5, 7))
    cmds[:, :, :, :, :3] = 2 * pos[:, :, None, None, :]
    return {
        "scene": obs,
        "demo": demos,
        "cmd": cmds,
        "xyz": pos,
        "uv": xy,
        "state": np.zeros((batch, 2, 25, 8)),
        "base": np.zeros_like(cmds),
        "label": labels,
        "validation": np.arange(batch) >= 40,
    }


def test_match_action_and_reload(tmp_path):
    data = tiny()
    p, norm, info = gm.train(data, lambda step, z: None, steps=150)
    assert info["best"]["loss"] < info["history"][0]["loss"]
    assert info["best"]["id_acc"] > 0.9 and info["best"]["target_closer"] > 0.7
    path = tmp_path / "head.npz"
    sha = gd.save_weights(path, p, norm)
    fn, stat = gd.load_weights(path, sha)
    q = lambda v: j.asarray(v, dtype=j.float32)
    assert all(np.isfinite(v).all() for v in stat.values())
    _, _, _, goals = gm.ground(fn, stat, q(data["demo"][:3]), q(data["scene"][:3]))
    a = gm.command(fn, goals[0, 0], j.zeros(8), j.asarray(0), j.zeros((5, 7)))
    b = gm.command(fn, goals[0, 1], j.zeros(8), j.asarray(0), j.zeros((5, 7)))
    assert a.shape == (5, 7) and np.max(abs(a)) <= 1 and np.linalg.norm(a - b) > 0.01
    with pytest.raises(ValueError):
        gd.load_weights(path, "bad")


def test_calibration_not_order_dependent():
    d = tiny()
    original = gm.normalization(d)["calibration"]
    for key in ("uv", "xyz", "label"):
        d[key][::2] = d[key][::2, ::-1].copy()
    np.testing.assert_allclose(original, gm.normalization(d)["calibration"])


def test_feature_shapes():
    import network

    graph, state = network.fresh()
    s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, j.bfloat16), state)
    z = jax.eval_shape(gm.features(graph), s, jax.ShapeDtypeStruct((16, 224, 224, 3), j.uint8))
    assert z.shape == (16, 16, 16, 1152)


def test_matched_train_only(monkeypatch, tmp_path):
    import arena

    monkeypatch.setattr(gd, "OUT", tmp_path)
    cases = list(teachers.cases())
    assert len(cases) == 60
    for i, c in enumerate(cases):
        atomic(gd.folder(i) / "verified.json", {"case": c, "eligible": i != 9})
    table = gd.manifest()
    for i, s in table.items():
        a, b = cases[i], cases[s]
        assert a["task"] != b["task"] and a["init"] != b["init"] and a["split"] == b["split"]
        assert a["task"] not in ("object05", "object07") and max(a["init"], b["init"]) < 30
    with pytest.raises(ValueError):
        arena.task_data("object05", grounding_train=True)
    with pytest.raises(ValueError):
        arena.task_data("object00")


def test_actual_twin_and_projection():
    c = next(teachers.cases())
    d = teachers.make(c)
    assert d is not None and d["video"].shape == (2, 2, 16, 224, 224, 3)
    np.testing.assert_array_equal(d["top"][:, 0, 0], d["top"][:, 1, 0])
    np.testing.assert_array_equal(d["state"][:, 0, 0], d["state"][:, 1, 0])
    assert (d["first"] < d["lift"]).all()
    x, y = d["top"][:, 0, 0]
    delta = np.abs(x.astype(float) - y).mean(-1)
    for uv in d["uv"][:, 0].reshape(-1, 2):
        col, row = np.rint(uv * 224).astype(int)
        assert delta[row - 13 : row + 14, col - 13 : col + 14].mean() > delta.mean()
    with pytest.raises(ValueError):
        ga.features(None, d, d, 0)


def test_cross_source_cache_interface():
    class Probe:
        def vision(self, frames):
            return np.broadcast_to(
                frames[:, 0, 0, :][:, None, None, :].astype(np.float32), (len(frames), 16, 16, 3)
            )

        def set_demo(self, rgb, present):
            assert rgb.shape == (16, 224, 224, 3) and present

        def query(self, *args):
            assert args[4] == 0 and not args[3][-1].any()
            return np.ones((5, 7)), {}

    x = np.zeros((2, 2, 25, 224, 224, 3), np.uint8)
    d = {
        "start": np.array(["a"]),
        "top": x,
        "wrist": x,
        "state": np.zeros((2, 2, 25, 8)),
        "actions": np.ones((2, 2, 25, 5, 7)),
        "uv": np.zeros((2, 2, 2, 2)),
        "xyz": np.zeros((2, 2, 2, 3)),
    }
    s = {"start": np.array(["b"]), "video": x[:, :, :16]}
    result = ga.features(Probe(), d, s, 37)
    assert result["base"].shape == (2, 2, 25, 5, 7) and result["demo"].shape == (2, 2, 9)
    assert result["state"].shape == (2, 2, 25, 8)


def test_ground_query_and_invalid(monkeypatch):
    import policy_head
    import runtime

    x = ga.GroundPolicy.__new__(ga.GroundPolicy)
    d = tiny()
    x.adapter = (gm.initialize(d), gm.normalization(d))
    x.use_adapter = True
    x.auto_mode = False
    x.cache_rgb = {}
    x.video = np.random.default_rng(20).integers(256, size=(16, 224, 224, 3), dtype=np.uint8)
    x.predict = jax.jit(gm.ground)
    x.correct = jax.jit(gm.command)
    x.target = None
    x.debug = None
    x.clock(0)
    x.vision = lambda frames: np.ones((len(frames), 16, 16, 6), np.float32)
    info = {"spans": np.array([[[0, 0.5], [0.5, 1]]]), "request_valid": np.array([True])}
    monkeypatch.setattr(policy_head.Policy, "query", lambda *a: (np.zeros((5, 7), np.float32), info))
    args = (x.video[0], x.video[0], np.zeros(8, np.float32), runtime.history_inputs())
    x.query(*args, -1, None)
    assert x.debug is None
    act, _ = x.query(*args, 1, None)
    assert act.shape == (5, 7) and x.debug["span"] == [0.5, 1.0]
    x.clock(5)
    x.query(*args, 1, None)
    assert x.debug["command_count"] == 2
    with pytest.raises(ValueError):
        x.clock(125)
    stats = ge.diagnostic(x.debug, np.array([[0.1, 0, 0.05], [-0.1, 0, 0.05]]), "AB2")
    assert np.isfinite(stats["error_cm"])


def test_adapter_transfer(tmp_path, monkeypatch):
    root = tmp_path / "runs" / "jvgm19-human-05" / "machine" / "work"
    train = tmp_path / "runs" / "jvgm19-fit" / "other" / "work" / "out"
    monkeypatch.setenv("FLEET_SHA", "b" * 40)
    monkeypatch.setattr(run, "ROOT", root)
    assert run.adapter("jvgm19-fit") is None
    m = run.stamp("fit", "pairs", "jvgm19-fit")
    train.mkdir(parents=True)
    p = train / "grounding.npz"
    p.write_bytes(b"model")
    atomic(train / "release.json", dict(m, adapter_sha=run.file_hash(p), steps=20, verified_after=True))
    assert run.adapter("jvgm19-fit")[0] == p
    p.write_bytes(b"drift")
    with pytest.raises(ValueError):
        run.adapter("jvgm19-fit")
    with pytest.raises(ValueError):
        run.adapter("../other")


def test_two_layout_paired_recount(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import dual
    import fixtures
    import object_plan as op

    actor = SimpleNamespace(debug=None, clock=lambda step: None)
    fx = {
        "native": {"a": True, "b": True, "state": "n"},
        "swapped": {"a": True, "b": True, "state": "s"},
        "eligible": True,
        "clean": True,
    }
    monkeypatch.setattr(fixtures, "certify", lambda c: fx)
    monkeypatch.setattr(
        fixtures,
        "geometry",
        lambda c, t: {
            "state": fx[t]["state"],
            "poses": {dual.OBJECTS[0]: [0.0, 0.0, 0.04], dual.OBJECTS[1]: [0.2, 0.0, 0.07]},
        },
    )
    bank = op.clips(*np.random.default_rng(3).integers(256, size=(2, 16, 224, 224, 3), dtype=np.uint8))
    monkeypatch.setattr(op, "videos", lambda *args: bank)

    def fake(a, c, rgb, q, mode, fixture, path, **kwargs):
        from protocol import array_hash

        assert kwargs["max_steps"] == 125
        code = path.stem.split("_")[-1]
        label = int(op.expected(code) == dual.OBJECTS[1])
        a.debug = {
            "class_probs": [1 - label, label],
            "predicted_xyz": [0.2 * label, 0.0, 0.07],
            "span": [0.1, 0.8],
            "peak_patch": 7,
            "base_proposal": "before",
        }
        return {
            "first_object": op.expected(code) if a.use_adapter else None,
            "steps": 25,
            "grasp_step": 12 if a.use_adapter else None,
            "lift_step": 18 if a.use_adapter else None,
            "stopped": False,
            "first_status": "AUTO" if mode == "auto" else "EXECUTE",
            "slot": -1 if q is None else q - 1,
            "scene": fixture["state"],
            "view": fixture["state"],
            "noise": "fixed",
            "support": array_hash(rgb),
            "predicted": 2,
            "verbs": ["grasp", "grasp"],
            "proposal": "after" if a.use_adapter else "before",
            "initial_logits": [1.0, -1.0],
            "status": "EXECUTE",
        }

    monkeypatch.setattr(dual, "run_one", fake)
    c = op.cases("human", "object05")[0]
    a, b = [ge.sample(c, {}, actor, tmp_path, mode, lambda n: None) for mode in ("baseline", "adapted")]
    result = ge.assess([a], [b])
    d = result["diagnostics"]["free_dual"]
    assert d["adapted_all_targets_both_layouts"] == 1 and d["native"]["distinct_id_hits"] == 4
    assert result["adapted"]["by_mode"]["free"]["position"]["dual"]["total"]["identity_correct"] == 4
    b["rows"]["native_free_AB1"]["grounding"]["base_proposal"] = "drift"
    with pytest.raises(ValueError):
        ge.compare(a, b)


def test_fitted_release_without_touching_frozen_tree(tmp_path, monkeypatch):
    import protocol
    import run_objects

    root = tmp_path / "runs" / "jvgm19-fit" / "machine" / "work"
    out = root / "out"
    for m in (run, protocol):
        monkeypatch.setattr(m, "OUT", out)
        monkeypatch.setattr(m, "ROOT", root)
    for k, v in [
        ("FLEET_RUN", "jvgm19-fit"),
        ("FLEET_SHA", "f" * 40),
        ("FLEET_GPU_COUNT", "8"),
        ("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"),
    ]:
        monkeypatch.setenv(k, v)
    checks = []
    monkeypatch.setattr(run_objects, "verify", lambda: checks.append(True))

    def simulate(src, task, origin, stage):
        if stage == "fit":
            d = tiny()
            h = gd.save_weights(out / "grounding.npz", gm.initialize(d), gm.normalization(d))
            atomic(out / "fitted.json", {"adapter_sha": h, "verified_groups": 51, "steps": 1400})
        return {"cells": 60, "processed": 51}

    monkeypatch.setattr(run, "group", simulate)
    assert run.run("fit", "pairs", "jvgm19-fit") == 0 and len(checks) == 2
    path, sha = run.adapter("jvgm19-fit")
    assert gd.load_weights(path, sha)[0]["chunk"].shape[-1] == 35
