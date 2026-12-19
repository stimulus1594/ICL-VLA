from types import SimpleNamespace

import dual
import lift_metrics as metrics
import numpy as np
import open_run as run
import open_samples as samples
import phase4
import pick
import pytest
import splits
import visual_match as vm
from protocol import array_hash, atomic, read
from test_gates import Probe


def test_states():
    for name, high, started, lost, expect in [
        ("empty", False, False, False, 1),
        ("empty", False, True, False, 2),
        ("empty", False, True, True, 0),
        ("other", True, True, False, 0),
        (dual.OBJECTS[0], False, True, False, 2),
        (dual.OBJECTS[0], True, True, False, 3),
    ]:
        assert phase4.label(name, high, dual.OBJECTS[0], started, lost) == expect
    a, b, c, d = np.eye(4)
    assert phase4.decide(b, False, 0, 0)[0] == "READY"
    assert phase4.decide(a, False, 0, 0)[0] == "NOT_READY"
    assert phase4.decide(d, True, 0.01, 0)[0] == "EXECUTING"
    assert phase4.decide(d, True, 0.026, 0)[0] == "DONE"
    assert phase4.decide(c, True, 0.026, 0)[0] == "EXECUTING"
    assert phase4.decide(a, True, 0, 0)[0] == "EXECUTING"
    assert phase4.decide(a, True, 0, 1)[0] == "NOT_READY"


def test_three_consecutive_lift_steps(monkeypatch):
    class Sensor:
        def __init__(self):
            self.ids = {"a": 0}
            self.heights = {"a": 0.0}

        def update(self, t):
            self.counts = {"a": t}
            self.last = ["a"] if t >= 3 else []
            self.inner = SimpleNamespace(
                sim=SimpleNamespace(data=SimpleNamespace(body_xpos=np.array([[0, 0, 0.03 if t != 4 else 0]])))
            )

    monkeypatch.setattr(dual, "Contacts", lambda *args: Sensor())
    monitor = phase4.Lift(None, None)
    for i in range(1, 4):
        monitor.update(i)
    assert monitor.observation() == ("a", True)
    monitor.update(4)
    assert monitor.observation() == ("a", False)
    assert monitor.at["a"] == 3


def test_motion_and_geometry():
    t = np.zeros((16, 224, 224, 3), np.uint8)
    t[9:, :56, :56] = 255
    z = np.zeros((16, 16, 16, 4), np.float32)
    z[:, :4, :4] = 1
    a = vm.descriptor(z, t, 0.0, 1.0)
    assert a.shape == (16, 12) and (a[:, :4] == 1).all()
    assert not set(samples.TRAIN_IDS) & set(samples.UNSEEN)
    assert {k for _, k in samples.cases()} == {2, 3, 4}


def toy_alignment():
    rng = np.random.default_rng(1)
    n = 18
    k = 6
    d = 24
    scene = rng.normal(0, 0.025, (n, 16, d))
    demo = rng.normal(0, 0.02, (n, 2, k, 16, d * 3))
    uv = np.empty((n, k, 2), "f")
    grid = np.array(vm.anchors(16))
    for i in range(n):
        for j, loc in enumerate(rng.permutation(16)[:k]):
            scene[i, loc, j] += 1
            demo[i, :, j, :, j] += 1
            uv[i, j] = grid[loc]
    xyz = np.concatenate([(uv - 0.5) * 0.4, rng.uniform(0.02, 0.08, (n, k, 1))], -1)
    return {
        "scene": scene.astype("f"),
        "demo": demo.astype("f"),
        "uv": uv,
        "xyz": xyz.astype("f"),
        "validation": np.arange(n) >= 14,
    }


def test_class_free_match():
    d = toy_alignment()
    w, info = vm.train(d, lambda *args: None, steps=60)
    assert info["best"]["human_top1"] > 0.75 and info["best"]["robot_top1"] > 0.75
    assert not any("class" in k or "prototype" in k for k in w)
    q = d["demo"][:1, 0, :3]
    first = vm.predict(w, w, q, d["scene"][:1])
    second = vm.predict(w, w, q[:, ::-1], d["scene"][:1])
    np.testing.assert_allclose(first[2], second[2][:, ::-1], atol=1e-5)
    perm = np.arange(16)[::-1]
    logits = vm.predict(w, w, q, d["scene"][:1, perm])[0]
    np.testing.assert_allclose(first[0][:, :, perm], logits, atol=1e-5)


def test_phase_learning():
    data = []
    for i in range(24):
        pair = []
        for j in (0, 1):
            states = []
            x = []
            for t in range(12):
                s = np.array(
                    [
                        0.15 * j,
                        0,
                        0.15 if t == 0 else 0.04 if t < 8 else 0.09,
                        0,
                        0,
                        0,
                        0.04 if t < 6 else 0.015,
                        -0.02,
                    ],
                    np.float32,
                )
                x.append(phase4.signals(s, states, np.zeros((224, 224, 3), np.uint8)))
                states.append(s)
            pair.append(
                {
                    "x": np.stack(x),
                    "held": ["empty"] * 6 + [dual.OBJECTS[j]] * 6,
                    "high": [False] * 8 + [True] * 4,
                    "goal": np.array([0.15 * j, 0, 0.04]),
                }
            )
        r = phase4.annotations(pair)
        r["episode"] += 2 * i
        r["validation"] = np.full(len(r["x"]), i >= 18)
        data.append(r)
    data = {k: np.concatenate([r[k] for r in data]) for k in data[0]}
    assert data["x"].shape[1] == 87
    w, info = phase4.train(data, lambda *args: None, steps=100)
    assert info["best"]["timely"] == 12 and w["out"].shape == (48, 4)


def test_real_render_and_old_versus_new(tmp_path, monkeypatch):
    import on_policy

    class Fake(Probe):
        target = np.array([0.0, 0.0, 0.0], np.float32)
        select = lambda *a: None
        clock = lambda *a: None

        def decision(self, state, wrist):
            return ("READY" if self.t == 1 else "EXECUTING"), np.array([0, 0, 1, 0])

    top, ids, _, _ = samples.view(0, 2)
    assert not set(ids) & set(samples.UNSEEN) and top.shape == (224, 224, 3)
    monkeypatch.setattr(splits, "WINDOW", 10)
    c = next(splits.scenes("human"))
    fx, _truth = splits.certify(c)
    loc = splits.geometry(c, "native")[1]
    a = Fake()
    a.debug = None
    a.four_on = False
    rgb = np.zeros((16, 224, 224, 3), np.uint8)
    old = pick.rollout(a, c, rgb, 1, "learned", "native", fx["native"], loc, tmp_path / "old.npz")
    a.four_on = True
    new = pick.rollout(a, c, rgb, 1, "learned", "native", fx["native"], loc, tmp_path / "new.npz")
    assert old["steps"] == 0 and new["steps"] == 10 and old["proposal"] == new["proposal"]
    assert new["view"] == old["view"] and new["noise"] == old["noise"]
    import teachers

    monkeypatch.setattr(teachers, "HORIZON", 10)
    f = tmp_path / "fresh"
    f.mkdir()
    row = phase4.capture(a, next(on_policy.cases()), rgb, 1, f)
    assert row["x"].shape == (2, 79) and row["actions"].shape == (10, 7)
    assert row["high"].tolist() == [False, False]


def test_upstream_ids():
    from protocol import ROOT

    for role, sha in run.OLD.items():
        d = read(ROOT / f"reports/jv_transfer_1219/jvtx19-{role}/done.json")
        assert d["sha"] == sha and d["verified_after"] and d["code"] == run.PARENT
    assert run.limits("human", "evaluate") == 4800 and run.limits("stress", "evaluate") == 3840


def test_scoring_and_negative_control(tmp_path, monkeypatch):
    c = next(zz for zz in splits.scenes("stress") if zz["kind"] == "extra")
    fx = {
        "clean": True,
        "eligible": True,
        "native": {"a": True, "b": True, "state": "native"},
        "swapped": {"a": True, "b": True, "state": "swapped"},
    }
    monkeypatch.setattr(splits, "certify", lambda c: (fx, None))
    monkeypatch.setattr(splits, "geometry", lambda c, pos: (pos, {}, None))
    bank = np.random.default_rng(29).integers(256, size=(2, 16, 224, 224, 3), dtype=np.uint8)
    monkeypatch.setattr(splits, "rgb_pair", lambda *args: bank)
    model = SimpleNamespace(variant=lambda v: None)

    def fake(actor, scene, frames, q, m, pos, fixture, locations, path):
        code = path.stem.split("_")[-1]
        t = metrics.target(scene, code)
        return {
            "state": pos,
            "view": pos,
            "support": array_hash(frames),
            "noise": "x",
            "proposal": "z",
            "status": "DONE",
            "first_status": "READY",
            "steps": 110,
            "slot": q - 1 if q else -1,
            "first": t,
            "grasp_step": 95,
            "lift_step": 105,
            "stopped": m == "learned",
            "held_high_at_end": True,
            "predicted": {"nearest": t, "base": "p", "distance_cm": {t: 0.0}},
        }

    monkeypatch.setattr(pick, "rollout", fake)
    row = pick.sample(c, model, tmp_path, pick.VARIANTS, set(), lambda i: None)
    info = metrics.summarize([row])["human_extra"]["scores"]["both_learned_dual"]
    assert info["paired"]["complete"]["all_success"] == 1
    row["rows"]["phase"]["native_learned_AB1"]["proposal"] = "wrong"
    with pytest.raises(ValueError):
        metrics.audit(row)


def test_transfer(tmp_path, monkeypatch):
    out = tmp_path / "runs" / "jvoc20-match" / "node" / "work" / "out"
    out.mkdir(parents=True)
    monkeypatch.setattr(run, "ROOT", out.parent)
    monkeypatch.setenv("FLEET_SHA", "a" * 40)
    path = out / "match.npz"
    path.write_bytes(b"verified")
    meta = run.identity("match", "jvoc20")
    atomic(out / "ready.json", dict(meta, sha=run.file_hash(path), verified_after=True))
    assert run.release("match", "jvoc20")[1] == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.release("match", "jvoc20")


def test_fitted_modules_and_physical_clock(tmp_path):
    import heads
    from open_policy import Policy

    model = Policy.__new__(Policy)
    model.original = model.aligned = ({}, {})
    model.configure()
    with pytest.raises(ValueError):
        model.variant("both")
    zeros = lambda *shape: np.zeros(shape, dtype=np.float32)
    four = {
        "w1": zeros(87, 96),
        "w2": zeros(96, 48),
        "out": zeros(48, 4),
        "mean": zeros(87),
        "scale": np.ones(87, np.float32),
        "b1": zeros(96),
        "b2": zeros(48),
        "bias": zeros(4),
    }
    match = {
        "q": zeros(3456, 96),
        "k": zeros(1152, 96),
        "qm": zeros(3456),
        "qs": np.ones(3456, np.float32),
        "km": zeros(1152),
        "ks": np.ones(1152, np.float32),
        "select": zeros(96, 1),
        "height": zeros(96, 1),
        "calibration": zeros(9, 2),
    }
    paths = [tmp_path / f"{name}.npz" for name in run.FITS]
    for path, weights in zip(paths, [four, match], strict=True):
        heads.save(path, weights)
    model.install_new(*(run.prior.parameters(p) for p in paths))
    for variant, flags in zip(
        pick.VARIANTS, [(False, False), (True, False), (False, True), (True, True)], strict=True
    ):
        model.variant(variant)
        assert (model.four_on, model.open_on) == flags
    model.video = np.zeros((16, 224, 224, 3), np.uint8)
    model.vision = lambda frames: zeros(len(frames), 16, 16, 1152)
    model.cache_rgb = {}
    model.identify(model.video[0], 1, {"spans": np.array([[[0, 0.5], [0.5, 1]]])})
    assert model.debug["span"] == [0.5, 1.0] and "class_probs" not in model.debug
    model.op_time = None
    model.op_history = []
    model.rejects = 0

    def step(t, bias, rise):
        model.clock(t)
        model.four["bias"].fill(0)
        model.four["bias"][bias] = 8
        s = zeros(8)
        s[2] = rise
        return model.decision(s, model.video[0])[0]

    assert step(0, 1, 0) == "READY"
    assert step(5, 0, 0) == step(5, 0, 0) == "EXECUTING"
    assert model.rejects == 1
    assert step(10, 3, 0.02) == "DONE"
    assert len(model.op_history) == 3
