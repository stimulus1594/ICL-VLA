import confirm_score as old
import correspond
import numpy as np
import object_plan as op
import pick
import point_actor as actor
import point_net as geo
import point_run as run
import point_scenes as scenes
import point_score as score
import point_trials as trials
import pytest
import splits
import torch
from confirm_agent import Frozen
from protocol import atomic, file_hash
from test_gates import Probe


def test_split_and_positions():
    p = [scenes.plan(i, j) for i in range(scenes.BLOCKS) for j in range(scenes.BLOCK)]
    assert len(p) == len({e[3] for e in p}) == 576 and sum(r[2] for r in p) == 72
    assert {r[1] for r in p if r[2]} == set(range(24, 30))
    assert {r[1] for r in p if not r[2]} == set(range(24))
    assert not set(scenes.src.UNSEEN) & set(scenes.src.TRAIN_IDS)
    for k in range(10):
        q = scenes.uniform(np.random.default_rng(k))
        assert np.min(np.linalg.norm(q[:, None] - q[None], axis=-1) + np.eye(6)) > 0.115


def test_decode_two_points_not_average():
    uv = np.array([[[110.8, 116.4], [154.6, 137.7]]]) / 224
    xyz = np.array([[[0.0, 0.0, 0.015], [0.0, 0.0, 0.07]]])
    lab = geo.labels(uv, xyz)[0]
    lab[0] = 12 * (lab[0] - 0.55)
    r = geo.peaks(lab, np.zeros((11, 2), "f"))
    assert len(r["uv"]) == 2
    o = r["uv"][:, 0].argsort()
    np.testing.assert_allclose(r["uv"][o], uv[0], atol=1e-5)
    np.testing.assert_allclose(r["xyz"][o, 2], xyz[0, :, 2], atol=1e-5)


def test_visual_boundary_without_fixed_half():
    for k in (5, 8, 10):
        x = np.zeros((16, 224, 224, 3), dtype=np.uint8)
        x[k:] = 220
        cut = k / 16 + 0.07
        assert correspond.window(x, (0.0, cut), True)[-1] == k - 1
        assert correspond.window(x, (cut, 1.0), True)[0] == k
    x.fill(0)
    assert np.array_equal(correspond.window(x, (0.15, 0.65), True), correspond.window(x, (0.15, 0.65), False))


def test_treatment_separation():
    goal = np.array([0.2, 0.1, 0.06])
    for role in trials.EVAL:
        for arm in trials.BRANCHES[role]:
            _, p, k = trials.condition(role, arm, goal)
            if arm not in ("height", "nearest"):
                assert p is None and k == 0
            else:
                assert p.shape == ((1,) if arm == "height" else (3,)) and role == "depth"
    with pytest.raises(ValueError):
        actor.Policy.__new__(actor.Policy).start(None, "point", point=goal)
    with pytest.raises(ValueError):
        actor.Policy.__new__(actor.Policy).start(None, "nearest")
    arr = np.tile(np.linspace(-0.5, 0.5, 7, dtype=np.float32), (5, 1))
    arr[1:, 2] = 0.9
    for factor in actor.GAINS.values():
        altered = actor.gain(arr, factor)
        np.testing.assert_equal(altered[:, [0, 1, 3, 4, 5, 6]], arr[:, [0, 1, 3, 4, 5, 6]])
        np.testing.assert_equal(altered[0], arr[0])
        assert np.isclose(altered[1, 2], min(0.9 * factor, 1.0))


def test_ranker_permutation_and_cold_load():
    torch.manual_seed(5)
    x = torch.randn(2, 256, correspond.FEATURES)
    u = torch.rand(2, 5, 2)
    v = torch.randn(2, 8, 256, correspond.FEATURES)
    f = correspond.similarity(x, u, v)
    net = correspond.Scorer()
    w = net(f)
    torch.testing.assert_close(w[:, [4, 0, 1, 2, 3]], net(correspond.similarity(x, u[:, [4, 0, 1, 2, 3]], v)))
    w.sum().backward()
    assert all(torch.isfinite(a.grad).all() for a in net.parameters())
    rr = correspond.Reader({k: a.numpy() for k, a in net.state_dict().items()})
    np.testing.assert_allclose(w[0].detach().numpy(), rr.rank(f), atol=1.0e-5)
    assert correspond.baseline(f).shape == (2, 5)


def test_ensemble_ingests_rgb_and_is_blind_to_truth():
    model = actor.Policy.__new__(actor.Policy)
    model.video = np.zeros((16, 224, 224, 3), np.uint8)
    model.cache_rgb = {}
    model.vision = lambda frames: np.ones((len(frames), 16, 16, 1152), "f")
    p = geo.save_params(geo.Centers(), np.zeros((128, 128, 3), "f"), np.zeros((11, 2), "f"))
    q = {k: v.numpy() for k, v in correspond.Scorer().state_dict().items()}
    models = {f"{name}{i}": val for i in range(3) for name, val in [("detector", p), ("reader", q)]}
    en = actor.Ensemble(models)
    props, f = en.locate(model.video[0], model)
    r = en.rank(model, f, props, (0.0, 1.0), True)
    assert len(r["votes"]) == 3 and 0 <= r["selected"] < len(props["uv"])


def test_reference_and_fake_live_arms(monkeypatch):
    def identify(self, *args):
        self.target = np.array([0.1, 0.2, 0.3], "f")
        self.debug = {"predicted_xyz": self.target.tolist(), "used_xyz": self.target.tolist(), "span": [0, 1]}

    monkeypatch.setattr(Frozen, "identify", identify)
    model = actor.Diagnostic.__new__(actor.Diagnostic)
    model.mode = "height"
    model.privileged = np.array([0.02])
    model.original = ("preserve",)
    model.identify(None, None, None)
    np.testing.assert_allclose(model.target, [0.1, 0.2, 0.02])
    assert model.original == ("preserve",) and model.privileged is None
    assert run.limits("human", "evaluate") == run.limits("robot", "evaluate") == 2688
    assert run.limits("gain", "evaluate") == run.limits("depth", "evaluate") == 1152


def test_integrity_and_recount(tmp_path):
    import copy

    from protocol import read

    for role in trials.EVAL:
        for rank in range(run.width(role)):
            out = []
            for c in trials.cases(role)[rank :: run.width(role)]:
                ref = old.reference("stress" if c["shift"] else c["source"])[old.key(c)]
                row = {k: ref[k] for k in ("fixture", "case", "videos")}
                row["rows"] = {}
                for p, k, a in trials.options(role):
                    tag = op.branch(p, "learned", k)
                    b = ref["rows"]["phase"][tag]
                    end = {
                        "first": pick.target(c, k),
                        "t": 105,
                        "grasp": 95,
                        "lift": 104,
                        "held_high": True,
                        "status": "DONE",
                        "confirm_from": 105,
                        "prefix": b["trajectory"],
                    }
                    stops = {
                        n: dict(end, t=105 + delay) for n, delay in [("phase", 0), ("one", 1), ("next", 5)]
                    }
                    stops["free"] = dict(end, t=125, status="TIMEOUT")
                    d = {
                        "baseline": "z",
                        "base_xy_cm": 0.0,
                        "min_cm": 0.0,
                        "chosen_cm": 0.0,
                        "base_z_cm": 0.0,
                        "is_nearest": True,
                        "proposals": "p",
                        "number": 6,
                        "any_close": True,
                        "close": True,
                        "identity_correct": True,
                        "selected": 0,
                        "votes": [1, 1, 1],
                        "seed_correct": [True] * 3,
                        "simple_correct": True,
                        "indices": list(range(8)),
                    }
                    controls = {n: {"t": None, "held": False, "lag": None} for n in score.audit_time.EXTRA}
                    x = {
                        "intervention": a,
                        "privileged": a in ("height", "nearest"),
                        "gain": trials.GAINS.get(a, 1.0),
                        "scene": b["state"],
                        "noise": b["noise"],
                        "slot": b["slot"],
                        "support": b["support"],
                        "view": b["view"],
                        "diagnostics": d,
                        "location": {
                            "base": "a",
                            "span": [0, 0.6],
                            "used": "same",
                            "xy_cm": 0.0,
                            "z_cm": 0.0,
                        },
                        "stops": stops,
                        "controls": controls,
                    }
                    row["rows"].setdefault(a, {})[tag] = x
                out.append(row)
            run.old.compact(tmp_path / f"part{rank}.json", out)
        result = score.recount(tmp_path, role, run.width(role))
        assert result["rollouts"] == run.limits(role, "evaluate")
        run.old.compact(tmp_path / "done.json", result)
        row = copy.deepcopy(read(tmp_path / "part0.json")[0])
        next(iter(row["rows"]["phase"].values()))["privileged"] = True
        with pytest.raises(ValueError):
            score.audit(row, role)


def test_pin(tmp_path, monkeypatch):
    base = tmp_path / "runs" / "jvpt20-fit" / "worker" / "work" / "out"
    base.mkdir(parents=True)
    monkeypatch.setenv("FLEET_SHA", "a" * 40)
    monkeypatch.setattr(run, "ROOT", tmp_path / "runs" / "jvpt20-human" / "worker" / "work")
    w = {}
    for k in ("detector", "reader"):
        for i in range(3):
            name = k + str(i)
            f = base / (name + ".npz")
            scenes.write(f, {"weight": np.ones(2, "f")})
            w[name] = file_hash(f)
    meta = dict(
        run.identity("fit", "jvpt20"), weights=w, verified_after=True, supports={"train": ["a"], "val": ["b"]}
    )
    atomic(base / "ready.json", meta)
    assert len(run.release("jvpt20", True)[1]) == 6
    (base / "reader0.npz").write_bytes(b"error")
    with pytest.raises(ValueError):
        run.release("jvpt20")


def test_real_sim_and_matched_clock(tmp_path, monkeypatch):
    from clock_trials import rollout

    top = scenes.render(0)
    assert top["top"].shape == (12, 224, 224, 3)
    assert not set(top["ids"].ravel()) & set(scenes.src.UNSEEN)

    class Toy(Probe):
        four_on = True

        def start(self, frames, variant, **kwargs):
            self.mode = variant
            self.set_demo(frames, True)
            self.phase_xyz = np.array([0.1, 0.2, 0.3])
            self.debug = {
                "used_xyz": self.phase_xyz.tolist(),
                "predicted_xyz": self.phase_xyz.tolist(),
                "base_proposal": "a",
                "span": [0.0, 0.5],
            }

        def decision(self, *args):
            return "READY" if self.tick == 0 else "EXECUTING", np.ones(4, "f")

        def clock(self, t):
            self.tick = t

    c = trials.cases("gain")[0]
    fx, _ = splits.certify(c)
    pos = "native"
    loc = splits.geometry(c, pos)[1]
    goal = pick.target(c, "AB1")
    monkeypatch.setattr(splits, "WINDOW", 10)
    path = tmp_path / "trace.json"
    x = rollout(
        Toy(),
        c,
        np.zeros((16, 224, 224, 3), np.uint8),
        1,
        pos,
        fx[pos],
        loc[goal],
        trials.condition("gain", "phase", loc[goal]),
        path,
    )
    assert x["stops"]["free"]["t"] == 10
    assert trials.extra_controls(x, goal, path)["fixed_110"]["t"] is None


def test_ranking_synthetic_readout_and_fitting():
    # Generate independent locations and observations. The discriminative feature moves out of view.
    rng = np.random.default_rng(7)
    n = 16
    base = rng.normal(0, 0.02, size=(n, 256, correspond.FEATURES)).astype("f")
    base[:, :, correspond.DIM :] = 0
    uv = np.zeros((n, 6, 2), "f")
    for i in range(n):
        for c, g in enumerate(rng.choice(256, 6, replace=False)):
            base[i, g, c] = 6
            uv[i, c] = [(g % 16 + 0.5) / 16, (g // 16 + 0.5) / 16]
    d = {"tokens": base, "uv": uv, "ids": np.tile(np.arange(6), (n, 1)), "val": np.arange(n) >= 12}
    v = rng.normal(0, 0.02, size=(24, 16, 256, correspond.FEATURES)).astype("f")
    v[:, :, :, correspond.DIM :] = 0
    for j in range(24):
        v[j, :8, 71, j % 6] = 5.0
    bank = {
        "tokens": v,
        "source": (np.arange(24) // 6) % 2,
        "target": np.arange(24) % 6,
        "val": np.arange(24) >= 12,
    }
    params, info = correspond.fit(d, bank, "cpu", lambda *_: None, 35, steps=24, batch=10)
    assert info["best"]["human_prefix"] > 0.75 and info["best"]["robot_prefix"] > 0.75
    assert not any(k.startswith(("target", "label", "id")) for k in params)
    bank["val"][:] = False
    with pytest.raises(ValueError):
        correspond.fit(d, bank, "cpu", lambda *_: None, 35, steps=1)


def test_selection_is_one_of_the_candidates(monkeypatch):
    from types import SimpleNamespace

    def identify(self, *args):
        self.target = np.array([0.1, 0.2, 0.3], "f")
        self.debug = {
            "predicted_xyz": self.target.tolist(),
            "used_xyz": self.target.tolist(),
            "span": [0.0, 1.0],
        }

    monkeypatch.setattr(Frozen, "identify", identify)
    coords = np.asarray([[0.1, 0.05, 0.04], [0.13, -0.12, 0.08]], dtype="f")
    props = {"xyz": coords}
    model = actor.Policy.__new__(actor.Policy)
    model.ensemble = SimpleNamespace(
        locate=lambda *a: (props, None),
        rank=lambda *a: {"selected": 1, "heuristic": 0, "votes": [1, 1, 0], "frames": list(range(8))},
    )
    model.mode = "point"
    model.identify(None, 1, None)
    np.testing.assert_equal(model.target, coords[1])
    name = splits.NAMES["extra"][1]
    z = trials.diagnostics(model, name, {name: coords[1], "other": coords[0]})
    assert z["is_nearest"] and z["close"] and z["seed_correct"] == [True, True, False]
    assert not z["simple_correct"]
    model.mode = "simple"
    model.identify(None, 1, None)
    np.testing.assert_equal(model.target, coords[0])
