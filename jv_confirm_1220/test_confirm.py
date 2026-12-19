from __future__ import annotations

import camera_bank
import clock_trials as trials
import confirm_control as ctl
import confirm_score as score
import numpy as np
import pick
import pytest
import splits
import verify_rgb as guard
from test_gates import Probe


def test_clock():
    a = ctl.Confirmation(1)
    assert a.advance(95, "DONE") == "CONTINUE"
    with pytest.raises(ValueError):
        a.advance(95, "DONE")
    assert a.advance(96, "EXECUTING") == "CONTINUE"
    a.advance(100, "DONE")
    assert a.advance(101, "DONE") == "DONE"
    assert a.confirmed_from == 100 and a.cancelled == 1
    with pytest.raises(ValueError):
        a.advance(106, "DONE")
    b = ctl.Confirmation(5)
    assert b.advance(105, "DONE") == "CONTINUE"
    assert b.advance(110, "NOT_READY") == "NOT_READY"
    assert ctl.Confirmation(0).advance(105, "DONE") == "DONE"


def test_lookback(monkeypatch):
    states = [np.full(8, t, dtype=np.float32) for t in range(107)]
    import phase4

    seen = []

    def view(s, h, wrist):
        seen.append(([int(z[0]) for z in h], s[0]))
        return np.concatenate([np.zeros(78, np.float32), [0.02]])

    monkeypatch.setattr(phase4, "signals", view)
    monkeypatch.setattr(phase4.heads, "apply", lambda *a: np.asarray([[0, 0, 0, 6.0]]))
    assert ctl.fresh(None, states, None, np.ones(3))[0] == "DONE"
    assert seen == [(list(range(1, 106, 5)), 106)]


def test_verifier():
    def gen(n):
        x = np.tile(np.eye(10, dtype=np.float32)[:n], (4, 1))
        return x, np.tile(np.arange(n), 4)

    d = {"demo": gen(8), "wrist": gen(9)}
    model, m = guard.fit(d, d)
    assert m["same_keep"] == 1 and not m["different_accept"]
    x = np.eye(10, dtype=np.float32)
    assert ctl.finalize("DONE", model, x[0], x[0])[0] == "DONE"
    assert ctl.finalize("DONE", model, x[0], x[1])[0] == "REJECT"
    assert ctl.finalize("DONE", model, x[0], x[8])[1]["reason"] == "empty"
    assert ctl.finalize("TIMEOUT", None, None, None) == ("TIMEOUT", None)
    model["margin"][:] = 4
    assert ctl.finalize("DONE", model, x[0], x[0])[1]["reason"] == "uncertain"
    assert not set(camera_bank.source.TRAIN_IDS) & {6, 9}
    assert len(camera_bank.physical_cases()) == 270
    assert {k for _, k, _ in camera_bank.physical_cases()} == {2, 3, 4}


def test_oracle_channels():
    names = splits.NAMES["extra"]
    locations = {names[0]: np.array([0.1, 0.2, 0.3]), names[1]: np.array([0.7, 0.8, 0.9])}
    pred = np.array([0.01, 0.02, 0.03], "f")
    for arm, expected in zip(
        trials.ARMS, [pred, pred, [0.1, 0.2, 0.03], [0.1, 0.2, 0.3], [0.7, 0.8, 0.9]], strict=True
    ):
        _, xyz, k = trials.inputs(arm, locations, names[0], names)
        assert (xyz is None) == (arm in ("phase", "open"))
        np.testing.assert_allclose(ctl.intervene(pred, xyz, k), expected)
    with pytest.raises(ValueError):
        ctl.intervene(pred, locations[names[0]], 0)
    assert len(trials.cases("oracle-human")) == 36
    assert len(trials.cases("confirm-robot")) == 84


def test_eval_decomposition():
    end = {
        "first": "wrong",
        "t": 106,
        "grasp": 92,
        "lift": 104,
        "held_high": True,
        "status": "DONE",
        "guarded": "REJECT",
    }
    x = {"stops": {"one": end}}
    assert score.outcomes(x, "correct", "one")["wrong_done"]
    assert not score.outcomes(x, "correct", "one_guard")["wrong_done"]
    assert score.outcomes(x, "correct", "one_guard")["wrong_veto"]
    assert score.outcomes(x, "wrong", "one_guard")["correct_veto"]
    end.update(first="correct", t=115)
    assert score.outcomes(x, "correct", "one")["late_or_lost"]
    end.update(t=109)
    assert score.outcomes(x, "correct", "one")["complete"]
    end.update(held_high=False)
    assert not score.outcomes(x, "correct", "one")["complete"]


def test_physical_prefixes(tmp_path, monkeypatch):
    c = next(splits.scenes("human"))
    fx, _ = splits.certify(c)
    pos = "native"
    locations = splits.geometry(c, pos)[1]
    vid = np.zeros((16, 224, 224, 3), np.uint8)

    class Toy(Probe):
        four_on = True
        four = None

        target = np.ones(3, "f") * 0.04

        def start(self, frames, variant, **kw):
            self.set_demo(frames, True)

        def clock(self, t):
            self.time = t

        def decision(self, *a):
            return ("READY" if not self.time else "DONE"), np.ones(4)

        def vision(self, frames):
            return np.zeros((len(frames), 16, 16, 4), "f")

        def __init__(self):
            self.cache_rgb = {}
            self.verifier = {}
            self.debug = {
                "span": [0.0, 0.5],
                "used_xyz": self.target.tolist(),
                "predicted_xyz": self.target.tolist(),
                "base_proposal": "same",
                "peak_patch": 120,
            }

    toy = Toy()
    monkeypatch.setattr(splits, "WINDOW", 15)
    monkeypatch.setattr(trials, "fresh", lambda *a: ("DONE", np.ones(4)))
    monkeypatch.setattr(guard, "verdict", lambda *a: {"reason": "mismatch"})
    x = trials.rollout(
        toy,
        c,
        vid,
        1,
        pos,
        fx[pos],
        locations[splits.NAMES["known"][0]],
        ("phase", None, 0),
        tmp_path / "p.json",
    )
    trials.add_checks(x, tmp_path / "p.json", {})
    assert [x["stops"][k]["t"] for k in ("phase", "one", "next", "free")] == [5, 6, 10, 15]
    assert x["stops"]["one"]["online_status"] == x["stops"]["one"]["guarded"] == "REJECT"
    y = pick.rollout(toy, c, vid, 1, "learned", pos, fx[pos], locations, tmp_path / "base.npz")
    assert (
        x["stops"]["phase"]["prefix"] == y["trajectory"]
        and x["view"] == y["view"]
        and x["noise"] == y["noise"]
    )
    assert x["stops"]["one"]["t"] == x["stops"]["one"]["confirm_from"] + 1
    assert all(x["stops"][n]["first"] is None for n in score.NAMES)


def test_lineage_and_guard_handoff(tmp_path, monkeypatch):
    import confirm_run as run
    import heads
    from protocol import ROOT, atomic, file_hash, read

    monkeypatch.setenv("FLEET_SHA", "e" * 40)
    for name, digest in run.PIN.items():
        ref = read(ROOT / f"reports/jv_open_1220/jvoc20-{name}/done.json")
        expected = dict(run.old.identity(name, "jvoc20"), code=run.PARENT, sha=digest, verified_after=True)
        assert all(ref[k] == v for k, v in expected.items())
    prefix = "jvdc20"
    path = tmp_path / "runs" / (prefix + "-guard") / "x" / "work" / "out"
    monkeypatch.setattr(run, "ROOT", tmp_path / "runs" / "one" / "two" / "work")
    assert run.release(prefix) is None
    path.mkdir(parents=True)
    heads.save(path / "guard.npz", {"w": np.zeros(2, "f")})
    meta = dict(
        run.identity("guard", prefix),
        verified_after=True,
        guard_sha=file_hash(path / "guard.npz"),
        supports={"train": ["a"], "val": ["b"]},
    )
    atomic(path / "ready.json", meta)
    assert run.release(prefix)[0] == meta
    monkeypatch.setenv("FLEET_SHA", "f" * 40)
    with pytest.raises(ValueError):
        run.release(prefix)
    monkeypatch.setenv("FLEET_SHA", "e" * 40)
    (path / "guard.npz").write_bytes(b"modified")
    with pytest.raises(ValueError):
        run.release(prefix)
    assert run.limits("oracle-human", "episodes") == 2160 and run.limits("confirm-robot", "episodes") == 1008


def synthetic_row(role, c):
    import copy

    import object_plan as op

    ref = score.reference("stress" if c["shift"] else c["source"])[score.key(c)]
    rows = {}
    for arm in trials.arms(role):
        table = rows[arm] = {}
        for pos in pick.POSITIONS:
            for k in trials.CODES:
                branch = op.branch(pos, "learned", k)
                b = ref["rows"]["phase"][branch]
                goal = pick.target(c, k)
                _, q = op.request("learned", k)
                other = next(i for i in splits.NAMES[c["kind"]] if i != goal)
                foil = arm == "foil_xyz"
                actual = other if foil else goal
                loc = {
                    "xy_cm": 18.0 if foil else 0.0,
                    "z_cm": 0.0,
                    "used": actual if arm in ("true_xyz", "foil_xyz") else "pred",
                    "original": "pred",
                    "base": "a",
                    "span": [0.0, 1.0],
                }
                ends = {}
                for delay, name in ctl.LABELS.items():
                    ends[name] = {
                        "first": actual,
                        "t": 105 + delay,
                        "grasp": 92,
                        "lift": 101,
                        "held_high": True,
                        "status": "DONE",
                        "guarded": "REJECT" if foil else "DONE",
                        "verifier": {"reason": "mismatch" if foil else "verified"},
                        "candidate": 105,
                        "confirm_from": 105,
                        "prefix": b["trajectory"],
                    }
                ends["free"] = {
                    "first": actual,
                    "t": 125,
                    "grasp": 92,
                    "lift": 101,
                    "held_high": True,
                    "status": "TIMEOUT",
                }
                table[branch] = {
                    "view": b["view"],
                    "scene": b["state"],
                    "noise": b["noise"],
                    "support": b["support"],
                    "slot": q - 1,
                    "axes": {"phase": 0, "open": 0, "true_xy": 2, "true_xyz": 3, "foil_xyz": 3}[arm],
                    "location": loc,
                    "stops": ends,
                }
    return {"case": c, "rows": rows, "videos": copy.deepcopy(ref["videos"]), "fixture": ref["fixture"]}


def test_rollout_counterfactual_audit(tmp_path):
    import confirm_run as run
    from protocol import read

    role = "oracle-human"
    for i in range(8):
        records = [synthetic_row(role, c) for c in trials.cases(role)[i::8]]
        run.old.compact(tmp_path / f"part{i}.json", records)
    r = score.recount(tmp_path, role)
    run.old.compact(tmp_path / "done.json", r)
    assert r["rollouts"] == 2160
    foils = r["groups"]["novel"]["arms"]["foil_xyz"]["dual"]
    assert foils["one_guard"]["pooled"]["wrong_veto"] == 96
    assert foils["one"]["pooled"]["wrong_done"] == 96
    assert foils["one_guard"]["pooled"]["complete"] == 0
    row = read(tmp_path / "part0.json")[0]
    row["rows"]["true_xyz"]["native_learned_AB1"]["location"]["xy_cm"] = 1.0
    with pytest.raises(ValueError):
        score.audit(role, row)


def test_repair_measured_labels_only(monkeypatch):
    import rebuild

    class Vision:
        def vision(self, frames):
            return np.ones((len(frames), 16, 16, 1152), "f")

    def dataset(missing):
        return {
            k: (np.zeros((len(c), 3456), "f"), np.array(c))
            for k, c in [
                ("demo", list(range(8))),
                ("wrist", [j for j in range(9) for _ in range(8) if j != missing]),
            ]
        }

    def capture(i, k, j, **opts):
        assert k in (2, 3, 4) and i < 30 and opts["details"]
        return [0] * 4, [3] * 4, "digest", 3

    monkeypatch.setattr(camera_bank, "capture", capture)
    data = [dataset(3), dataset(None)]
    r = rebuild.supplement(data, Vision(), lambda *a: None)
    assert (
        r["before"]["train"]["wrist"][3] == 0
        and r["after"]["train"]["wrist"][3] == 8
        and r["supplemental"] == 2
    )
    assert r["before"]["val"] == r["after"]["val"]
    bad = dataset(5)
    with pytest.raises(ValueError):
        guard.train(*bad["wrist"], 9)


def test_resume_preserves_source(tmp_path, monkeypatch):
    import confirm_run as run
    import heads
    import rebuild
    from protocol import atomic, file_hash

    p = tmp_path / "runs" / "jvdc20-guard" / "gpu" / "work" / "out"
    monkeypatch.setattr(run, "ROOT", tmp_path / "runs" / "mine" / "gpu" / "work")
    monkeypatch.setattr(rebuild, "OUT", tmp_path / "fresh")
    atomic(p / "failed.json", {"at_verify_rgb": 33})
    assert run.release("jvdc20", optional=True) is None
    with pytest.raises(ValueError):
        run.release("jvdc20")
    monkeypatch.setattr(camera_bank, "supports", list)
    monkeypatch.setattr(camera_bank, "physical_cases", lambda: [(0, 2, 0)])
    q = p / "slot0" / "wrist-0000"
    atomic(q.with_suffix(".json"), {"idx": 0, "domain": "wrist", "n": 1})
    path = q.with_suffix(".npz")
    heads.save(path, {"x": np.ones((1, 3456), "f"), "y": np.array([2])})
    digest = file_hash(path)
    assert rebuild.restore(p, "guard") == 1
    assert file_hash(path) == file_hash(rebuild.OUT / path.relative_to(p)) == digest
    with pytest.raises(ValueError):
        rebuild.restore(p, "guard")
