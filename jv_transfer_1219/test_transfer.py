from copy import deepcopy

import dual
import numpy as np
import object_plan as op
import on_policy as gp
import pytest
import splits
import transfer_eval as ev
import transfer_run as run
import view_align as va
from protocol import array_hash, atomic


def test_partitions_and_coverage():
    for n in (21, 35, 50):
        sets = splits.partition(n)
        raw = [v for l in sets.values() for v in l]
        assert len(set(raw)) == len(raw) and max(raw) < n
        assert sets["evaluation"] == list(range(8))
    scenes = list(gp.cases())
    assert len(scenes) == 104 and {s["task"] for s in scenes} == {"object00", "object01"}
    for role, rows in [("human", 60), ("robot", 60), ("stress", 48)]:
        cases = list(splits.scenes(role))
        assert len(cases) == rows and max(c["support_rank"] for c in cases) < 8
        assert run.limits(role, "evaluate") == rows * 80
        assert all(c["shift"] == (role == "stress") for c in cases)


def toy_gate():
    rng = np.random.default_rng(19)
    traces = []
    for i in range(24):
        one = []
        for j in (0, 1):
            x = rng.normal(0, 0.005, (8, 77)).astype(np.float32)
            x[:, 0] = j * 0.4
            x[4:, 6] = 0.08
            one.append(
                {
                    "obs": x,
                    "goal": np.array([0.4 * j, 0.0, 0.0], np.float32),
                    "held": np.array(["empty"] * 4 + [dual.OBJECTS[j]] * 4),
                }
            )
        entry = gp.annotations(one)
        entry["episode"] += 2 * i
        entry["validation"] = np.full(len(entry["episode"]), i >= 18)
        traces.append(entry)
    return {k: np.concatenate([z[k] for z in traces]) for k in traces[0]}


def test_real_labels_and_head_learning():
    data = toy_gate()
    assert all(not (a and b) for a, b in data["y"])
    assert np.all(data["y"][~data["actual"]] == 0)
    p, s = gp.train(data, lambda *a: None, steps=150)
    assert s["best"]["timely"] >= 9 and s["best"]["starts"] >= 10
    assert p["out"].shape == (48, 2)
    with pytest.raises(ValueError):
        gp.train(dict(data, y=np.zeros_like(data["y"])), lambda *a: None, steps=3)


def test_rgb_alignment():
    rng = np.random.default_rng(7)
    labels = np.arange(120) % 2
    data = rng.normal(0, 0.06, (120, 2, 32)).astype(np.float32)
    data[:, 0, 1] += 2 * labels - 1
    data[:, 1, 0] += 2 * labels - 1
    p = {
        "demo_w": np.eye(32, 4, dtype=np.float32),
        "demo_b": np.zeros(4, np.float32),
        "class_w": np.array([[-1, 1], [0, 0], [0, 0], [0, 0]], np.float32),
    }
    base = deepcopy(p)
    n = {"mean": np.zeros(32, np.float32), "std": np.ones(32, np.float32)}
    out, s = va.train(
        {"x": data, "y": labels, "hold": np.arange(120) >= 96}, (p, n), lambda *a: None, steps=700
    )
    assert set(out) == {"demo_w", "demo_b"}
    assert s["best"]["human"] > 0.85 and s["best"]["robot"] == 1
    for k, value in p.items():
        np.testing.assert_array_equal(value, base[k])


def test_demo_windows_and_wrong_source():
    class Mock:
        def set_demo(self, frames, present):
            p = np.zeros((1, 4, 4))
            p[0, 1, :2] = [0, 0.6]
            self.cache = (None, None, {"start": p, "end": p + 0.6, "count_logits": np.array([[0, 2, 1, 0]])})

        def vision(self, frames):
            return np.ones((16, 16, 16, 8), np.float32)

    a, b = np.random.default_rng(1222).integers(256, size=(2, 16, 224, 224, 3), dtype=np.uint8)
    out = va.bank(Mock(), a, b)
    assert len(out) == 12 and [out[k][1] for k in [("AB", 1), ("AB", 2), ("BA", 1), ("BA", 2)]] == [
        0,
        1,
        1,
        0,
    ]
    assert out["singleB", -1][1] == out["singleB", 1][1] == 1
    with pytest.raises(ValueError):
        splits.rgb_pair("human", 0, "extra", "train")


def test_series_and_counterfactual(monkeypatch):
    import ground_agent
    import runtime
    from transfer_policy import TransferPolicy

    x = TransferPolicy.__new__(TransferPolicy)
    old = {"demo_w": np.ones((10, 2)), "demo_b": np.zeros(2), "hidden": np.ones(2)}
    x.adapter = (old, {})
    updates = {"demo_w": np.zeros((10, 2)), "demo_b": np.zeros(2)}
    gate = {
        "w1": np.ones((85, 2)),
        "b1": np.zeros(2),
        "w2": np.eye(2),
        "b2": np.zeros(2),
        "out": np.eye(2),
        "bias": np.zeros(2),
        "mean": np.zeros(85),
        "scale": np.ones(85),
    }
    x.install(gate, updates)
    x.target = np.ones(3)
    x.enabled = True
    x.recent = []
    x.last_tick = -1

    def simulate(*args):
        return np.ones((5, 7)), {"status_logits": np.zeros((1, 2)), "request_valid": np.array([True])}

    monkeypatch.setattr(ground_agent.GroundPolicy, "query", simulate)
    pic = np.ones((224, 224, 3), np.uint8)
    args = (pic, pic, np.ones(8), runtime.history_inputs(), 0, None)
    x.select("combined")
    x.clock(0)
    cmd, info = x.query(*args)
    x.query(*args)
    assert len(x.recent) == 1 and info["status_logits"].shape == (1, 2)
    assert x.adapter[0]["demo_w"] is updates["demo_w"]
    x.select("gate")
    x.clock(5)
    x.query(*args)
    assert len(x.recent) == 2 and x.adapter[0]["demo_w"] is old["demo_w"]
    x.select("baseline")
    np.testing.assert_array_equal(cmd, x.query(*args)[0])
    assert x.adapter[0]["hidden"] is old["hidden"]


def test_physical_held_out_positions():
    for c in list(splits.scenes("stress"))[:4:2]:
        fx, truth = splits.certify(c)
        assert fx["eligible"] and fx["swap_error"] < 0.005
        assert np.linalg.norm(truth["native"][0, :2] - truth["swapped"][1, :2]) < 0.005


def test_scoring_resume_and_exclusion(tmp_path, monkeypatch):
    from types import SimpleNamespace

    frame = np.random.default_rng(71).integers(256, size=(2, 16, 224, 224, 3), dtype=np.uint8)
    fx = {
        "eligible": True,
        "clean": True,
        "native": {"a": True, "b": True, "state": "a"},
        "swapped": {"a": True, "b": True, "state": "b"},
    }
    truth = {k: np.zeros((2, 3)) for k in ("native", "swapped")}
    monkeypatch.setattr(splits, "certify", lambda c: (fx, truth))
    monkeypatch.setattr(splits, "rgb_pair", lambda *args: frame)
    bank = op.clips(*frame)
    monkeypatch.setattr(op, "clips", lambda *args: bank)

    def fake(model, c, video, q, mode, fixture, path, **kw):
        code = path.stem.split("_")[-1]
        model.debug = {
            "predicted_xyz": [0.0, 0.0, 0.0],
            "class_probs": [0.8, 0.2],
            "span": [0, 1],
            "peak_patch": 3,
            "base_proposal": "p",
        }
        return {
            "steps": 6,
            "stopped": False,
            "first_status": "AUTO" if q is None else "EXECUTE",
            "scene": fixture["state"],
            "view": fixture["state"],
            "noise": "n",
            "proposal": "p",
            "support": array_hash(video),
            "slot": -1 if q is None else q - 1,
            "verbs": [],
            "predicted": 2,
            "first_object": ev.target(c["kind"], code),
            "lift_step": 5,
            "initial_logits": [1, 0],
            "status": "EXECUTE",
        }

    model = SimpleNamespace(select=lambda v: None, clock=lambda t: None)
    c = list(splits.scenes("stress"))[2]
    monkeypatch.setattr(dual, "run_one", fake)
    events = []
    ev.run_case(c, model, tmp_path, ("baseline",), set(), events.append)
    assert len(events) == 28
    row = ev.run_case(c, model, tmp_path, splits.MODES, set(), events.append)
    assert len(events) == 108
    s = ev.summarize([row])["human_extra"]["results"]["combined_learned_dual"]
    assert s["native"]["id_correct"] is None and s["paired"]["all_success"] == 1
    with pytest.raises(ValueError):
        ev.run_case(c, model, tmp_path, splits.MODES, {array_hash(frame[0])}, events.append)
    row["rows"]["gate"]["native_learned_AB1"]["proposal"] = "drift"
    with pytest.raises(ValueError):
        ev.audit(row)


def test_release_guard(monkeypatch, tmp_path):
    base = tmp_path / "runs/jvtx19-gate/local/work/out"
    base.mkdir(parents=True)
    monkeypatch.setattr(run, "ROOT", base.parent)
    monkeypatch.setenv("FLEET_SHA", "0" * 40)
    params = base / "gate.npz"
    params.write_bytes(b"ok")
    info = run.identity("gate", "jvtx19")
    atomic(base / "ready.json", dict(info, verified_after=True, sha=run.file_hash(params)))
    assert run.release("gate", "jvtx19")[1] == params
    params.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.release("gate", "jvtx19")


def test_policy_trajectory_capture(tmp_path, monkeypatch):
    import teachers
    from test_gates import Probe

    class Local(Probe):
        target = np.zeros(3, np.float32)

        def clock(self, t):
            self.tick = t

    monkeypatch.setattr(teachers, "HORIZON", 10)
    state = next(gp.cases())
    actor = Local()
    entries = [
        gp.rollout(actor, state, np.full((16, 224, 224, 3), i, np.uint8), i + 1, tmp_path) for i in range(2)
    ]
    assert np.array_equal(entries[0]["obs"][0], entries[1]["obs"][0])
    for d in entries:
        assert d["actions"].shape == (10, 7) and d["obs"].shape == (2, 77)
        assert d["held"].tolist() == ["empty", "empty"]
    assert gp.annotations(entries)["x"].shape == (4, 85)


def test_cross_view_bank_and_dataset(tmp_path, monkeypatch):
    parts = splits.partition(20)
    monkeypatch.setattr(splits, "support", lambda: ({}, parts))

    def fake_pair(src, i, part):
        assert i in parts[part]
        return (np.array([i, 0, src == "human"]), np.array([i, 1, src == "human"]))

    monkeypatch.setattr(splits, "rgb_pair", fake_pair)
    monkeypatch.setattr(va, "bank", lambda actor, a, b: {"A": (a, 0, True), "B": (b, 1, True)})
    monkeypatch.setattr(va, "OUT", tmp_path)
    for r in range(8):
        loc = tmp_path / f"slot{r}"
        loc.mkdir()
        va.extract(None, r, loc, lambda *args: None)
    data, meta = va.dataset()
    assert data["x"].shape == (24, 2, 3) and not set(meta["supports"]["train"]) & set(meta["supports"]["val"])
    assert np.all(data["x"][:, 0, 0] != data["x"][:, 1, 0])
    assert np.array_equal(data["x"][:, 0, 1], data["x"][:, 1, 1])


def test_run_both_components(tmp_path, monkeypatch):
    import protocol

    monkeypatch.setenv("FLEET_SHA", "f" * 40)
    monkeypatch.setenv("FLEET_GPU_COUNT", "8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setattr(run.run_objects, "verify", lambda: None)
    monkeypatch.setattr(run, "original", lambda: None)

    def capture(role, prefix, stage):
        if stage == "fit":
            p = run.OUT / (role + ".npz")
            run.heads.save(p, {"demo_w": np.eye(2, dtype=np.float32)})
            atomic(
                run.OUT / "fit.json",
                {
                    "supports": {"train": ["trainonly"], "val": ["validation"]},
                    "steps": 2,
                    "sha": run.file_hash(p),
                },
            )
        return {"steps": 2, "processed": 1, "cells": 1}

    monkeypatch.setattr(run, "group", capture)
    for k in run.FITS:
        root = tmp_path / "runs" / ("jvtx19-" + k) / "local" / "work"
        monkeypatch.setenv("FLEET_RUN", "jvtx19-" + k)
        for module in [run, protocol]:
            monkeypatch.setattr(module, "ROOT", root)
            monkeypatch.setattr(module, "OUT", root / "out")
        assert run.run(k, "jvtx19") == 0
        assert "supports" not in protocol.read(run.report() / "done.json")
    assert all(run.release(k, "jvtx19")[0]["verified_after"] for k in run.FITS)


def test_require_three_matched_releases(tmp_path, monkeypatch):
    paths = []
    for role in ("robot", "human", "stress"):
        folder = tmp_path / role
        paths.append(folder)
        atomic(
            folder / "done.json",
            {
                "role": role,
                "verified_after": True,
                "hashes": {"gate": "g", "align": "a"},
                "code": "c",
                "model": "m",
                "adapter": "o",
                "prior_status": "p",
                "summary": role,
            },
        )
    monkeypatch.setattr(ev, "recount", lambda folder, role: role)
    assert set(ev.verify_reports(paths)) == {"robot", "human", "stress"}
    with pytest.raises(ValueError):
        ev.verify_reports(paths[1:])
    record = run.read(paths[2] / "done.json")
    record["hashes"]["align"] = "wrong"
    atomic(paths[2] / "done.json", record)
    with pytest.raises(ValueError):
        ev.verify_reports(paths)
