"""No production weights or external assets required."""

from copy import deepcopy

import dual
import fixtures
import job
import numpy as np
import object_plan as p
import object_score as score
import pytest
import run_objects as run
from protocol import atomic, read
from test_gates import Probe


def sample():
    a, b = np.random.default_rng(99).integers(0, 256, (2, 16, 224, 224, 3), np.uint8)
    return p.clips(a, b)


def test_oracle_is_pixel_exact():
    bank = sample()
    for order in dual.ORDERS:
        for j, c in enumerate(order):
            part = bank[order][8 * j : 8 * (j + 1)]
            np.testing.assert_array_equal(bank["oracle" + c][::2], part)
            np.testing.assert_array_equal(bank["oracle" + c][1::2], part)
            np.testing.assert_array_equal(bank["single" + c][dual.RGB_INDICES], part)
    assert p.request("learned", "oracleB") == ("oracleB", 1)
    assert p.request("free", "BA2") == ("BA", 2)
    assert p.request("auto", "singleA") == ("singleA", None)
    assert p.expected("AB2") == p.expected("BA1") == p.expected("oracleB")


def test_full_design():
    universe = set()
    for s in p.SOURCES:
        for t in p.TASKS:
            c = p.cases(s, t)
            assert len(c) == 30
            for r in c:
                a = p.schedule(r)
                assert len(set(a)) == len(a) == 40
                assert a == p.schedule(r)
                universe.update((p.key(r), b) for b in a)
    assert len(universe) == 4800


def test_swap_categories():
    def x(a):
        return {"first_object": a}

    a, b = dual.OBJECTS
    assert p.pair_category(x(a), x(a), "AB1") == "identity_correct"
    assert p.pair_category(x(b), x(b), "AB1") == "identity_wrong"
    assert p.pair_category(x(a), x(b), "singleA") == "old_site_after_correct"
    assert p.pair_category(x(a), x(b), "oracleB") == "old_site_after_wrong"
    assert p.pair_category(x(None), x(b), "oracleB") == "missing_grasp"
    assert p.pair_category(x(a), x("butter_1"), "singleA") == "distractor"


def test_live_swapped_render_and_auto(tmp_path, monkeypatch):
    from libero_icl import common

    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 5)
    c = p.cases("robot", "object07")[2]
    fx = fixtures.certify(c)
    assert fx["eligible"] and fx["swap_error"] < 0.005
    bank = sample()
    actor = Probe()
    logs = []
    for pos in p.LAYOUTS:
        dest = tmp_path / pos
        dest.mkdir()
        for mode in p.MODES:
            r = dual.run_one(
                actor,
                c,
                bank["oracleA"],
                None if mode == "auto" else 1,
                mode,
                fx[pos],
                dest / (mode + ".npz"),
                initial_edit=fixtures.edit(pos),
                score_bypassed_head=True,
            )
            assert r["steps"] == (0 if mode == "learned" else 5)
            assert r["first_status"] == {"auto": "AUTO", "free": "EXECUTE", "learned": "NOT_READY"}[mode]
            logs.append(r)
    assert len({x["view"] for x in logs}) == 2 and len({x["noise"] for x in logs}) == 1


def test_frozen_only(monkeypatch):
    training = read(run.ROOT / "reports/jv_heads_1219/jvh19-fit/training.json")
    monkeypatch.setattr(job, "head_source", lambda name: ("file", training))
    assert run.checkpoint() == "file"
    for k in ["head_sha", "model", "code"]:
        monkeypatch.setattr(job, "head_source", lambda name, k=k: ("file", dict(training, **{k: "bad"})))
        with pytest.raises(ValueError):
            run.checkpoint()


def fake_trial(actor, case, video, q, mode, fx, path, *, initial_edit, score_bypassed_head):
    assert score_bypassed_head
    layout, _, code = path.stem.split("_")
    assert (initial_edit is None) == (layout == "native")
    return {
        "first_object": p.expected(code),
        "steps": 6,
        "grasp_step": 3,
        "lift_step": 5,
        "stopped": False,
        "first_status": "AUTO" if mode == "auto" else "EXECUTE",
        "slot": -1 if q is None else q - 1,
        "scene": fx["state"],
        "view": layout,
        "noise": "fixed",
        "support": p.array_hash(video),
        "predicted": 2,
        "verbs": ["grasp", "grasp"],
        "proposal": "fixed-proposal",
        "initial_logits": [1.0, -1.0],
        "status": "EXECUTE",
    }


def check_case(c, folder, monkeypatch):
    bank = sample()
    fx = {
        "native": {"a": True, "b": True, "state": "abc"},
        "swapped": {"a": True, "b": True, "state": "def"},
        "clean": True,
        "eligible": True,
    }
    monkeypatch.setattr(dual, "run_one", fake_trial)
    emitted = []
    row = run.run_cell(c, fx, bank, None, folder, emitted.append)
    assert emitted == [6] * 40

    def unexpected(*args, **kwargs):
        raise AssertionError("recomputed")

    monkeypatch.setattr(dual, "run_one", unexpected)
    assert run.run_cell(c, fx, bank, None, folder, lambda n: None) == row
    return row


def test_resume_and_rejection(tmp_path, monkeypatch):
    row = check_case(p.cases("human", "object05")[1], tmp_path, monkeypatch)
    for field in ("proposal", "initial_logits", "scene", "noise", "support", "slot", "view"):
        broken = deepcopy(row)
        broken["rows"]["swapped_free_AB2"][field] = "drift"
        with pytest.raises(ValueError):
            p.validate(broken)
    row["rows"].pop("native_learned_singleB")
    with pytest.raises(ValueError):
        p.validate(row)


def test_full_recount(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEET_SHA", "c" * 40)
    row = check_case(p.cases("human", "object05")[0], tmp_path, monkeypatch)
    paths = []
    for source in p.SOURCES:
        for task in p.TASKS:
            folder = tmp_path / (source + task)
            paths.append(folder)
            meta = run.identity(source, task)
            atomic(folder / "identity.json", meta)
            for i in range(8):
                atomic(folder / f"part{i}.json", [dict(row, case=c) for c in p.cases(source, task)[i::8]])
            _, _, summary = score.recount(folder)
            atomic(folder / "done.json", dict(meta, summary=summary, checked_after=True, attempts=1200))
    totals = score.collect(paths)
    assert all(t["attempts"] == 2400 and t["physical_starts"] == 30 for t in totals.values())
    learned = totals["robot"]["by_mode"]["learned"]
    assert learned["native"]["comparisons"]["dual_all_four"] == 60
    assert learned["swapped"]["comparisons"]["single_both"] == 60
    assert learned["position"]["oracle"]["total"]["identity_correct"] == 120
    with pytest.raises(ValueError):
        score.collect(paths[:-1])
    with pytest.raises(ValueError):
        score.collect(paths + [paths[0]])
