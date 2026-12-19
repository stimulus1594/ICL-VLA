"""A and B and C use the same choices and seeds. The toy policy is never used by run.sh."""

from __future__ import annotations

import csv
from collections import Counter

import coordinator
import design
import gate_summary
import numpy as np
import pytest


def test_frozen_scope():
    groups = list(design.schedule())
    assert Counter(c["split"] for c in groups) == {"dev": 80, "held": 240}
    assert len({design.key(x) for x in groups}) == 320
    for n in (1, 3, 6, 7):
        parts = [design.assigned(i, n) for i in range(n)]
        assert Counter(design.key(r) for block in parts for r in block) == Counter(
            design.key(x) for x in groups
        )
    assert len(design.reference()) == 240
    assert {x["task"] for x in groups if x["split"] == "dev"}.isdisjoint(
        {x["task"] for x in groups if x["split"] == "held"}
    )


def test_only_selected_checks_change():
    for m in design.MODES:
        assert design.change(m, "EXECUTE", 0) == ("EXECUTE", 0)
        assert design.change(m, "INVALID", 0) == ("INVALID", 0)
        with pytest.raises(ValueError):
            design.change(m, "AUTO", 0)
    for status, streak in [("NOT_READY", 0), ("CHECK", 1), ("DONE", 0)]:
        assert design.change("A", status, streak) == (status, streak)
        assert design.change("C", status, streak) == ("EXECUTE", 0)
        assert design.change("B", status, streak) == (
            ("EXECUTE", 0) if status == "NOT_READY" else (status, streak)
        )
    with pytest.raises(ValueError):
        design.change("unknown", "EXECUTE", 0)


def test_device_filter(monkeypatch):
    monkeypatch.setenv("FLEET_GPU_COUNT", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    for ids in ["0,1", "1,1", "1,8", "1"]:
        monkeypatch.setenv("FLEET_GPU_IDS", ids)
        with pytest.raises(ValueError):
            coordinator.assigned_gpus()
    monkeypatch.setenv("FLEET_GPU_IDS", "2,5")
    assert coordinator.assigned_gpus() == [2, 5]


def test_refuse_bad_coverage():
    with pytest.raises(ValueError):
        gate_summary.audit([])
    with pytest.raises(ValueError):
        design.check_pairing({})
    a = design.reference()
    k = next(iter(a))
    old = dict(a[k], split="held")
    with pytest.raises(ValueError):
        design.verify_a(old, {"support_sha": "wrong"})


def test_dev_threshold_only():
    cases = [
        {
            "arms": {
                "requested": {"A": {"initial_ready": 0.4, "initial_done": 0.1}},
                "wrong_ordinal": {"A": {"initial_ready": 0.8, "initial_done": 0.8}},
            }
        }
    ]
    d = gate_summary.calibration(cases)
    assert d["0.6"]["ready_pass"] == 0 and d["0.3"]["ready_pass"] == 1
    assert all(t["other_pass"] == 0 for t in d.values())


class Probe:
    def set_demo(self, rgb, present):
        self.t = 0

    def query(self, top, wrist, state, h, req, noise, disable=False):
        from libero_icl import common

        assert not h[-1].any() and not disable
        if req >= 0:
            self.t += 1
        return np.tile(np.array(common.DUMMY_ACTION, dtype=np.float32), (5, 1)), {
            "count": np.array([2]),
            "spans": np.array([[[0, 0.5], [0.5, 1.0], [1.0, 1.0], [1.0, 1.0]]]),
            "verb_logits": np.eye(8)[[0, 2, 1, 3]][None],
            "auto": np.array([[0.8, 0.2, 0, 0]]),
            "selected_weight": np.eye(4)[req][None],
            "request_valid": np.ones(1, bool),
            "status_logits": np.array([[-4.0, -4.0 if self.t <= 1 else 4.0]]),
        }


def test_simulated_aba(monkeypatch, tmp_path):
    import arena
    import rollout
    import runtime
    import trials
    from libero_icl import common

    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 10)
    for ordinal in (1, 2):
        case = next(x for x in design.schedule() if x["task"] == "object04" and x["ordinal"] == ordinal)
        rgb = np.zeros((16, 224, 224, 3), np.uint8)
        prefix = arena.prefix_for(case["task"], case["init"], case["reset_seed"]) if ordinal == 2 else None
        original, _ = trials.attempt(
            Probe(), case, rgb, runtime.history_inputs(), case["first_seed"], request=ordinal, prefix=prefix
        )
        r, traces = rollout.evaluate_one(case, rgb, prefix, Probe(), tmp_path / str(ordinal))
        assert len(traces) == 9
        for group in r["arms"].values():
            assert [group[m]["steps"] for m in design.MODES] == [0, 5, 10]
            assert [group[m]["status"] for m in design.MODES] == ["NOT_READY", "DONE", "EXECUTE"]
            assert all(group["A"][k] == v for k, v in original.items() if k not in ("slot",))
            assert (group["C"]["strict_stop"] is None) == (ordinal == 1)
            assert group["B"]["n_queries"] == 3 and group["C"]["n_queries"] == 2
        design.query_csv(tmp_path / "probs.csv", traces)
        q = list(csv.DictReader((tmp_path / "probs.csv").open()))
        assert len(q) == 18 and float(q[0]["ready"]) == pytest.approx(0.01798621)
        assert np.load(tmp_path / str(ordinal) / "traces/requested_C.npz")["physical_steps"].shape == (10, 8)


def test_coordinator_to_first_cell(monkeypatch, tmp_path):
    """Use the actual prior report and a simulated first cell without server assets."""
    import os

    import actor
    import batches
    import frozen
    import jax
    import protocol
    import rollout
    import simulator
    from libero_icl import common

    root = tmp_path / "runs/jvg19-test/node/work"
    out = root / "out"
    prior = protocol.read(design.REFERENCE / "done.json")
    for module in (coordinator, protocol, gate_summary):
        monkeypatch.setattr(module, "ROOT", root)
    for module in (coordinator, protocol, rollout, simulator):
        monkeypatch.setattr(module, "OUT", out)
    for k, v in {
        "FLEET_RUN": "jvg19-test",
        "FLEET_SHA": "a" * 40,
        "FLEET_GPU_COUNT": "1",
        "FLEET_GPU_IDS": "1",
        "CUDA_VISIBLE_DEVICES": "1",
    }.items():
        monkeypatch.setenv(k, v)
    for k in ("MUJOCO_EGL_DEVICE_ID", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        monkeypatch.setenv(k, os.getenv(k, ""))
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    monkeypatch.setattr(jax.config, "update", lambda *args: None)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "device_count", lambda: 1)
    monkeypatch.setattr(frozen, "checkout", lambda runs: tmp_path)
    monkeypatch.setattr(frozen, "verify_checkpoint", lambda path: design.MODEL)
    monkeypatch.setattr(frozen, "supports", dict)
    monkeypatch.setattr(frozen, "support_inventory", lambda keys: prior["supports_sha"])
    monkeypatch.setattr(rollout, "pairs", list)
    monkeypatch.setattr(batches.Support, "__init__", lambda self, rows: None)
    monkeypatch.setattr(batches.Support, "rgb", lambda self, c: np.zeros((16, 224, 224, 3), np.uint8))
    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 10)
    probe = Probe()
    probe.calls = probe.inputs_checked = 0
    monkeypatch.setattr(actor, "FrozenPolicy", lambda ckpt: probe)
    monkeypatch.setattr(rollout, "assigned", lambda rank, n: design.assigned(rank, n)[:1])

    class FirstCellComplete(Exception):
        pass

    def launch(rank, n, attempt):
        assert protocol.read(out / "identity.json")["reference"] == prior["code"]
        rollout.work(rank, n)
        assert protocol.read(out / "slot0/live.json")["attempts"] == 9
        assert protocol.read(out / "slot0/audit.json")["cells"] == 1
        assert (gate_summary.destination() / "probabilities_0_000.csv").exists()
        raise FirstCellComplete

    monkeypatch.setattr(coordinator, "start", launch)
    with pytest.raises(FirstCellComplete):
        coordinator.main()


def test_full_ledger_recount_and_rejection(tmp_path):
    """Exercise the whole plan with deterministic replay fixtures, not measured scores."""
    import json

    import protocol

    source = design.reference()
    m = next(iter(source.values()))
    ledger = []
    for case in design.schedule():
        prev = source.get(design.key(case), m)
        row = dict(
            case,
            eligible=True,
            prefix_sha=prev["prefix_sha"] if case["split"] == "held" else "d" * 64,
            support_sha=prev["support_sha"] if case["split"] == "held" else "f" * 64,
            arms={},
        )
        for req in design.REQUESTS:
            arm = prev["detail"][req]
            row["arms"][req] = {}
            for group in design.MODES:
                row["arms"][req][group] = dict(
                    arm,
                    initial_ready=0.42,
                    initial_done=0.11,
                    proposed_sha="b" * 64,
                    strict_stop=None if group == "C" and case["ordinal"] == 1 else arm["success"],
                )
        if case["split"] == "held":
            row["baseline_audit"] = design.verify_a(case, row)
        ledger.append(row)
    stats = gate_summary.summarize(gate_summary.audit(ledger))
    assert stats["held"]["A_exact_vs_previous"]["requested"] == 240
    assert stats["dev"]["eligible"] == 80
    assert stats["held"]["by_group"]["human_1"]["requested"]["by_gate"]["C"]["strict_n"] == 0
    assert stats["held"]["by_group"]["robot_2"]["requested"]["by_gate"]["B"]["strict_n"] == 60
    assert len(json.dumps(stats, allow_nan=False)) < 5_000_000
    protocol.atomic(tmp_path / "identity.json", {"model": design.MODEL, "devices": 7, "training": False})
    for rank in range(7):
        keys = {design.key(c) for c in design.assigned(rank, 7)}
        part = [row for row in ledger if design.key(row) in keys]
        protocol.atomic(tmp_path / f"part{rank}.json", part)
        assert (tmp_path / f"part{rank}.json").stat().st_size < 5 * 1024 * 1024
    assert gate_summary.recount(tmp_path) == stats
    with pytest.raises(ValueError):
        gate_summary.audit(ledger[:-1] + ledger[:1])
    ledger[0]["arms"]["requested"]["C"]["initial_ready"] = 0.9
    with pytest.raises(ValueError):
        gate_summary.audit(ledger)
