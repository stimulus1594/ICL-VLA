"""Tests use no production checkpoints or future outcomes."""

import actor
import arena
import frozen
import jax
import jax.numpy as j
import metrics
import network
import numpy as np
import plan
import protocol
import pytest
import runtime
import trials


def test_plan():
    expected = {"video": 240, "index": 240, "retry0": 500, "retry1": 500, "retry2": 500}
    seen = set()
    for role, n in expected.items():
        parts = [frozen.assigned(role, i) for i in range(8)]
        pool = {frozen.identifier(r) for p in parts for r in p}
        assert len(pool) == sum(len(p) for p in parts) == n
        if role.startswith("retry"):
            assert not pool & seen
            seen.update(pool)
            for t in plan.HELD + plan.SEEN:
                for src in plan.SOURCES:
                    for angle in (-42, -18, 0, 18, 42):
                        assert sum(k[0] == src and k[1] == t and k[3] == angle for k in pool) == 5
    assert seen == {frozen.identifier(r) for r in plan.jobs("D")}
    assert len(seen & {frozen.identifier(r) for r in plan.jobs("B")}) == 120


def test_signed_angles_history():
    a = np.arange(1.0, 8.0)
    for theta in [-18, 18, -42, 42]:
        b = arena.rotate(a, theta)
        np.testing.assert_allclose(arena.rotate(b, -theta), a)
        assert np.sign(b[1] - a[1] * np.cos(np.radians(theta))) == np.sign(theta)
    h = runtime.history_inputs(np.arange(30 * 7).reshape(30, 7), np.arange(31 * 8).reshape(31, 8))
    u, s, v = frozen.mismatched(h)
    assert v.sum() == 24 and np.array_equal(np.roll(h[0], 7, axis=0), u)
    assert np.array_equal(s, h[1]) and np.array_equal(v, h[2])
    assert not runtime.history_inputs()[2].any()


def test_gating():
    q = {
        "count": np.array([2]),
        "verb_logits": np.eye(8)[[0, 2, 3, 1]][None],
        "selected_weight": np.eye(4)[1][None],
        "status_logits": np.array([[4, -4]]),
        "request_valid": np.ones(1, bool),
    }
    assert actor.resolve("in", q) == actor.resolve(2, q) == 1
    assert actor.resolve("on", q) == actor.resolve(3, q) == -2
    assert actor.resolve(None, q) == -1
    assert actor.gate(-2, q, 0) == ("INVALID", 0)
    assert actor.gate(1, q, 0) == ("EXECUTE", 0)
    q["status_logits"][:] = [-4, -4]
    assert actor.gate(1, q, 0) == ("NOT_READY", 0)
    q["status_logits"][:] = [-4, 4]
    assert actor.gate(1, q, 0) == ("CHECK", 1)
    assert actor.gate(1, q, 1)[0] == "DONE"
    q["verb_logits"][0, 1] = q["verb_logits"][0, 0]
    assert actor.resolve("grasp", q) == -2


def test_temporal_and_pairing():
    x = [{"step": i * 5, "count": 2, "stage": v, "truth": v} for i, v in enumerate([0, 0, 1, 1, 0])]
    out = trials.auto_metrics(x, 10)
    assert out["correct"] == 5 and out["clock"] == 4 and out["boundary_tp"] == 2
    row = {"scene_sha": "scene", "observation_sha": "o", "noise_sha": "abc"}
    with pytest.raises(ValueError):
        trials.paired({"a": row, "b": dict(row, noise_sha="other")})
    with pytest.raises(ValueError):
        metrics.audit("video", frozen.cases("video")[:-1])


def test_actor_real_graph_shapes():
    g, s = network.fresh()
    n = 1
    f = jax.ShapeDtypeStruct
    obs = {
        "image": {k: f((n, 224, 224, 3), j.uint8) for k in ("base_0_rgb", "left_wrist_0_rgb")},
        "image_mask": {k: f((n,), bool) for k in ("base_0_rgb", "left_wrist_0_rgb")},
        "tokens": f((n, 128), j.int32),
        "token_mask": f((n, 128), bool),
        "state": f((n, 32), j.float32),
    }
    x = f((n, 16, 224, 224, 3), j.uint8)
    prep, step = actor.build(g)
    s = jax.tree.map(lambda z: f(z.shape, j.bfloat16), s)
    cache = jax.eval_shape(prep, s, x, f((n,), bool))
    hist = tuple(f((n,) + a.shape, a.dtype) for a in runtime.history_inputs())
    for ablate in (False, True):
        act, info = jax.eval_shape(
            lambda a, b, c, d, e, k, toggle=ablate: step(a, b, c, d, e, k, toggle),
            s,
            obs,
            cache,
            hist,
            f((1,), j.int32),
            f((n, 50, 32), j.float32),
        )
        assert act.shape == (1, 5, 7)
        assert info["spans"].shape == (1, 4, 2) and info["verb_logits"].shape == (1, 4, 8)


def test_missing_prefix_never_imputed():
    rows = [
        dict(r, eligible=False, why="no_verified_grasp", support_sha="d" * 64) for r in frozen.cases("index")
    ]
    with pytest.raises(ValueError):
        metrics.audit("index", rows)
    raw = [r for r in rows if r["ordinal"] == 2]
    result = metrics.index_metrics(raw)
    assert result["valid"] == 0 and result["missing_prefix"] == 120
    assert result["ordinal_vs_wrong"] is None


def test_no_mixed_checkpoint(tmp_path):
    p = tmp_path / "runs"
    with pytest.raises(ValueError):
        frozen.checkout(p)
    work = p / frozen.UPSTREAM / "node" / "work"
    work.mkdir(parents=True)
    with pytest.raises(ValueError):
        frozen.checkout(p)
    protocol.atomic(work / "out/stage_2.json", {})
    checkpoint = frozen.checkout(p)
    protocol.atomic(checkpoint / "manifest.json", {"role": "full", "step": 1000})
    with pytest.raises(ValueError):
        frozen.verify_checkpoint(checkpoint)


def test_all_five_folders_join(tmp_path):
    """All-negative fixtures must remain legitimate zeros, with missing groups rejected."""
    import hashlib

    folders = []
    sha = "3" * 64

    def digest(task, rank):
        return hashlib.sha256((task + str(rank)).encode()).hexdigest()

    for role in frozen.ROLES:
        p = tmp_path / role
        folders.append(p)
        protocol.atomic(
            p / "done.json",
            dict(
                frozen.stamp(role, sha),
                supports_sha=sha,
                no_leakage=True,
                cold_load=True,
                checks=[{"rank": i, "cold_load": True, "no_leakage": True, "model": sha} for i in range(8)],
            ),
        )
        for rank in range(8):
            rows = []
            for case in frozen.assigned(role, rank):
                row = dict(
                    case, scene_sha=sha, support_sha=digest(case["task"], case["support_rank"]), first_sha=sha
                )
                fields = case.get("conditions", case.get("retries"))
                row["detail"] = {
                    k: {
                        "scene_sha": sha,
                        "observation_sha": sha,
                        "noise_sha": sha,
                        "first_sha": sha,
                        "success": False,
                        "steps": 1,
                        "reached": False,
                        "status": "AUTO",
                        "first_status": "AUTO",
                        "invalid_probe": True,
                        "task_success": False,
                    }
                    for k in fields
                }
                if role == "video":
                    row.update(wrong_sha=digest(case["wrong_task"], case["support_rank"]))
                    row["detail"]["correct"].update(
                        auto=trials.auto_metrics([{"stage": 0, "truth": 0, "count": 2, "step": 0}], 100),
                        local_mae=0.0,
                    )
                if role == "index":
                    row.update(prefix_sha=sha, eligible=True)
                if role.startswith("retry"):
                    row.update(
                        initial={"success": False}, first_success=False, arms={k: False for k in fields}
                    )
                else:
                    row.update({k: False for k in fields})
                rows.append(row)
            protocol.atomic(p / f"part{rank}.json", rows)
    out = metrics.merge(folders)
    assert out["joint_score"]["by_source"]["robot"]["auto"]["episodes"] == 120
    assert out["overlap_n"] == 120 and out["missing_prefix"] == 0
    with pytest.raises(ValueError):
        metrics.merge(folders[:-1])
