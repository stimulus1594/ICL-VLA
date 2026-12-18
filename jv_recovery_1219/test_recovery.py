"""Run from the repository root, with pinned code paths set by test.sh."""

from __future__ import annotations

import random

import batches
import bc_slots
import jax
import jax.numpy as j
import network
import numpy as np
import policy_bridge
import protocol
import pytest
import runner
import train
from flax import nnx


def test_plan_and_pairs():
    plan = list(protocol.scenarios())
    assert len(plan) == len({protocol.sample_key(r) for r in plan}) == 120
    assert {p["task"] for p in plan}.isdisjoint(protocol.HELD)
    assert len(list(protocol.scenarios(("correct",), ("robot",)))) == 20
    assert [len(runner.stages(r)) for r in protocol.ROLES] == [1, 3, 3, 3]
    rec = [
        dict(
            p,
            scene_sha="s",
            support_sha=p["condition"],
            first_sha="a",
            noise_sha="b",
            norm_sha="c",
            first5=[[0] * 7] * 5,
            success=p["condition"] == "correct",
            finite=True,
        )
        for p in plan
    ]
    assert protocol.summarize(rec, plan)["paired"]["robot_vs_wrong"]["wins"] == 20
    assert protocol.compare(rec, rec)["first5_equal"] == 120
    with pytest.raises(ValueError):
        protocol.summarize(rec[:-1] + rec[:1], plan)
    with pytest.raises(ValueError):
        protocol.compare([dict(rec[0], scene_sha="new")] + rec[1:], rec)


def test_stage_requests_and_tail():
    stages = batches.stage_pair(25, 45, "in")
    for i, expected in enumerate([(1, 0), (1, 0), (0, 0), (0, 1)]):
        t, k = batches.request_query(stages, 50, i, random.Random(7))
        y, m = bc_slots.supervision(stages, stages, range(16), t, k, np.arange(50) + t < 50, verified=True)
        assert tuple(y["status"]) == expected
        assert m.sum() == (stages[k]["frame_end"] - t if expected[0] else 0)


def test_failure_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(batches, "LL", tmp_path)
    r = {
        "suite": "libero_object",
        "task_id": 4,
        "init": 7,
        "split": "train",
        "scene_hash": "same",
        "theta_deg": -28,
        "command_frame": "pre_rotation_policy_command",
    }
    for key, good in [("failure", False), ("target", True)]:
        p = tmp_path / "data/e51" / key
        p.mkdir(parents=True)
        r[key + "_meta"] = str((p / "meta.json").relative_to(tmp_path))
        protocol.atomic(
            p / "meta.json",
            {
                "suite": r["suite"],
                "task_id": 4,
                "init_state": 7,
                "scene": "same",
                "theta_deg": -28,
                "split": "train",
                "success": good,
                "compensate": good,
            },
        )
        np.save(p / "state", np.zeros((29, 8), np.float32))
        np.save(p / "actions", np.ones((29, 7), np.float32))
        for cam in ("top_image", "wrist_image"):
            np.save(p / cam, np.zeros((29, 1, 1, 3), np.uint8))
    p, (_, _, mask) = batches.retry_pair(r)
    assert p.name == "target" and mask.sum() == 24
    x = batches.target_at(p, 27)
    assert x["mask"].sum() == 2 and (x["actions"][2:] == 0).all()
    for change in (
        {"init": 31},
        {"scene_hash": "other"},
        {"theta_deg": 28},
        {"failure_meta": r["target_meta"]},
    ):
        with pytest.raises(ValueError):
            batches.retry_pair(dict(r, **change))


def test_support_split():
    rows = [
        {
            "suite": "libero_" + t[:-2],
            "task_id": int(t[-2:]),
            "target_key": f"robot/{t}/ep_{i}",
            "target_episode": i,
            "split": "dev",
        }
        for t in protocol.DEV
        for i in range(5)
    ]
    assert len(batches.Support(rows).keys) == 40
    bad = dict(rows[0], split="train", human_key="h", robot_key="r")
    with pytest.raises(ValueError):
        batches.Support(rows + [bad])


def test_real_structure():
    _, s = network.fresh()
    a = network.train_inventory(s, "full")
    b = network.train_inventory(s, "partial")
    assert a["n_update"] == a["n_total"] == 2090161872
    assert b["n_update"] == 1662229200 and b["n_total"] == a["n_total"]
    assert a["n_update"] - b["n_update"] == a["total"]["action_base"]
    x = s.to_pure_dict()
    base = {k: v for k, v in x.items() if k != "joint"}
    policy_bridge.merge_base(x, base)
    with pytest.raises(ValueError):
        policy_bridge.merge_base(x, dict(base, extra=0))
    with pytest.raises(ValueError):
        policy_bridge.merge_base(x, {})


class TinyImage(nnx.Module):
    def __init__(self):
        self.scale = nnx.Param(j.ones(12))

    def __call__(self, x, train):
        return j.tile(x[:, 0, 0, None, :], (1, 1, 4)) * self.scale.value, None


class TinyLLM(nnx.Module):
    def __init__(self):
        self.scale = nnx.Param(j.ones(12))
        self.block_1 = nnx.Param(j.ones(12))
        self.lora_1 = nnx.Param(j.ones(12))

    def __call__(self, xs, mask, positions, kv_cache=None, adarms_cond=None):
        p, s = xs
        cache = j.sum(p, 1) * self.scale.value if p is not None else kv_cache
        return (None, s + cache[:, None, :] * (self.block_1.value + self.lora_1.value) / 100), cache


class TinyVision(nnx.Module):
    def __init__(self):
        self.img = TinyImage()
        self.llm = TinyLLM()


class TinyComp(nnx.Module):
    def __init__(self):
        self.w = nnx.Param(j.ones(12))

    def __call__(self, tokens, cam_ids):
        return j.repeat(tokens[:, :, 0, :], 4, axis=1) * self.w.value


class Tiny(nnx.Module):
    def __init__(self):
        self.cfg = network.config().model
        self.action_horizon = 5
        self.PaliGemma = TinyVision()
        self.demo_image_comp = TinyComp()
        self.action_out_proj = nnx.Linear(12, 12, rngs=nnx.Rngs(5))
        policy_bridge.attach(self, token_width=12, hidden=12)

    def _current_images(self, pre, obs, train):
        return obs.images

    def embed_current(self, obs, images):
        return images, j.ones(images.shape[:2], bool), j.asarray([True, False, False, False])

    def _embed_actions(self, x, t, state):
        return x, j.ones(x.shape[:2], bool), j.asarray([True, False, False, False, False]), t


def small_batch():
    rng = np.random.default_rng(19)

    def f(*shape):
        return rng.normal(size=shape).astype("f")

    return {
        "current": {
            "image": f(4, 4, 12),
            "image_mask": np.ones(4, bool),
            "tokens": np.zeros((4, 1), np.int32),
            "token_mask": np.ones((4, 1), bool),
            "state": f(4, 8),
        },
        "rgb": np.broadcast_to(rng.integers(0, 255, (4, 16, 1, 1, 3), np.uint8), (4, 16, 224, 224, 3)),
        "history": (f(4, 24, 7), f(4, 25, 8), np.ones((4, 24), bool)),
        "request": np.array([-1, 1, -1, 1], np.int32),
        "mask": np.ones((4, 5), bool),
        "actions": f(4, 5, 12),
        "groups": np.array([0, 1, 0, 1], np.int32),
        "labels": {
            "count0": np.ones(4, np.int32),
            "segments": np.ones((4, 16), np.int32),
            "active": np.ones(4, np.int32),
            "verbs": np.ones((4, 4), np.int32),
            "status": f(4, 2) > 0,
            "angle_valid": np.ones(4, bool),
            "angle_vector": f(4, 2),
        },
    }


@pytest.mark.parametrize("role", ["full", "partial"])
def test_update_policy(role):
    g, s = nnx.split(Tiny())
    init, step = train.functions(g, network.update_selector(role), train.make_optimizer())
    state = init(s)
    batch = small_batch()
    step = jax.jit(step)
    state2, probe = step(state, batch, 0, True)
    train.check_grad(probe, role, True)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(state2)))
    for i in range(2):
        state2, info = step(state2, batch, i, False)
        train.check_grad(info, role)

    def w(st):
        return st[0].to_pure_dict()["PaliGemma"]["llm"]

    assert np.array_equal(w(state)["block_1"], w(state2)["block_1"]) == (role == "partial")
    assert not np.array_equal(w(state)["lora_1"], w(state2)["lora_1"])
    assert float(info["update"]["joint_hist_out"]) > 0


def test_multidevice_update_and_checkpoint(tmp_path, monkeypatch):
    from openpi.training import sharding

    if jax.device_count() != 8:
        pytest.skip("test.sh requests 8 virtual CPU devices")
    mesh = sharding.make_mesh(8)
    g, s = nnx.split(Tiny())
    init, step = train.functions(g, network.update_selector("partial"), train.make_optimizer())
    shape = jax.eval_shape(init, s)
    spec = sharding.fsdp_sharding(shape, mesh, log=False)
    replicate = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    state = jax.jit(init, out_shardings=spec)(jax.device_put(s, spec[0]))
    batch = jax.tree.map(lambda x: np.concatenate([x, x]), small_batch())
    fn = jax.jit(
        step,
        in_shardings=(spec, split, replicate, replicate),
        out_shardings=(spec, replicate),
        donate_argnums=(0,),
    )
    for i in (0, 1):
        with sharding.set_mesh(mesh):
            state, metrics = fn(state, jax.device_put(batch, split), j.int32(i), j.bool_(False))
        train.check_grad(metrics, "partial")
    norm = tmp_path / "norm.json"
    norm.write_text("{}")
    monkeypatch.setattr(train, "NORM", norm)
    train.write_checkpoint(state[2], tmp_path / "ema", {"step": 2})
    loaded = network.load_tree(tmp_path / "ema/params")
    network.exact(s.to_pure_dict(), loaded)
    assert all(
        np.array_equal(x, y) for x, y in zip(jax.tree.leaves(state[2].to_pure_dict()), jax.tree.leaves(loaded))
    )
    with pytest.raises(ValueError):
        train.write_checkpoint(state[2], tmp_path / "ema", {"step": 3})


def test_readonly_score_handoff(tmp_path, monkeypatch):
    import handoff_eval as h

    root = tmp_path / "runs"
    role = "full"
    batch = h.BATCH[role]
    prior = root / batch / "node-a" / "work"
    target = root / "score" / "node-b" / "work"
    marker = prior / "out" / "stage_2.json"
    manifest = prior / "out" / "checkpoints" / role / str(h.STEPS) / "manifest.json"
    report = prior / "reports" / "jv_recovery_1219" / batch
    source = {p: "same" for p in ["train.py", "batches.py", "protocol.py", "network.py"]}
    monkeypatch.setattr(h, "ROOT", target)
    monkeypatch.setattr(h, "report_dir", lambda _: target / "reports")
    monkeypatch.setattr(h, "identity", lambda _: {"source_sha": source, "norm_sha": "stats"})
    info = {
        "role": role,
        "code": h.TRAIN_SHA,
        "step": h.STEPS,
        "strict_equal": True,
        "source_sha": source,
        "norm_sha": "stats",
        "inventory": {"n_update": 7},
        "inputs_sha": "ordered",
    }
    protocol.atomic(manifest, info)
    protocol.atomic(marker, {})
    for name in ("joint_probe", "flow_probe", "effective_updates", "milestone_200", "milestone_1000"):
        protocol.atomic(
            report / (name + ".json"),
            {"checkpoint_written": True, "inputs_sha": "ordered", "seen": {}, "loss": 1.0, "flow": 1.0},
        )
    assert h.upstream(role) == manifest.parent
    protocol.atomic(manifest, dict(info, code="wrong"))
    with pytest.raises(ValueError):
        h.upstream(role)
    (root / batch / "node-c" / "work").mkdir(parents=True)
    with pytest.raises(ValueError):
        h.locate(root, role)
