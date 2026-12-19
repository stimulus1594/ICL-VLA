"""Smoke, regressions and matched controls. No real checkpoint needed on the laptop."""

import assess
import design
import dual
import heads
import jax
import jax.numpy as j
import job
import numpy as np
import policy_head
import pytest
from protocol import atomic
from test_gates import Probe


def toy():
    rng = np.random.default_rng(33)
    x = []
    y = []
    # Identical request features for both phases. Correct ordering must reverse.
    for i in range(160):
        p = i % 2
        q = np.full(192, (-1.0) ** p) + rng.normal(0, 0.2, 192)
        x.append(np.stack([heads.inputs(q, np.full(192, (-1.0) ** k), np.zeros(8)) for k in range(2)]))
        y.append(heads.targets(p))
    return np.stack(x), np.stack(y), np.arange(160) >= 120


def test_fit_reload_and_reversal(tmp_path):
    x, y, d = toy()
    target = tmp_path / "new.npz"
    meta = heads.fit(x, y, d, target, steps=80)
    assert meta["best"]["both_decisions"] == 40
    assert meta["best"]["pair_order"] == 40
    assert set(meta["learned_keys"]) == {"w1", "b1", "w2", "b2", "out", "bias"}
    assert meta["parameters"] == 107842
    assert np.array_equal(heads.targets(2), [[0, 1], [0, 1]])
    with pytest.raises(ValueError):
        heads.load(target, "bad")
    with pytest.raises(ValueError):
        heads.fit(x, y, d & False, target, steps=1)


def test_slots_match_original():
    import joint_core as core

    w = core.init(12, 15, 11, 9)
    enc = core.encode_video(w, jax.random.normal(jax.random.key(7), (3, 16, 15)))
    slots, count = policy_head.slots(w, enc)
    for k in (0, 1):
        r = core.read(
            w,
            enc,
            j.zeros((3, 11)),
            j.zeros((3, 24, 7)),
            j.zeros((3, 25, 8)),
            j.zeros((3, 24), bool),
            j.full((3,), k),
            j.ones(3, bool),
            hard=True,
        )
        np.testing.assert_allclose(r["residual"], slots[:, k, :] @ w["local_out"], atol=1e-6)
        np.testing.assert_array_equal(count, r["count"])


def test_real_frozen_feature_graph():
    import network

    graph, params = network.fresh()
    fp = jax.ShapeDtypeStruct
    params = jax.tree.map(lambda x: fp(x.shape, j.bfloat16), params)
    obs = {
        "image": {k: fp((1, 224, 224, 3), j.uint8) for k in ("base_0_rgb", "left_wrist_0_rgb")},
        "image_mask": {k: fp((1,), bool) for k in ("base_0_rgb", "left_wrist_0_rgb")},
        "tokens": fp((1, 128), j.int32),
        "token_mask": fp((1, 128), bool),
        "state": fp((1, 32), j.float32),
    }
    vid, _, current = policy_head.extractors(graph)
    q, s = jax.eval_shape(current, params, obs)
    slots, n = jax.eval_shape(vid, params, fp((1, 16, 224, 224, 3), j.uint8))
    assert q.shape == (1, 192) and s.shape == (1, 8) and slots.shape == (1, 4, 192) and n.shape == (1,)


def test_action_and_auto_invariance(monkeypatch):
    import actor
    import runtime

    f = policy_head.Policy.__new__(policy_head.Policy)
    f.head = {**dict(zip(("mean", "scale"), (np.zeros(776), np.ones(776)))), **heads.init(toy()[0])[1]}
    f.enabled = True
    f.count = 2
    f.overrides = 0
    f.selected = np.ones((4, 192))
    cmd = np.ones((5, 7))
    st = np.zeros((1, 2))

    def query(*args):
        return cmd, {"request_valid": np.ones(1, bool), "count": np.array([2]), "status_logits": st}

    monkeypatch.setattr(actor.FrozenPolicy, "query", query)
    monkeypatch.setattr(f, "observation", lambda *args: (np.ones(192), np.ones(8)))
    for req in (-1, 0, 1):
        actions, v = f.query(None, None, None, runtime.history_inputs(), req, None)
        assert actions is cmd and ("original_status_logits" in v) == (req >= 0)
        if req == -1:
            assert v["status_logits"] is st
    assert f.overrides == 2


def test_order_and_mismatch():
    x = np.zeros((16, 224, 224, 3), np.uint8)
    videos = dual.compose(x, x + 1)
    np.testing.assert_array_equal(videos["AB"][:8], videos["BA"][8:])
    assert len(list(dual.cases("human"))) == 60
    a = {}
    for o in dual.ORDERS:
        for k in (1, 2):
            a[o + str(k)] = {
                "view": "v",
                "noise": "n",
                "scene": "s",
                "support": o,
                "slot": k - 1,
                "first_status": "EXECUTE",
                "first_object": dual.target(o, k),
                "lift_step": 11,
                "stopped": True,
                "predicted": 2,
                "verbs": ["grasp", "grasp"],
            }
    assert dual.score(a)["all_four"] and dual.score(a)["strict_four"]
    for k in (1, 2):
        a["BA" + str(k)]["first_object"] = dual.target("AB", k)
    assert (
        dual.score(a)["hits"] == 2 and not dual.score(a)["all_four"] and dual.score(a)["follows_order"] == 0
    )
    a["AB1"]["view"] = "changed"
    with pytest.raises(ValueError):
        dual.score(a)


def test_real_two_targets_and_no_gate(tmp_path, monkeypatch):
    import frozen
    from libero_icl import common

    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 10)
    c = next(dual.cases("human"))
    f = dual.certify(c)
    assert f["a"] and f["b"]
    monkeypatch.setattr(
        frozen,
        "video_for",
        lambda bank, row, req: np.full((16, 224, 224, 3), int(row["task"][-2:]), np.uint8),
    )
    r = dict(c, fixture=f, eligible=True, arms={})
    for mode in dual.MODES:
        r["arms"][mode] = dual.evaluate(Probe(), c, {}, f, mode, tmp_path)
    assess.audit_pair(r, "human")
    assert [r["arms"][m]["branches"]["AB1"]["steps"] for m in dual.MODES] == [0, 10, 0]
    assert r["arms"]["free"]["score"]["no_grasp"] == 4
    assert r["arms"]["free"]["score"]["strict_four"] is None


def test_direct_legacy(tmp_path, monkeypatch):
    from libero_icl import common

    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 10)
    c = next(design.schedule())
    r = dict(c, eligible=True, arms={})
    for m in assess.MODES:
        r["arms"][m] = assess.ordinary(Probe(), c, np.zeros((16, 224, 224, 3), np.uint8), None, m, tmp_path)
    assess.audit_pair(r, "fit")
    assert assess.single_stats([r])["learned"]["success"] == 0
    r["arms"]["learned"]["requested"]["proposed_sha"] = "bad"
    with pytest.raises(ValueError):
        assess.audit_pair(r, "fit")


def test_handoff(tmp_path, monkeypatch):
    from protocol import file_hash

    root = tmp_path / "runs" / "jvh19-human" / "h" / "work"
    trainer = tmp_path / "runs" / "jvh19-fit" / "other" / "work" / "out"
    monkeypatch.setattr(job, "ROOT", root)
    monkeypatch.setenv("FLEET_SHA", "c" * 40)
    assert job.head_source("jvh19-fit") is None
    trainer.mkdir(parents=True)
    head = trainer / "status.npz"
    head.write_bytes(b"hello")
    atomic(
        trainer / "head.json",
        {
            "model": design.MODEL,
            "code": "c" * 40,
            "origin": "jvh19-fit",
            "role": "fit",
            "frozen_verified": True,
            "head_sha": file_hash(head),
        },
    )
    assert job.head_source("jvh19-fit")[0] == head
    head.write_bytes(b"changed")
    with pytest.raises(ValueError):
        job.head_source("jvh19-fit")
    with pytest.raises(ValueError):
        job.head_source("../jvh19-fit")


def test_full_trainer_to_paired_evaluation(tmp_path, monkeypatch):
    import cohort
    import frozen
    import protocol

    root = tmp_path / "runs/jvh19-fit/pilot/work"
    out = root / "out"
    for module in (job, cohort, protocol):
        monkeypatch.setattr(module, "ROOT", root)
        monkeypatch.setattr(module, "OUT", out)
    for k, v in (
        ("FLEET_RUN", "jvh19-fit"),
        ("FLEET_SHA", "b" * 40),
        ("FLEET_GPU_COUNT", "8"),
        ("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"),
    ):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(frozen, "checkout", lambda root: tmp_path)
    monkeypatch.setattr(frozen, "verify_checkpoint", lambda src: design.MODEL)

    def fake_group(role, stage, origin, prior=None):
        if stage == "extract":
            x, y, _dev = toy()
            keys = [
                "object00",
                "object01",
                "object03",
                "object06",
                "object08",
                "spatial00",
                "object02",
                "spatial07",
            ]
            for i, name in enumerate(keys):
                slot = out / f"slot{i}"
                data = np.arange(160) < 128 if i < 6 else np.arange(160) >= 128
                heads.save(
                    slot / "cache.npz",
                    {
                        "x": x[data],
                        "y": y[data],
                        "dev": np.full(data.sum(), i >= 6),
                        "keys": np.array([name] * data.sum()),
                    },
                )
                atomic(slot / "extracted.json", {"rank": i})
        elif stage == "train":
            job.train()
        else:
            head, meta = job.head_source(origin)
            assert meta["steps"] == 800 and meta["parameters"] == 107842
            heads.load(head, meta["head_sha"])
            for i in range(8):
                rows = []
                for c in design.assigned(i, 8):
                    ref = design.reference().get(design.key(c), next(iter(design.reference().values())))
                    arms = {}
                    for m in assess.MODES:
                        arms[m] = {
                            k: dict(ref["detail"][k], initial_ready=0.55, proposed_sha="t")
                            for k in assess.REQUESTS
                        }
                    rows.append(
                        dict(
                            c,
                            eligible=True,
                            arms=arms,
                            support_sha=ref["support_sha"] if c["split"] == "held" else "dev",
                        )
                    )
                atomic(job.report() / f"part{i}.json", rows)
            return {"steps": 1, "attempts": 1280}

    monkeypatch.setattr(cohort, "group", fake_group)
    cohort.run("fit", "jvh19-fit")
    done = protocol.read(job.report() / "done.json")
    assert done["summary"]["matched_prior"] == 240 and done["base_verified_after"]
    assert done["summary"]["held_robot_1"]["pairs"] == 60


def test_extraction_split(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import batches
    import protocol

    def row(i):
        return {
            "split": "train",
            "suite": "libero_object",
            "task_id": i,
            "target_episode": i,
            "target_length": 30,
            "target_key": f"t{i}",
            "human_key": f"h{i}",
            "robot_key": f"r{i}",
        }

    records = [row(i) for i in range(10)] + [dict(row(1), split="dev")]
    monkeypatch.setattr(protocol, "pairs", lambda: records)
    monkeypatch.setattr(batches, "robot_path", lambda k: k)
    monkeypatch.setattr(batches, "mmap", lambda path, k: np.arange(30))
    monkeypatch.setattr(batches, "robot_stages", lambda t, v: batches.stage_pair(12, 25, v))
    monkeypatch.setattr(batches, "clip", lambda k: (k, None))
    model = SimpleNamespace(
        encode=lambda rgb: (np.ones((4, 192)), 2),
        observation=lambda top, wrist, state: (np.ones(192), np.ones(8)),
    )
    policy_head.extract(model, 0, 1, tmp_path, lambda *args: None)
    with np.load(tmp_path / "cache.npz", allow_pickle=False) as c:
        assert set(c["keys"][c["dev"]]) == {"object02"}
        assert set(c["keys"][~c["dev"]]) == {"object00", "object01", "object03", "object06", "object08"}
        assert len(c["x"]) == 96 and c["y"].shape == (96, 2, 2)


def test_one_view_per_fixture(tmp_path):
    t = np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3)
    w = t[::-1].copy()
    x = np.arange(8, dtype=np.float32)
    e = np.zeros((1, 50, 32), np.float32)
    case = next(dual.cases("robot"))
    path = tmp_path / "initial.npz"
    fixed = dual.shared_start(path, case, "a", t, w, x, e)
    rerender = dual.shared_start(path, case, "a", t + 1, w + 1, x, e)
    for a, b in zip(fixed, rerender):
        np.testing.assert_array_equal(a, b)
    for state, obs, z in [("b", x, e), ("a", x + 1, e), ("a", x, e + 1)]:
        with pytest.raises(ValueError):
            dual.shared_start(path, case, state, t, w, obs, z)


def test_incompatible_checkpoint_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("FLEET_SHA", "d" * 40)
    with pytest.raises(ValueError):
        job.validate_code({"code": "e" * 40}, "jvh19-fit", tmp_path)
    job.validate_code({"code": job.TRAIN_CODE}, "jvh19-fit", job.ROOT)
    with pytest.raises(ValueError):
        job.validate_code({"code": job.TRAIN_CODE}, "jvh19-fit-wrong", job.ROOT)


def test_paired_replay_journal(monkeypatch, tmp_path):
    import frozen
    import protocol
    from libero_icl import common

    local = tmp_path / "slot0"
    local.mkdir()
    actor = Probe()
    actor.calls = actor.inputs_checked = actor.overrides = 0
    actor.head = True
    orig = actor.query

    def counted(*args, **kwargs):
        actor.calls += 1
        actor.inputs_checked += 1
        actor.overrides += int(actor.enabled)
        return orig(*args, **kwargs)

    actor.query = counted
    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setenv("FLEET_RUN", "jvh19-human-test")
    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 5)
    monkeypatch.setattr(frozen, "supports", dict)
    monkeypatch.setattr(frozen, "support_inventory", lambda *args: design.reference_info()["supports_sha"])
    monkeypatch.setattr(
        frozen,
        "video_for",
        lambda bank, row, req: np.full((16, 224, 224, 3), int(row["task"][-2:]), np.uint8),
    )
    monkeypatch.setattr(assess, "setup_cases", lambda *args: [next(dual.cases("human"))])
    job.trials("human", 0, actor, local, "paired", lambda *args: None)
    audit = protocol.read(local / "paired.ok")
    assert audit["attempts"] == 12 and audit["head_calls"] > 0
    saved = protocol.read(job.report() / "part0.json")[0]
    assess.audit_pair(saved, "human")
    assert len({a["view"] for g in saved["arms"].values() for a in g["branches"].values()}) == 1
