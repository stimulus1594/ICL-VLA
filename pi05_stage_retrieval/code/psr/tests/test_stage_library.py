"""M1 tests (GOAL.md M1): splits, stage machine, library entries, candidate rules, adapter consistency.

  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q psr/tests/test_stage_library.py
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from psr import consts as C
from psr import episodes as E
from psr import library as L
from psr import rank
from psr import stage as S


# ---------------------------------------------------------------------------------------------------------------------
# splits

def test_splits_disjoint_and_counts():
    eps = E.load()
    by = {}
    for r in eps:
        by.setdefault(r["split"], set()).add(r["lerobot_episode"])
    names = list(by)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (by[a] & by[b]), (a, b)
    counts = json.load(open(C.PSR_DATA / "counts.json"))
    for s in ("library", "policy"):
        v = counts["splits"][s]
        assert (v["episodes"], v["frames"]) == C.REF_COUNTS[s]
    for s in ("retrieval_probe", "val", "held_out"):
        assert counts["splits"][s]["episodes"] == C.REF_COUNTS[s][0]
    assert not counts["problems"]
    for r in eps:  # positions after sorting by LeRobot episode index
        if r["role"] == "train":
            assert r["split"] == next((s for s, rr in C.SPLIT_POS.items() if r["position"] in rr), "policy")


def test_no_held_out_in_training_inputs():
    q = np.load(C.PSR_DATA / "queries" / "policy_queries.npy")
    assert not np.isin(q[:, 1], list(C.HELD_OUT)).any()
    rows = E.by_lerobot()
    assert {rows[int(le)]["split"] for le in np.unique(q[:, 2])} == {"policy"}
    ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
    lib = ~ent["is_support"]
    assert not np.isin(ent["task_index"][lib], list(C.HELD_OUT)).any()
    assert {rows[int(le)]["split"] for le in np.unique(ent["lerobot_episode"][lib])} == {"library"}
    assert set(np.unique(ent["task_index"][~lib])) <= set(C.HELD_OUT)
    assert (ent["position"][~lib] < 10).all()
    ns = json.load(open(C.PSR_DATA / "norm" / "norm_stats.json"))
    assert ns["frames"] == 61645 + 146036
    # training contexts only from the training library
    for k in ("K", "R"):
        ids = np.load(C.PSR_DATA / "retrieval" / f"policy_{k}.npy")
        assert lib[ids[ids >= 0]].all()
    g = np.load(C.PSR_DATA / "retrieval" / "policy_G.npy")
    assert {rows[int(x)]["split"] for x in np.unique(g)} == {"library"}


def test_l1_supports():
    sup = json.load(open(C.PSR_DATA / "counts.json"))["supports"]
    assert {k: v["L1"][0] for k, v in sup.items()} == C.L1_EPISODES
    assert all(len(v["L10"]) == 10 and v["L10"][0] == v["L1"][0] for v in sup.values())


# ---------------------------------------------------------------------------------------------------------------------
# stage machine

def _plan_grasp_place():
    return [S.Op(0, "GRASP", "milk_1", "pick up the milk"),
            S.Op(1, "PLACE", "milk_1", "place the milk in the basket", "goal", 0)]


def feed(m, seq):
    """seq: list of (cmd, pred, grasp) -> list of stage types."""
    return [m.update(c, [p], [g], []).stage_type for c, p, g in seq]


def test_grasp_needs_close_command_and_grasp_for_3_steps():
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    out = feed(m, [(-1, 0, 0), (1, 0, 1), (1, 0, 1), (1, 0, 1), (1, 0, 1)])
    assert out == ["GRASP", "GRASP", "GRASP", "PLACE", "PLACE"]
    m.reset()
    assert feed(m, [(1, 0, 1), (1, 0, 1), (-1, 0, 1), (1, 0, 1), (1, 0, 1)]) == ["GRASP"] * 5  # run broken


def test_empty_grasp_never_completes():
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    assert feed(m, [(1, 0, 0)] * 30) == ["GRASP"] * 30  # closing on nothing
    assert feed(m, [(-1, 0, 1)] * 10) == ["GRASP"] * 10  # touching with an open gripper


def test_drop_falls_back_after_release_wait():
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    feed(m, [(1, 0, 1)] * 3)
    assert m.cur.stage_type == "PLACE"
    out = feed(m, [(1, 0, 0)] * S.RELEASE_WAIT)
    assert out[:-1] == ["PLACE"] * (S.RELEASE_WAIT - 1) and out[-1] == "GRASP"
    assert any(e["event"] == "fallback" for e in m.events)
    feed(m, [(1, 0, 1)] * 3)  # re-grasp
    assert m.cur.stage_type == "PLACE"


def test_place_completes_on_predicate_3_steps_then_done():
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    feed(m, [(1, 0, 1)] * 3)
    out = feed(m, [(-1, 1, 1), (-1, 1, 0), (-1, 1, 0), (-1, 1, 0)])
    assert out == ["PLACE", "PLACE", "DONE", "DONE"]
    assert feed(m, [(-1, 0, 0)] * 20) == ["DONE"] * 20  # absorbing


def test_release_above_target_then_goal():
    """Released early but the object lands in the target within RELEASE_WAIT: no fallback, PLACE completes."""
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    feed(m, [(1, 0, 1)] * 3)
    out = feed(m, [(-1, 0, 0)] * 4 + [(-1, 1, 0)] * 3)
    assert out[-1] == "DONE" and "GRASP" not in out


def test_order_switch_and_push_and_aux():
    plan = [S.Op(0, "GRASP", "a", "pick up a"), S.Op(1, "PLACE", "a", "place a", "goal", 0),
            S.Op(2, "GRASP", "b", "pick up b"), S.Op(3, "PLACE", "b", "place b", "goal", 1)]
    m = S.StageMachine(plan, ["a", "b"])
    for _ in range(3):
        op = m.update(1, [0, 0], [0, 1], [])
    assert op.slot == 3 and m.held == "b"  # b first: PLACE b
    for _ in range(3):
        op = m.update(-1, [0, 1], [0, 0], [])
    assert op.slot == 0  # back to the first pending: GRASP a
    push = [S.Op(0, "PLACE", "plate_1", "push the plate", "goal", 0)]
    m = S.StageMachine(push, ["plate_1"])
    assert [m.update(1, [1], [0], []).stage_type for _ in range(3)] == ["PLACE", "PLACE", "DONE"]
    close = [S.Op(0, "CLOSE", "drawer", "close the drawer", "aux", 0, negate=True)]
    m = S.StageMachine(close, [])
    assert [m.update(-1, [], [], [1]).stage_type for _ in range(5)] == ["CLOSE"] * 5  # open
    assert [m.update(-1, [], [], [0]).stage_type for _ in range(3)] == ["CLOSE", "CLOSE", "DONE"]


def test_reset_clears_everything():
    m = S.StageMachine(_plan_grasp_place(), ["milk_1"])
    feed(m, [(1, 0, 1)] * 3 + [(-1, 1, 0)] * 3)
    assert m.cur.stage_type == "DONE"
    m.reset()
    assert m.cur.stage_type == "GRASP" and m.held is None and not m.events and m.t == -1


def test_offline_labels_reproduce_from_signals():
    st = np.load(C.PSR_DATA / "stages.npz")
    plans = json.load(open(C.PSR_DATA / "plans.json"))["plans"]
    tasks = json.load(open(C.PSR_DATA / "signals" / "tasks.json"))
    rows = E.by_lerobot()
    off = {int(e): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, e in enumerate(st["episodes"])}
    for le in (814, 0, 1278, 12, 500, 1600):
        r = rows[le]
        s = np.load(C.PSR_DATA / "signals" / f"ep_{le:04d}.npz")
        act = np.load(f"{r['dir']}/actions.npy")
        a, _ = S.run_episode(S.ops_from_json(plans[str(r["task_index"])]["ops"]), tasks[str(r["task_index"])]["moved"],
                             act, s["preds"], s["grasps"], s["aux"])
        assert np.array_equal(a, st["slots"][off[le][0]:off[le][1]])


def test_held_out_plans_fixed():
    plans = json.load(open(C.PSR_DATA / "plans.json"))["plans"]
    for ti in C.HELD_OUT:
        p = plans[str(ti)]
        assert p["role"] == "held_out" and [o["stage_type"] for o in p["ops"]] == ["GRASP", "PLACE"]


# ---------------------------------------------------------------------------------------------------------------------
# library entries and candidate rules

def test_entries_stride_boundaries_padding():
    ent = json.load(open(C.PSR_DATA / "library" / "entries.json"))["entries"]
    by_ep = {}
    for e in ent:
        by_ep.setdefault(e["lerobot_episode"], []).append(e)
    st = np.load(C.PSR_DATA / "stages.npz")
    off = {int(x): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, x in enumerate(st["episodes"])}
    for le, ee in list(by_ep.items())[:40]:
        slots = st["slots"][off[le][0]:off[le][1]]
        starts = sorted(e["start_frame"] for e in ee)
        exp = [s for a, b, _ in L.intervals(slots) for s in range(a, b, C.STRIDE)]
        assert starts == sorted(exp)
        for e in ee:
            assert slots[e["start_frame"]] == e["subtask_slot"]
            assert e["stage_start"] <= e["start_frame"] < e["stage_end"]
            assert e["crosses_stage_boundary"] == (min(e["start_frame"] + 25, e["episode_length"]) > e["stage_end"])
            assert e["real_action_length"] == min(25, e["episode_length"] - e["start_frame"])
    a = np.arange(30 * 7, dtype=np.float32).reshape(30, 7)
    a[:, -1] = 1.0
    seg, k = L.seg_actions(a, 20)
    assert k == 10 and np.array_equal(seg[:10], a[20:30]) and (seg[10:, :6] == 0).all() and (seg[10:, 6] == 1.0).all()


def test_candidates_and_top_k_rules():
    st = np.array([0, 1, 0, 0, 1, 0])
    allowed = np.array([1, 1, 1, 0, 1, 1], bool)
    c = rank.candidates(st, allowed, 0)
    assert list(c) == [0, 2, 5]
    assert list(rank.candidates(st, allowed, 0, stage_filter=False)) == [0, 1, 2, 4, 5]
    ids, v = rank.top_k(np.array([0.5, 0.9, 0.9], np.float32), c)
    assert list(ids) == [2, 5, 0]  # tie 0.9 -> smaller segment id first
    ids, v = rank.top_k(np.array([0.3], np.float32), np.array([7]))
    assert list(ids) == [7, -1, -1] and np.isnan(v[1:]).all()
    ids, _ = rank.top_k(np.zeros(0, np.float32), np.zeros(0, np.int64))
    assert list(ids) == [-1, -1, -1]
    r1 = rank.random_k(np.arange(100), np.random.default_rng([1, 2]))
    r2 = rank.random_k(np.arange(100), np.random.default_rng([1, 2]))
    assert list(r1) == list(r2) and len(set(r1)) == 3
    assert list(rank.random_k(np.array([4, 9]), np.random.default_rng(0)))[2] == -1


def test_precomputed_contexts_obey_rules():
    ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
    q = np.load(C.PSR_DATA / "queries" / "policy_queries.npy")
    qst = np.load(C.PSR_DATA / "queries" / "policy_stage_type.npy")
    K = np.load(C.PSR_DATA / "retrieval" / "policy_K.npy")
    Ks = np.load(C.PSR_DATA / "retrieval" / "policy_K_sims.npy")
    R = np.load(C.PSR_DATA / "retrieval" / "policy_R.npy")
    assert (ent["stage_type"][K] == qst[:, None]).all() and (ent["stage_type"][R] == qst[:, None]).all()
    assert (np.diff(Ks, axis=1) <= 0).all()
    assert all(len(set(r)) == 3 for r in R[:2000])
    lib = np.load(C.PSR_DATA / "rd" / "library_vecs.npy")
    qv = np.load(C.PSR_DATA / "rd" / "policy_vecs.npy", mmap_mode="r")
    allowed = ~ent["is_support"]
    for i in (0, 5000, 77777, 146035):  # recompute K and R from scratch
        c = rank.candidates(ent["stage_type"], allowed, int(qst[i]))
        ids, _ = rank.top_k(lib[c] @ np.asarray(qv[i]), c)
        assert list(ids) == list(K[i])
        assert list(rank.random_k(c, np.random.default_rng([rank.R_SEED, i]))) == list(R[i])
    assert len(np.unique(q[:, 0])) == 904


# ---------------------------------------------------------------------------------------------------------------------
# closed-loop adapter == offline labelling of the same simulation (needs MuJoCo; one episode per suite)

@pytest.mark.parametrize("le", [814, 1278, 12, 400])
def test_adapter_matches_offline_replay_labels(le):
    """The adapter attached to a live LIBERO env, driven by eval_libero's loop structure (10 settle steps, then the
    LeRobot actions), gives exactly the offline 'replay' stage sequence (same signals, same machine)."""
    import os

    import h5py

    from psr.adapter import StageAdapter
    from psr.signals import _make_env, bddl_path

    rows = E.by_lerobot()
    r = rows[le]
    plans = json.load(open(C.PSR_DATA / "plans.json"))["plans"]
    tasks = json.load(open(C.PSR_DATA / "signals" / "tasks.json"))
    plan = S.ops_from_json(plans[str(r["task_index"])]["ops"])
    env = _make_env(bddl_path(r["suite"], r["suite_task_id"]))  # ControlEnv: OffScreenRenderEnv without the cameras
    ad = StageAdapter(plan, tasks[str(r["task_index"])]["moved"])
    ad.attach(env)
    with h5py.File(C.RAW / r["suite"] / r["hdf5_file"]) as f:
        s0 = f["data"][r["demo_key"]]["states"][0]
    act = np.load(f"{r['dir']}/actions.npy")
    env.reset()
    env.set_init_state(s0)
    for _ in range(10):
        env.step([0, 0, 0, 0, 0, 0, -1.0])
    slots = []
    for a in act:
        slots.append(ad.state()["subtask_slot"])
        env.step(a.astype(np.float64).tolist())
    env.close()
    st = np.load(C.PSR_DATA / "stages.npz")
    i = int(np.flatnonzero(st["episodes"] == le)[0])
    ref = st["slots_replay"][st["offsets"][i]:st["offsets"][i + 1]]
    assert np.array_equal(np.asarray(slots), ref)
