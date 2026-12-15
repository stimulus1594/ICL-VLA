"""ctx_index unit tests (GOAL.md section 3.4), CPU. Run:

  JAX_PLATFORMS=cpu python -m pytest -q contextflow/tests/test_ctx_index.py

Real demonstrations are read from contextflow_pi05/data/libero4 (read only): the six A8 demonstrations as the test-time
demonstrations, training episodes as targets. The policy tests use a random dummy-size model (the SigLIP tower keeps
its real size, as in test_contextflow.py).
"""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import pytest

from contextflow import config as _config
from contextflow import ctx_index as ci
from contextflow import data as _data

A8 = {"S1": (1278, 101, 46, 96), "S2": (1280, 107, 56, 100), "O1": (814, 175, 55, 161), "O2": (821, 132, 55, 114),
      "TO1": (807, 143, 52, 130), "TO2": (808, 148, 51, 131)}  # LeRobot episode, length, close, open (GOAL.md 1.1, 1.4)
SUITE = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
DATA = f"{_config.CF_ROOT}/data/libero4"


def _orig_demo_arrays(ep, norm_stats, *, frames: int = 8, steps: int = 128, full: bool = False) -> dict:
    """contextflow.data.demo_arrays at 91e63f02c82c (relayout), verbatim: the reference for U."""
    length = ep.length
    fi = np.arange(length) if full else _data.uniform_indices(length, frames)
    si = np.arange(length) if full else _data.uniform_indices(length, steps)
    state = np.asarray(ep.load("state"))[si]
    actions = np.asarray(ep.load("actions"))[si][:, :7]
    return {
        "demo_images": {cam: np.asarray(ep.load(f)[fi]) for cam, f in _data.CAMERA_FILES.items()},
        "demo_state": _data.quantile_normalize(state, norm_stats["state"]),
        "demo_actions": _data.quantile_normalize(actions, norm_stats["actions"]),
        "demo_mask": np.bool_(True),
    }


def _same_bytes(a: dict, b: dict) -> bool:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.asarray(x).shape == np.asarray(y).shape
        and np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


@pytest.fixture(scope="module")
def norm():
    return _data.load_norm_stats(f"{_config.CF_ROOT}/data/norm_stats.json")


@pytest.fixture(scope="module")
def a8():
    return {k: _data.find_episode(DATA, v[0]) for k, v in A8.items()}


def _src(ep) -> dict:
    return {k: np.asarray(ep.load(k)) for k in ("top_image", "wrist_image", "state", "actions")}


# ---------------------------------------------------------------------------------------------------------------------
# U is unchanged


def test_u_arrays_bytewise_identical(norm, a8):
    """U through demo_arrays (unchanged code) and through the generic gather of ctx_index (what CtxIndexPolicy uses) are
    byte-identical to demo_arrays of 91e63f02c82c, on the six A8 demonstrations and some training episodes."""
    from libero_icl.episodes import list_episodes

    eps = list(a8.values()) + list_episodes(DATA, [100, 109, 116, 120])[::17]
    for ep in eps:
        ref = _orig_demo_arrays(ep, norm)
        assert _same_bytes(_data.demo_arrays(ep, norm), ref)
        assert _same_bytes(_data.demo_arrays(ep, norm, index="U", j=3), ref)
        a = ci.index_arrays(_src(ep), "U", seg=ci.segment_demo(ep.load("actions"), ep.load("state")))
        assert _same_bytes(_data.index_demo(a, norm), ref)


def test_cfdataset_u_draws_unchanged(norm, monkeypatch):
    """CFDataset with demo_index U gives the same sample as before for the same demonstration draw (no extra draw)."""
    tr = _data.CFTransform(norm, 128, 32, True)
    ds = _data.CFDataset(DATA, [120, 121], 50, tr, use_demo=True)
    real = np.random.default_rng
    for i in (0, 500, 3000):
        monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: real(1234))
        out = ds[i]
        t, e, s = (int(x) for x in ds.index[i])
        others = [x for x in ds.by_task[t] if x != e]
        d = ds.all_episodes[(t, int(real(1234).choice(others)))]
        ref = _orig_demo_arrays(d, norm)
        assert _same_bytes({k: out[k] for k in ref}, ref)
    monkeypatch.setattr(np.random, "default_rng", real)


# ---------------------------------------------------------------------------------------------------------------------
# segments and key frames


def test_a8_segments(a8):
    """The six A8 demonstrations switch exactly twice (GOAL.md 1.4) and each close-open is one transport."""
    for k, (_, L, c, o) in A8.items():
        ep = a8[k]
        seg = ci.segment_demo(ep.load("actions"), ep.load("state"))
        assert seg.length == L and seg.transports == ((c, o),) and seg.bounds == (0, c, o, L), (k, seg)
        assert seg.missed == () and seg.trailing_close is None


def _demo(L, events, xy_jump=0.2):
    """A constructed demonstration: gripper commands from (time, sign) events (start open), EE xy moving by xy_jump
    between each close and the next open."""
    a = np.zeros((L, 7), np.float32)
    st = np.zeros((L, 8), np.float32)
    g, x = -1.0, 0.0
    ev = dict(events)
    for t in range(L):
        if t in ev:
            g = float(ev[t])
        a[t, 6] = g
        st[t, 0] = x
        if g > 0:
            x += xy_jump / 10.0
        st[t, 6], st[t, 7] = (0.001, -0.001) if g > 0 else (0.04, -0.04)
        a[t, :6] = 0.1 * (t + 1)
    return a, st


def test_key_frames_examples():
    for (L, c, o), want in {(101, 46, 96): [0, 19, 38, 46, 54, 88, 96, 100],  # S1: o + 8 clipped onto L - 1, gap filled
                            (107, 56, 100): [0, 24, 48, 56, 64, 92, 100, 106],  # S2
                            (175, 55, 161): [0, 47, 55, 63, 153, 161, 169, 174]}.items():  # O1: {0, c-8, ..., L-1}
        a, st = _demo(L, [(c, 1), (o, -1)])
        seg = ci.segment_demo(a, st)
        assert seg.transports == ((c, o),)
        assert ci.key_frames(seg).tolist() == want
        assert ci.frame_indices("K", L, seg=seg).tolist() == want
        assert ci.step_indices("K", L).tolist() == ci.uniform_indices(L, 128).tolist()
    # no transport: K = U
    a, st = _demo(120, [])
    seg = ci.segment_demo(a, st)
    assert ci.key_frames(seg).tolist() == ci.uniform_indices(120, 8).tolist()
    # two transports: candidates by priority, 8 kept (0, L-1, c0, o0, c1, o1, then c0-8, c0+8)
    a, st = _demo(300, [(40, 1), (100, -1), (160, 1), (240, -1)])
    seg = ci.segment_demo(a, st)
    assert seg.transports == ((40, 100), (160, 240))
    assert ci.key_frames(seg).tolist() == [0, 32, 40, 48, 100, 160, 240, 299]


def test_local_and_gl_indices_and_padding():
    L = 60
    a, st = _demo(L, [(20, 1), (40, -1)])
    img = np.arange(L, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    src = {"top_image": img, "wrist_image": img + 1, "state": st, "actions": a}
    # L at j = 5: frames 5 + (-16, -8, 0, ..., 40), steps 5 - 16 .. 5 + 111
    fi = ci.frame_indices("L", L, j=5)
    assert fi.tolist() == [-11, -3, 5, 13, 21, 29, 37, 45]
    si = ci.step_indices("L", L, j=5)
    assert si.tolist() == list(range(-11, 117))
    arr = ci.index_arrays(src, "L", j=5)
    assert arr["top_image"][:, 0, 0, 0].tolist() == [0, 0, 5, 13, 21, 29, 37, 45]  # images: end points repeated
    assert arr["state"].shape == (128, 8) and np.array_equal(arr["state"][:11], np.repeat(st[:1], 11, 0))
    assert np.array_equal(arr["state"][-56:], np.repeat(st[-1:], 56, 0))  # states repeat the last step
    # actions: zero motion and the nearest end's gripper command outside the demonstration
    assert np.all(arr["actions"][:11, :6] == 0) and np.all(arr["actions"][:11, 6] == a[0, 6])
    assert np.all(arr["actions"][-56:, :6] == 0) and np.all(arr["actions"][-56:, 6] == a[-1, 6])
    assert np.array_equal(arr["actions"][11:11 + L], a[:, :7])
    # GL at j = 50: U's 8 frames / 128 steps, then 50 + (-8, 0, 8, 16) and 50 - 8 .. 50 + 55
    fi = ci.frame_indices("GL", L, j=50)
    assert fi[:8].tolist() == ci.uniform_indices(L, 8).tolist() and fi[8:].tolist() == [42, 50, 58, 66]
    si = ci.step_indices("GL", L, j=50)
    assert si.shape == (192,) and si[:128].tolist() == ci.uniform_indices(L, 128).tolist()
    assert si[128:].tolist() == list(range(42, 106))
    arr = ci.index_arrays(src, "GL", j=50)
    assert arr["top_image"].shape[0] == 12 and arr["top_image"][8:, 0, 0, 0].tolist() == [42, 50, 58, 59]
    assert arr["actions"].shape == (192, 7) and np.all(arr["actions"][128 + 18:, :6] == 0)


# ---------------------------------------------------------------------------------------------------------------------
# switches, phases, alignment


def test_switch_debounce():
    g = [-1] * 5 + [1, 1] + [-1] * 3 + [1] * 3 + [-1] * 2
    assert ci.switches(g) == [(10, 1)]  # 2-step blip ignored; last 2-step open not confirmed
    assert ci.switches([1, 1, 1, -1, -1, -1]) == [(0, 1), (3, -1)]
    assert ci.switches([1, 1, 1, -1, -1]) == [(0, 1)]
    assert ci.switches([-1, 1, 1, -1, 1, 1, 1]) == [(4, 1)]
    # causal: the switches of g_0..g_{t-1} are those confirmed by step t
    full = ci.switches(g + [-1] * 5)
    for t in range(len(g) + 5):
        assert ci.switches((g + [-1] * 5)[:t]) == [x for x in full if x[0] + 3 <= t]


def _rollout(events, n, moves):
    """signs of n steps from (time, sign) events and grid states: x position jumps by moves[(a, b)] between steps a, b."""
    signs = np.full(n, -1, np.int8)
    ev = dict(events)
    cur = -1
    for t in range(n):
        cur = ev.get(t, cur)
        signs[t] = cur
    xs = np.zeros(n + 1)
    for (a, b), d in moves.items():
        xs[b:] += d
    states = {x: np.array([xs[x], 0, 0, 0, 0, 0, 0.04, -0.04]) for x in range(0, n + 1)}
    return signs, states


def test_missed_grasp_returns_to_approach_phase():
    # close at 20 (confirmed 23 -> grid 25), open at 30 (confirmed 33 -> grid 35) with 2 cm: missed grasp;
    # close at 50, open at 90 with 30 cm: transport
    signs, states = _rollout([(20, 1), (30, -1), (50, 1), (90, -1)], 140, {(26, 34): 0.02, (60, 80): 0.30})
    seen = {}
    for t in range(0, 141, 5):
        ph = ci.rollout_phase(signs[:t], lambda x: states[x], t)
        seen[t] = (ph.q, ph.tau)
    assert seen[20] == (0, 0)
    assert seen[25] == (1, 20)  # provisional phase 1 from the close
    assert seen[30] == (1, 20)  # open not confirmed yet
    assert seen[35] == (0, 0)  # judged a missed grasp: back to phase 0, start time unchanged
    assert seen[50] == (0, 0) and seen[55] == (1, 50)
    assert seen[90] == (1, 50) and seen[95] == (2, 90)  # transport: phase 2 from the open
    seg = ci.Segments(200, (0, 60, 120, 200), ((60, 120),), (), None)
    assert ci.phase_position(seg, 0, 0, 30) == 30 and ci.phase_position(seg, 0, 0, 100) == 59  # waits at B_1 - 1
    assert ci.phase_position(seg, 1, 50, 55) == 65 and ci.phase_position(seg, 1, 50, 200) == 119
    assert ci.phase_position(seg, 2, 90, 95) == 125
    assert ci.phase_position(seg, 3, 150, 160) == 199  # past the last segment: L - 1
    assert ci.phase_position(seg, 4, 150, 160) == 199


def test_judgment_uses_grid_states():
    # the EE moves 10 cm at step 41, after the open's judgment at grid point 35: a missed grasp
    signs, states = _rollout([(10, 1), (32, -1)], 60, {(36, 41): 0.10})
    # open 32 confirmed at 35 -> grid 35; close 10 confirmed 13 -> grid 15; xy(35) - xy(15) = 0 -> missed
    assert ci.rollout_phase(signs[:35], lambda x: states[x], 35).q == 0
    signs, states = _rollout([(10, 1), (33, -1)], 60, {(30, 38): 0.10})
    # open 33 confirmed at 36 -> grid 40: xy(40) - xy(15) = 10 cm -> transport (the step-36 state is not used)
    assert ci.rollout_phase(signs[:40], lambda x: states[x], 40).q == 2
    assert ci.rollout_phase(signs[:35], lambda x: states[x], 35).q == 1  # not judged before grid 40
    # training frames between grid points: confirmed at 36, judged at 40, so frame 38 is still provisional
    ph = ci.rollout_phase(signs[:38], lambda x: states[x], 38)
    assert ph.q == 1 and ph.pending_close == 10


def test_trailing_close_and_demo_missed_grasp():
    a, st = _demo(100, [(30, 1), (70, -1), (80, 1)])
    seg = ci.segment_demo(a, st)
    assert seg.transports == ((30, 70),) and seg.trailing_close == 80 and seg.bounds == (0, 30, 70, 80, 100)
    a, st = _demo(100, [(20, 1), (25, -1), (40, 1), (80, -1)], xy_jump=0.05)
    seg = ci.segment_demo(a, st)  # first close-open moves 2.5 cm: missed, stays in the approach phase
    assert seg.missed == ((20, 25),) and seg.transports == ((40, 80),) and seg.bounds == (0, 40, 80, 100)


def test_dataset_and_tracker_give_the_same_j(a8):
    """The same trajectory through the training alignment (dataset) and through the test-time tracker (policy)."""
    from libero_icl.episodes import list_episodes

    demo = ci.segment_demo(a8["O1"].load("actions"), a8["O1"].load("state"))
    for ep in list_episodes(DATA, [120, 121, 109, 116])[::9]:
        acts, st = ep.load("actions", mmap=False), ep.load("state", mmap=False)
        tr = ci.PhaseTracker(5)
        for t in range(0, ep.length - 5, 5):
            assert tr.observe(st[t]) == t
            ph = tr.phase()
            ph2, j2 = ci.train_alignment(demo, acts, st, t)
            assert (ph.q, ph.tau) == (ph2.q, ph2.tau) and ci.phase_position(demo, ph.q, ph.tau, t) == j2
            tr.returned(np.concatenate([acts[t:t + 5], np.zeros((5, 7))]))


def test_demo_fed_to_itself_follows_time(a8):
    """No-model check: the A8 demonstration as its own rollout gives j = t except just after a switch."""
    for k, ep in a8.items():
        acts, st = ep.load("actions", mmap=False), ep.load("state", mmap=False)
        seg = ci.segment_demo(acts, st)
        for t in range(0, ep.length, 5):
            _, j = ci.train_alignment(seg, acts, st, t)
            near = min(abs(t - b) for b in seg.bounds[1:-1])
            assert j == t or (t >= j >= t - 8 and near <= 8), (k, t, j)


def test_jitter_range_and_clip():
    rng = np.random.default_rng(0)
    d = [ci.jitter(50, 100, rng, 8) - 50 for _ in range(4000)]
    assert min(d) == -8 and max(d) == 8 and len(set(d)) == 17
    assert all(0 <= ci.jitter(2, 100, rng, 8) for _ in range(200)) and all(ci.jitter(97, 100, rng, 8) <= 99 for _ in range(200))
    assert ci.jitter(5, 100, rng, 0) == 5


def test_cfdataset_l_uses_target_alignment(norm, monkeypatch):
    """CFDataset with index L: the demonstration window starts at the target frame's alignment + jitter."""
    tr = _data.CFTransform(norm, 128, 32, True)
    ds = _data.CFDataset(DATA, [120], 50, tr, use_demo=True, demo_index="L", align_jitter=0)
    for i in (10, 700, 1500):
        t, e, s = (int(x) for x in ds.index[i])
        rng = np.random.default_rng(7)
        others = [x for x in ds.by_task[t] if x != e]
        d = ds.all_episodes[(t, int(rng.choice(others)))]
        out = ds.indexed_demo(d, (t, e), s, rng)
        _, j = ci.train_alignment(ds.segments[(t, d.ep)], ds.actions[(t, e)], ds.state[(t, e)], s)
        ref = _data.index_demo(ci.index_arrays(_src(d), "L", j=j), norm)
        assert _same_bytes(out, ref)
        assert out["demo_images"]["base_0_rgb"].shape == (8, 224, 224, 3) and out["demo_state"].shape == (128, 8)


# ---------------------------------------------------------------------------------------------------------------------
# policy (random dummy-size model)


_MODELS: dict = {}


def _policy(index="L", align="phase", **kw):
    """A CtxIndexPolicy on a random dummy-size model (one model per demonstration size, shared by the tests)."""
    from contextflow.policy import CtxIndexPolicy

    base = _config.get_config("debug_cf_a2")
    sizes = ci.SIZES[index]
    cfg = dataclasses.replace(base, demo_index=index,
                              model=dataclasses.replace(base.model, demo_frames=sizes[0], demo_steps=sizes[1]))
    if sizes not in _MODELS:
        _MODELS[sizes] = cfg.model.create(jax.random.key(0))
    return CtxIndexPolicy(cfg, None, align=align, model=_MODELS[sizes], **kw)


@pytest.fixture(scope="module")
def pol_l():
    p = _policy("L")
    p.set_task("libero_object", 7)
    return p


def _obs_of(ep, t):
    return ep.load("top_image")[t], ep.load("wrist_image")[t], ep.load("state")[t]


def test_policy_reset_and_independent_trials(pol_l, a8):
    """reset() starts every trial at phase 0 / t 0; a trial after another gives the same alignments as a fresh one."""
    ep = a8["TO1"]
    acts = ep.load("actions", mmap=False)

    def trial(p, ts):
        p.reset()
        out = []
        for t in ts:
            img, wr, st = _obs_of(ep, t)
            tt, j, d = p.align_position(img, st)
            out.append((tt, j, d["q"], d["tau"]))
            p.tracker.returned(np.concatenate([acts[t:t + 5], np.zeros((5, 7))]))
        return out

    ts = list(range(0, 140, 5))
    first = trial(pol_l, ts)
    assert first[0] == (0, 0, 0, 0) and max(x[2] for x in first) == 2
    second = trial(pol_l, ts)
    assert second == first
    assert trial(pol_l, ts[:3])[0] == (0, 0, 0, 0)


def test_policy_cache_recomputed_equals_set_task(a8):
    """The cache recomputed at an inference equals (bitwise) the cache of the same arrays computed at set_task."""
    p = _policy("U", force_recompute=True)
    p.set_task("libero_object", 7)
    d, _ = p._build(None)
    assert _same_bytes(d, p.static_d)
    a, b = jax.device_get(p.cache), jax.device_get(p._cache_of(d))
    assert _same_bytes(a, b)
    # dynamic index: the per-inference cache equals a cache of the same window computed separately
    q = _policy("L")
    q.set_task("libero_object", 7)
    d1, idx = q._build({"task": 60})
    d2 = _data.index_demo(ci.index_arrays(_src(a8["O1"]), "L", j=60), q.norm_stats)
    assert _same_bytes(d1, d2) and idx["task"]["frames"] == [44, 52, 60, 68, 76, 84, 92, 100]
    assert _same_bytes(jax.device_get(q._cache_of(d1)), jax.device_get(q._cache_of(d2)))


def test_policy_infer_records_and_static_cache(pol_l, a8):
    ep = a8["TO2"]
    pol_l.reset()
    img, wr, st = _obs_of(ep, 0)
    actions, info = pol_l.infer(img, wr, st, "pick up the ketchup and place it in the basket")
    assert actions.shape == (5, 7) or actions.shape[1] == 7
    assert info["t_pol"] == 0 and info["q"] == 0 and info["j"] == 0 and info["g"] == []
    img, wr, st = _obs_of(ep, 5)
    _, info = pol_l.infer(img, wr, st, "")
    assert info["t_pol"] == 5 and len(info["g"]) == 5
    assert pol_l.demo_info["index"] == "L" and pol_l.demo_info["lerobot_episode"] == 814


def test_mismatch_parts_map_by_phase(a8):
    """Swapped parts of a dynamic index: the paired task's episode with the same (q, t - tau) on its own segments."""
    p = _policy("L", demo_actions="mismatch")
    p.set_task("libero_object", 7)  # O1; mismatch = O2's A8 demonstration
    assert p.demo_info["part_episodes"] == {"images": 814, "state": 814, "actions": 821}
    seg2 = p.src["mismatch"]["seg"]
    assert seg2.bounds == (0, 55, 114, 132)
    assert ci.map_phase(seg2, 1, 55, 70) == 70 and ci.map_phase(seg2, 2, 161, 170) == 123
    d, idx = p._build({"task": 70, "mismatch": 40})
    ref_img = ci.index_arrays(_src(a8["O1"]), "L", j=70)
    ref_act = ci.index_arrays(_src(a8["O2"]), "L", j=40)
    assert np.array_equal(d["demo_images"]["base_0_rgb"], ref_img["top_image"])
    assert np.array_equal(d["demo_actions"], _data.quantile_normalize(ref_act["actions"], p.norm_stats["actions"]))
    assert np.array_equal(d["demo_state"], _data.quantile_normalize(ref_img["state"], p.norm_stats["state"]))
    u = _policy("U", demo_images="mismatch")
    u.set_task("libero_object", 7)
    ref = _orig_demo_arrays(a8["O2"], u.norm_stats)
    assert _same_bytes(u.static_d["demo_images"], ref["demo_images"])
    assert _same_bytes(u.static_d["demo_actions"], _orig_demo_arrays(a8["O1"], u.norm_stats)["demo_actions"])


def test_state_alignment_matches_replay_policy(a8):
    """`state` alignment = relayout.replay_policy's state rule."""
    from relayout import replay_policy

    ep = a8["O2"]
    st = ep.load("state", mmap=False)
    rp = replay_policy.ReplayPolicy("state")
    rp.set_task("libero_object", 5)
    j = 0
    for t in range(0, 130, 5):
        s = st[t] + 0.003
        j, _ = ci.state_position(st, s, j)
        _, info = rp.infer(None, None, s, "")
        assert info["demo_step"] == j


def test_replay_phase_follows_demo(a8):
    from relayout import replay_policy

    ep = a8["O1"]
    acts, st = ep.load("actions", mmap=False), ep.load("state", mmap=False)
    rp = replay_policy.ReplayPolicy("phase")
    rp.set_task("libero_object", 7)
    rp.reset()
    for t in range(0, 170, 5):
        chunk, info = rp.infer(None, None, st[t], "")
        _, j = ci.train_alignment(rp.seg, acts, st, t)
        assert info["j"] == j and np.array_equal(chunk[0], acts[j, :7])
        # execute the demonstration's own actions so that the history equals the demonstration
        rp.tracker.last_chunk = np.concatenate([acts[t:t + 5], np.zeros((5, 7))])


def test_dinov2_features_match_original(a8):
    """vis alignment: CtxIndexPolicy.vis_embed is libero_icl.dinov2's embedding, unchanged."""
    import torch

    from libero_icl import dinov2

    p = _policy("L", align="vis")
    p._dino = dinov2.load_dinov2("cpu")
    imgs = np.asarray(a8["S1"].load("top_image")[[0, 30, 60]])
    with torch.no_grad():
        ref = dinov2.embed(imgs, p._dino)
    got = p.vis_embed(imgs)
    assert got.shape == (3, 49152) and np.array_equal(got, ref)
    p.set_task("libero_spatial", 3)
    assert p.vis_feats.shape == (101, 49152)
    assert np.array_equal(p.vis_feats[[0, 30, 60]], dinov2.embed_batched(np.asarray(a8["S1"].load("top_image")), p._dino)[[0, 30, 60]])
    t, j, d = p.align_position(imgs[1], a8["S1"].load("state")[30])
    assert t == 0 and j == 30 and d["vis_dist"] < 1.0  # batch 1 vs batch 101: equal up to float rounding
