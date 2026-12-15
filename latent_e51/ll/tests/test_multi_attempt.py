"""multi_attempt (GOAL.md section 4.1), CPU only.

Fake env (pure Python): records, success, history / shared first attempt / early end interfaces, seeds, result file,
--save_states. Real LIBERO env without cameras (physics only): attempt 1 is step for step the trial of
libero_icl.eval_libero.run_task with the same stochastic policy; every attempt starts from the same scene; later
attempts get other noise.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import helpers as H
import multi_attempt as M


@pytest.fixture
def fake_common(monkeypatch):
    from libero_icl import common

    monkeypatch.setattr(common, "obs_to_images", H.fake_images)
    monkeypatch.setattr(common, "get_suite", lambda name: H.FakeSuite())
    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 40)
    return common


def run_fake(tmp_path, opts, n=4, policy=None, env=None, task_id=3):
    env = env or H.FakeEnv()
    policy = policy or H.NoisePolicy(seed=7)
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / f"task_{task_id:02d}.json"
    np.random.seed(7)
    r = M.run_task(policy, H.args_for("libero_object", n), task_id, out, opts=opts,
                   make_env=lambda task, res, seed: (env.seed(seed), env)[1])
    return r, json.loads(out.read_text()), out, env, policy


def test_attempt_seed_formula():
    assert M.attempt_seed("libero_object", 5, 3, 2) == 20_500_302
    assert M.attempt_seed("libero_90", 87, 29, 4) == 58_702_904
    seen = {M.attempt_seed(s, t, i, k) for s in M.SUITE_CODE for t in (0, 9, 89) for i in (0, 1, 49) for k in (2, 3, 4)}
    assert len(seen) == len(M.SUITE_CODE) * 27
    for bad in [("libero_object", 5, 3, 1), ("libero_object", 100, 0, 2), ("libero_object", 1, 1000, 2)]:
        with pytest.raises(ValueError):
            M.attempt_seed(*bad)


def test_parse_options_splits_arguments():
    o, rest = M.parse_options(["--attempts", "4", "--save_states", "1", "--policy", "contextflow", "--seed", "7",
                               "--theta", "45", "--compensate", "1", "--save_retrieval", "0", "--out_dir", "x"])
    assert (o.attempts, o.save_states, o.theta, o.compensate) == (4, True, 45.0, True)
    assert rest == ["--policy", "contextflow", "--seed", "7", "--save_retrieval", "0", "--out_dir", "x"]
    with pytest.raises(ValueError):
        M.Options(attempts=1, branches=True)
    with pytest.raises(ValueError):
        M.Options(compensate=True)


def test_install_patches_run_task():
    from libero_icl import eval_libero

    orig = eval_libero.run_task
    try:
        M.install(M.Options(attempts=2), eval_libero, ["multi_attempt", "--attempts", "2"])
        assert eval_libero.run_task.func is M.run_task and eval_libero.run_task.keywords["opts"].attempts == 2
    finally:
        eval_libero.run_task = orig


def test_records_and_result_file(tmp_path, fake_common):
    r, d, out, env, pol = run_fake(tmp_path, M.Options(attempts=3), n=4, env=H.FakeEnv(goal_dist=0.02))
    assert d["num_trials"] == 4 and d["attempts"] == 3 and d["init_states"] == [0, 1, 2, 3]
    assert d["seed_formula"] == M.SEED_FORMULA and d["libero_latent_version"] == M.VERSION
    assert r["num_success"] == d["num_success"] == d["num_success_by_attempt"][0]
    lines = out.read_text().splitlines()
    i0 = lines.index(' "trials": [')
    assert [json.loads(x.rstrip(","))["init_state"] for x in lines[i0 + 1:i0 + 5]] == [0, 1, 2, 3]  # one line each
    for tr in d["trials"]:
        a = tr["attempts"]
        assert [x["attempt"] for x in a] == [1, 2, 3]
        assert a[0]["policy_seed"] is None
        assert [x["policy_seed"] for x in a[1:]] == [M.attempt_seed("libero_object", 3, tr["init_state"], k) for k in (2, 3)]
        assert len({x["scene"] for x in a}) == 1 and len({x["np_rng_before_reset"] for x in a}) == 1
        for x in a:
            assert x["ended_by"] == ("success" if x["success"] else "max_steps")
            executed = x["steps"] + 1 if x["success"] else x["steps"]  # policy steps run (eval_libero's convention)
            assert x["steps"] <= 40 and (x["success"] or x["steps"] == 40)
            assert len(x["eef_path"]) == executed + 1
            assert x["num_inferences"] == -(-executed // 5)
    # successes and failures both occur, and the later attempts are not copies of the first
    flat = [x["success"] for tr in d["trials"] for x in tr["attempts"]]
    assert any(flat) and not all(flat)
    assert any(tr["attempts"][0]["eef_path"] != tr["attempts"][1]["eef_path"] for tr in d["trials"])


def test_first_attempts_do_not_depend_on_k(tmp_path, fake_common):
    _, d1, *_ = run_fake(tmp_path / "k1", M.Options(attempts=1), n=5)
    _, d4, *_ = run_fake(tmp_path / "k4", M.Options(attempts=4), n=5)
    for a, b in zip(d1["trials"], d4["trials"]):
        x, y = a["attempts"][0], b["attempts"][0]
        assert {k: v for k, v in x.items() if k != "seconds"} == {k: v for k, v in y.items() if k != "seconds"}


def test_gripper_close_record(tmp_path, fake_common):
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=1), n=3)
    for tr in d["trials"]:
        a = tr["attempts"][0]
        fc = a["first_close"]
        assert fc is not None and 0 <= fc["step"] <= a["steps"]
        assert fc["eef"] == a["eef_path"][fc["step"]]


def test_history_interface(tmp_path, fake_common):
    pol = H.HistoryPolicy(seed=7)
    run_fake(tmp_path / "prev", M.Options(attempts=3, history="previous"), n=2, policy=pol)
    assert pol.histories == [[], [(1, None)], [(1, None), (2, None)]] * 2
    pol = H.HistoryPolicy(seed=7)
    run_fake(tmp_path / "none", M.Options(attempts=3, history="none"), n=2, policy=pol)
    assert pol.histories == [[], [], []] * 2


def test_shared_first_attempt_branches(tmp_path, fake_common):
    pol = H.HistoryPolicy(seed=7)
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=3, branches=True), n=3, policy=pol)
    assert pol.histories == [[], [(1, None)], [(1, None), (2, "history")], [], []] * 3
    _, plain, *_ = run_fake(tmp_path / "plain", M.Options(attempts=3, history="none"), n=3)
    for tr, pl in zip(d["trials"], plain["trials"]):
        assert len(tr["attempts"]) == 1 and set(tr["branches"]) == {"history", "no_history"}
        h, nh = tr["branches"]["history"], tr["branches"]["no_history"]
        assert [x["attempt"] for x in h] == [2, 3] and [x["branch"] for x in nh] == ["no_history"] * 2
        assert [x["policy_seed"] for x in h] == [x["policy_seed"] for x in nh]  # same seeds in both branches
        # B-free policy: both branches equal the plain chain (history has no effect on NoisePolicy's actions)
        for x, y, z in zip(h, nh, pl["attempts"][1:]):
            assert x["eef_path"] == y["eef_path"] == z["eef_path"]
        assert tr["attempts"][0]["eef_path"] == pl["attempts"][0]["eef_path"]
    assert d["branch_success_by_attempt"]["history"] == d["branch_success_by_attempt"]["no_history"]


def stop_at_7(info):
    return info["step"] >= 7


def test_stop_hook(tmp_path, fake_common):
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=2, stop_hook="test_multi_attempt:stop_at_7"), n=3,
                        env=H.FakeEnv(goal_dist=10.0))
    for tr in d["trials"]:
        for a in tr["attempts"]:
            assert a["ended_by"] == "stop_hook" and a["steps"] == 7 and not a["success"]


def test_save_states(tmp_path, fake_common):
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=2, save_states=True), n=2)
    for tr in d["trials"]:
        z = np.load(tmp_path / tr["states_file"])
        assert z["model_xml"].tobytes().decode() == "<mujoco model='fake'/>"
        assert z["np_rng_before_reset"].shape == (624,)
        for a in tr["attempts"]:
            k = a["attempt"]
            st, ap, ae = z[f"a{k}_states"], z[f"a{k}_actions_policy"], z[f"a{k}_actions_executed"]
            n_pol = len(a["eef_path"]) - 1
            assert st.shape[0] == n_pol + 1 == a["num_saved_states"] and ap.shape == ae.shape == (n_pol, 7)
            np.testing.assert_array_equal(ap, ae)
            # the saved state before policy step s is (time, eef, gripper) of the fake env: eef = eef_path[s]
            np.testing.assert_allclose(st[:, 1:4], np.asarray(a["eef_path"]), atol=1e-5)


def test_l2_rotation_in_runner(tmp_path, fake_common):
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=1, theta=45.0, save_states=True), n=2, env=H.FakeEnv(goal_dist=10))
    for tr in d["trials"]:
        a = tr["attempts"][0]
        assert a["l2"]["theta_deg"] == (45.0 if tr["init_state"] % 2 == 0 else -45.0)
        z = np.load(tmp_path / tr["states_file"])
        import latent

        R = latent.rot_z(a["l2"]["theta_deg"])
        np.testing.assert_allclose(z["a1_actions_executed"][:, :3], z["a1_actions_policy"][:, :3] @ R.T, atol=1e-12)
        np.testing.assert_array_equal(z["a1_actions_executed"][:, 3:], z["a1_actions_policy"][:, 3:])
    _, d, *_ = run_fake(tmp_path / "c", M.Options(attempts=1, theta=45.0, compensate=True, save_states=True), n=2,
                        env=H.FakeEnv(goal_dist=10))
    for tr in d["trials"]:
        a = tr["attempts"][0]
        assert a["l2"]["compensate"] and a["l2"]["max_compensation_error"] < 1e-6
        z = np.load(tmp_path / "c" / tr["states_file"])
        np.testing.assert_allclose(z["a1_actions_executed"], z["a1_actions_policy"], atol=1e-6, rtol=0)


# ----------------------------------------------------------------------------------------------------------------------
# real LIBERO env (physics only)

@pytest.fixture
def cpu_libero(monkeypatch):
    from libero_icl import common

    monkeypatch.setattr(common, "obs_to_images", H.fake_images)
    monkeypatch.setitem(common.MAX_STEPS, "libero_object", 25)
    return common


def test_first_attempt_matches_eval_libero(tmp_path, cpu_libero, monkeypatch):
    """B0's smoke test on CPU: same task (O2, libero_object 5), same env seed, a stochastic policy with
    ContextFlowPolicy's random-number handling. The original eval loop and the runner (K = 3) see the same actions
    at every env.step of attempt 1, for every init state."""
    from libero_icl import eval_libero

    n, K = 4, 3
    ref_log, ma_log = [], []
    args = H.args_for("libero_object", n, out_dir=str(tmp_path / "ref"))
    np.random.seed(7)
    monkeypatch.setattr(cpu_libero, "make_env", H.cpu_env_factory(ref_log))
    ref = eval_libero.run_task(H.NoisePolicy(seed=7), args, 5, tmp_path / "ref.json")
    np.random.seed(7)
    M.run_task(H.NoisePolicy(seed=7), args, 5, tmp_path / "task_05.json", opts=M.Options(attempts=K),
               make_env=H.cpu_env_factory(ma_log))
    d = json.loads((tmp_path / "task_05.json").read_text())
    assert len(ref_log) == n and len(ma_log) == n * K
    for i in range(n):
        assert ma_log[K * i] == ref_log[i]  # every action of attempt 1, settle steps included
        a1, rt = d["trials"][i]["attempts"][0], ref["trials"][i]
        assert (a1["success"], a1["steps"], a1["num_inferences"]) == (rt["success"], rt["steps"], rt["num_inferences"])
        for k in range(1, K):
            assert ma_log[K * i + k] != ma_log[K * i]  # other noise
        att = d["trials"][i]["attempts"]
        assert len({a["scene"] for a in att}) == 1 and len({a["np_rng_before_reset"] for a in att}) == 1


def test_reset_draws_fixture_placement():
    """Why the runner sets the numpy generator back before every later attempt: LIBERO's reset places the fixtures
    with np.random and the init state does not contain them, so consecutive resets give different scenes."""
    import multi_attempt as MA
    from libero.libero import benchmark

    b = benchmark.get_benchmark_dict()["libero_goal"]()
    env = H.cpu_env_factory()(b.get_task(1), 256, 7)
    init = b.get_task_init_states(1)[0]
    st = np.random.get_state()
    env.reset()
    env.set_init_state(init)
    d1 = MA.scene_digest(env)
    pos1 = np.array(env.env.sim.model.body_pos)
    env.reset()
    env.set_init_state(init)
    d2 = MA.scene_digest(env)
    np.random.set_state(st)
    env.reset()
    env.set_init_state(init)
    d3 = MA.scene_digest(env)
    env.close()
    assert d1 != d2 and d1 == d3
    assert not np.array_equal(pos1, np.zeros_like(pos1))


def test_property_initializers_grow_with_resets():
    """Found 12-03 on LIBERO-90 29 (KITCHEN_SCENE5, white cabinet) and 38 (KITCHEN_SCENE8, flat stove): every hard
    reset appends one more OpenCloseSampler / TurnOnOffSampler, so with the numpy generator set back the next reset
    still places the fixture elsewhere. Truncating the list before the reset gives the same scene again."""
    import multi_attempt as MA
    from libero.libero import benchmark

    b = benchmark.get_benchmark_dict()["libero_90"]()
    env = H.cpu_env_factory()(b.get_task(29), 256, 7)
    init = b.get_task_init_states(29)[0]
    n0 = MA.n_property_initializers(env)
    st = np.random.get_state()
    env.reset()
    env.set_init_state(init)
    d1, n1 = MA.scene_digest(env), MA.n_property_initializers(env)
    np.random.set_state(st)
    env.reset()
    env.set_init_state(init)
    d2 = MA.scene_digest(env)
    np.random.set_state(st)
    MA.truncate_property_initializers(env, n0)
    env.reset()
    env.set_init_state(init)
    d3, n3 = MA.scene_digest(env), MA.n_property_initializers(env)
    env.close()
    assert n1 == n0 + 1 and d2 != d1  # the bug: same generator state, other scene
    assert d3 == d1 and n3 == n1


def test_runner_same_scene_with_property_initializers(tmp_path, cpu_libero, monkeypatch):
    """LIBERO-90 29 (a scene with an open-drawer init condition), K = 3, a stochastic policy: every attempt of an init
    state starts from the same scene, and attempt 1 is step for step the trial of the original eval loop, also for the
    init states after the first (the standard evaluation does one reset per init state)."""
    from libero_icl import eval_libero

    monkeypatch.setitem(cpu_libero.MAX_STEPS, "libero_90", 15)
    n, K = 3, 3
    ref_log, ma_log = [], []
    args = H.args_for("libero_90", n, out_dir=str(tmp_path / "ref"))
    np.random.seed(7)
    monkeypatch.setattr(cpu_libero, "make_env", H.cpu_env_factory(ref_log))
    ref = eval_libero.run_task(H.NoisePolicy(seed=7), args, 29, tmp_path / "ref.json")
    np.random.seed(7)
    M.run_task(H.NoisePolicy(seed=7), args, 29, tmp_path / "task_29.json", opts=M.Options(attempts=K),
               make_env=H.cpu_env_factory(ma_log))
    d = json.loads((tmp_path / "task_29.json").read_text())
    for i in range(n):
        assert ma_log[K * i] == ref_log[i]
        a1, rt = d["trials"][i]["attempts"][0], ref["trials"][i]
        assert (a1["success"], a1["steps"], a1["num_inferences"]) == (rt["success"], rt["steps"], rt["num_inferences"])
        att = d["trials"][i]["attempts"]
        assert len({a["scene"] for a in att}) == 1 and len({a["np_rng_before_reset"] for a in att}) == 1
