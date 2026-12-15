"""latent (GOAL.md section 4.2), CPU only: L1 groups and goal predicates from the LIBERO benchmark and bddl files, the
L1 judge's three rules, the L2 rotation and its compensation."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest

import helpers as H
import latent as L

# Read off the bddl files' (:goal ...) blocks (libero/libero/bddl_files/libero_goal/*.bddl) and the benchmark's task
# order; the test compares them with what latent.resolve_group finds at run time.
EXPECTED = {
    "bowl": [("stove", 1, [["on", "akita_black_bowl_1", "flat_stove_1_cook_region"]]),
             ("cabinet", 4, [["on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"]]),
             ("plate", 8, [["on", "akita_black_bowl_1", "plate_1"]])],
    "switch": [("stove", 7, [["turnon", "flat_stove_1"]]),
               ("drawer", 0, [["open", "wooden_cabinet_1_middle_region"]])],
    "wine": [("cabinet", 2, [["on", "wine_bottle_1", "wooden_cabinet_1_top_side"]]),
             ("rack", 9, [["on", "wine_bottle_1", "wine_rack_1_top_region"]])],
}


def raw_predicates(bddl) -> list[list[str]]:
    """Independent of LIBERO's parser: the atoms inside (:goal (And ...)), lower-cased."""
    text = L.raw_goal_text(bddl)
    inner = re.fullmatch(r"\(And (.*)\)", text, flags=re.I).group(1)
    return [a.lower().split() for a in re.findall(r"\(([^()]*)\)", inner)]


@pytest.mark.parametrize("group", sorted(EXPECTED))
def test_groups_resolve_from_benchmark_and_bddl(group):
    g = L.resolve_group(group)
    assert g["suite"] == "libero_goal" and g["n"] == len(EXPECTED[group])
    assert g["scene_task_id"] == EXPECTED[group][0][1]
    for c, (key, tid, goal) in zip(g["candidates"], EXPECTED[group]):
        assert (c["key"], c["task_id"], c["goal"]) == (key, tid, goal)
        assert c["goal"] == raw_predicates(c["bddl"])
        assert pathlib.Path(c["bddl"]).name == c["task_name"] + ".bddl"


def test_libero_goal_tasks_share_one_scene():
    """The 10 LIBERO-Goal bddl files are identical apart from :language, :obj_of_interest and :goal."""
    from libero.libero import benchmark

    b = benchmark.get_benchmark_dict()["libero_goal"]()
    bodies = set()
    for i in range(b.n_tasks):
        text = L.bddl_path(b.get_task(i)).read_text()
        text = re.sub(r"\(:language[^\n]*\n", "", text)
        text = re.sub(r"\(:obj_of_interest.*?\n  \)\n", "", text, flags=re.S)
        text = text[: text.index("(:goal")]
        bodies.add(text)
    assert len(bodies) == 1


def test_hidden_assignment_rules():
    keys = ["a", "b", "c"]
    assert [L.hidden_index("mod", i, 3, keys) for i in range(6)] == [0, 1, 2, 0, 1, 2]
    assert [L.hidden_index("mod+1", i, 3, keys) for i in range(3)] == [1, 2, 0]
    assert L.hidden_index("fixed:c", 5, 3, keys) == 2
    with pytest.raises(ValueError):
        L.hidden_index("random", 0, 3, keys)


def _judge_run(judge, instruction, holds_from, n_steps=30, init_state=0, rule="mod"):
    """Fake env whose candidate goals hold from the given policy steps; returns (end step, success, reason, record)."""
    g = L.resolve_group("bowl")
    preds = {tuple(c["goal"][0]): holds_from.get(c["key"]) for c in g["candidates"]}
    env = H.FakeEnv(predicates={k: v for k, v in preds.items() if v is not None})
    j = L.L1Judge(g, instruction, judge, rule)
    j.begin(init_state)
    env.set_init_state(np.zeros(3))
    j.at_start(env)
    for s in range(n_steps):
        env.step([0.1, 0, 0, 0, 0, 0, 1])
        done, ok, why = j.check(env, s, False)
        if done:
            return s, ok, why, j.finish(env)
    return None, False, None, j.finish(env)


def test_l1_judge_rules():
    # instructed: only the instructed goal ends the attempt; the other goals' first steps are recorded on the way
    s, ok, why, r = _judge_run("instructed", "plate", {"stove": 3, "plate": 9})
    assert (s, ok, why, r["selected"]) == (9, True, "success", "plate")
    assert r["goal_first_step"] == {"stove": 3, "cabinet": None, "plate": 9}
    assert r["goal_at_start"] == {"stove": False, "cabinet": False, "plate": False}
    s, ok, why, r = _judge_run("instructed", "cabinet", {"stove": 3})
    assert (s, ok, r["outcome"], r["goal_first_step"]["stove"]) == (None, False, "none", 3)
    # any (empty instruction): the first goal that holds ends it and is the selection
    s, ok, why, r = _judge_run("auto", "empty", {"cabinet": 5, "plate": 8})
    assert (s, ok, r["selected"], r["outcome"]) == (5, True, "cabinet", "success")
    s, ok, why, r = _judge_run("any", "empty", {})
    assert (s, ok, r["selected"], r["outcome"]) == (None, False, None, "none")
    # hidden: init state 2 hides candidate 2 % 3 = plate; reaching another goal ends the attempt as a wrong goal
    s, ok, why, r = _judge_run("hidden", "empty", {"cabinet": 5}, init_state=2)
    assert (s, ok, why, r["hidden"], r["selected"]) == (5, False, "wrong_goal", "plate", "cabinet")
    # two goals first holding at the same step: the first in candidate order is the selection, the tie is recorded
    s, ok, why, r = _judge_run("hidden", "empty", {"plate": 4, "stove": 4}, init_state=5)
    assert (s, ok, r["hidden"], r["selected"], r["selected_tie"]) == (4, False, "plate", "stove", ["stove", "plate"])
    assert L.L1Judge(L.resolve_group("bowl"), "empty").prompt == ""
    assert L.L1Judge(L.resolve_group("bowl"), "cabinet").prompt == "put the bowl on top of the cabinet"
    with pytest.raises(ValueError):
        L.L1Judge(L.resolve_group("bowl"), "empty", "instructed")


@pytest.mark.parametrize("group", sorted(EXPECTED))
def test_goals_on_the_group_scene(group):
    """Real LIBERO env of the group's scene (physics only): every candidate goal can be evaluated there and none holds
    after the settle steps of any of the 50 init states."""
    from libero.libero import benchmark

    g = L.resolve_group(group)
    b = benchmark.get_benchmark_dict()["libero_goal"]()
    env = H.cpu_env_factory()(b.get_task(g["scene_task_id"]), 256, 7)
    inits = b.get_task_init_states(g["scene_task_id"])
    assert len(inits) == 50
    held = []
    for i, s in enumerate(inits):
        env.reset()
        env.set_init_state(s)
        for _ in range(10):
            env.step([0.0] * 6 + [-1.0])
        held += [(i, c["key"]) for c in g["candidates"] if L.goal_holds(env, c["goal"])]
    env.close()
    assert held == []


def test_switch_goals_respond_to_the_joints():
    """turnon flat_stove_1 and open wooden_cabinet_1_middle_region hold once the stove button / middle drawer joints
    are moved into LIBERO's turn-on / open ranges."""
    from libero.libero import benchmark

    g = L.resolve_group("switch")
    b = benchmark.get_benchmark_dict()["libero_goal"]()
    env = H.cpu_env_factory()(b.get_task(g["scene_task_id"]), 256, 7)
    env.reset()
    env.set_init_state(b.get_task_init_states(g["scene_task_id"])[0])
    goals = {c["key"]: c["goal"] for c in g["candidates"]}
    sim = env.env.sim
    assert not L.goal_holds(env, goals["stove"]) and not L.goal_holds(env, goals["drawer"])
    sim.data.set_joint_qpos("flat_stove_1_button", 1.0)
    sim.forward()
    assert L.goal_holds(env, goals["stove"]) and not L.goal_holds(env, goals["drawer"])
    sim.data.set_joint_qpos("wooden_cabinet_1_middle_level", -0.15)
    sim.forward()
    assert L.goal_holds(env, goals["drawer"])
    env.close()


# ----------------------------------------------------------------------------------------------------------------------
# L2

def test_rz_times_rz_minus_is_identity():
    for th in [0, 1e-3, 15, 30, 45, 60, 90, 135, 180, -45, 123.456]:
        np.testing.assert_allclose(L.rot_z(th) @ L.rot_z(-th), np.eye(3), atol=1e-15, rtol=0)
        np.testing.assert_allclose(L.rot_z(-th) @ L.rot_z(th), np.eye(3), atol=1e-15, rtol=0)
    np.testing.assert_allclose(L.rot_z(90) @ [1.0, 0, 0], [0, 1.0, 0], atol=1e-15)
    v = np.array([0.3, -0.7, 0.2])
    for th in [15, 45, 90]:
        w = L.rot_z(th) @ v
        assert abs(np.linalg.norm(w) - np.linalg.norm(v)) < 1e-15 and w[2] == v[2]


def test_scene_theta_sign_rule():
    assert [L.scene_theta(45, i) for i in range(4)] == [45.0, -45.0, 45.0, -45.0]


class _StepEnv:
    def __init__(self):
        self.got = []

    def step(self, a):
        self.got.append(a)
        return None, 0.0, False, {}


def test_rotated_env_step_and_compensation():
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1, 1, size=(500, 7)).astype(np.float32)  # policy chunks are float32
    for th in [15, 45, 90]:
        for i in (0, 1):
            env = _StepEnv()
            w = L.RotatedActions(env, th, compensate=False)
            w.begin(i)
            for a in acts:
                env.step(a.tolist())
            got = np.asarray(env.got)
            R = L.rot_z(th if i % 2 == 0 else -th)
            np.testing.assert_allclose(got[:, :3], acts[:, :3].astype(np.float64) @ R.T, atol=1e-15)
            np.testing.assert_array_equal(got[:, 3:], acts[:, 3:])
            # compensated expert: policy side R_z(-theta), env side R_z(theta) -> the executed action is the policy's
            env = _StepEnv()
            w = L.RotatedActions(env, th, compensate=True)
            w.begin(i)
            for a in acts:
                env.step(np.asarray(w.compensate(a)).tolist())
            got = np.asarray(env.got)
            np.testing.assert_allclose(got, acts.astype(np.float64), atol=1e-6, rtol=0)
            assert np.max(np.abs(got - acts)) < 1e-15


def test_theta_zero_passes_actions_untouched():
    env = _StepEnv()
    w = L.RotatedActions(env, 0.0, compensate=True)
    for i in (0, 1):
        w.begin(i)
        a = [0.1, -0.2, 0.3, 0.0, 0.0, 0.0, -1.0]
        assert w.compensate(a) is a
        env.step(a)
        assert env.got[-1] is a
