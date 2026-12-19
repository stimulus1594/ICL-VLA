"""Evaluation only. All privileged scene information stays here, outside the policy."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import plan
import simulator
from libero_icl import common
from protocol import ROOT, array_hash, require


def task_parts(key):
    require(key in plan.HELD + plan.SEEN, "not a frozen evaluation task")
    return "libero_" + key[:-2], int(key[-2:])


@lru_cache(maxsize=12)
def task_data(key, *, grounding_train=False):
    import torch

    if grounding_train:
        require(key in ("object00", "object01"), "outside grounding training fixtures")
        suite, index = "libero_object", int(key[-2:])
    else:
        suite, index = task_parts(key)
    task = simulator.bench(suite).get_task(index)
    path = (
        ROOT
        / "cf_official/code_official/third_party/libero/libero/libero/init_files"
        / task.problem_folder
        / task.init_states_file
    )
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float32")),
            type(np.dtype("float64")),
        ]
    ):
        init = torch.load(path, weights_only=True, map_location="cpu")
    require(len(init) >= 50 and np.isfinite(np.asarray(init)).all(), "bad initial states")
    return task, init


def rotate(cmd, angle):
    # The plan already contains SIGNED angles. No parity-dependent sign flip.
    require(angle in (0, 18, -18, 42, -42), "unplanned angle")
    a = np.array(cmd, dtype=np.float64, copy=True)
    x, y = a[:2]
    c = np.cos(np.deg2rad(angle))
    s = np.sin(np.deg2rad(angle))
    a[:2] = c * x - s * y, s * x + c * y
    return a.tolist()


class Grasp:
    """Only for the four one-object placement tasks. Independent contact scoring."""

    def __init__(self, env):
        inner = env.env
        goals = inner.parsed_problem["goal_state"]
        obj = [g[1] for g in goals if g[0].lower() in ("on", "in") and g[1] in inner.objects_dict]
        require(len(obj) == 1, "expected one moved object")
        self.env = inner
        self.name = obj[0]
        self.verb = next(g[0].lower() for g in goals if g[1] == self.name)
        self.gripper = inner.robots[0].gripper
        self.initial = self.position()

    def position(self):
        return self.env.sim.data.body_xpos[self.env.obj_body_id[self.name]].copy()

    def held(self):
        return bool(self.env._check_grasp(self.gripper, self.env.objects_dict[self.name]))

    def elevated(self):
        return bool(self.held() and self.position()[2] - self.initial[2] > 0.02)


@contextmanager
def scene(case, *, render=True, prefix=None, index_fixture=False, initial_edit=None, grounding_train=False):
    task, states = task_data(case["task"], grounding_train=grounding_train)
    np.random.seed(case["reset_seed"])
    if render:
        env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
    else:
        from pathlib import Path

        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv

        spec = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = ControlEnv(bddl_file_name=str(spec), use_camera_obs=False, has_offscreen_renderer=False)
        env.seed(7)
    try:
        np.random.seed(case["reset_seed"])
        env.reset()
        initial = states[case["init"]].copy()
        if initial_edit is not None:
            require(prefix is None, "cannot combine placement and layout fixtures")
            initial = initial_edit(env, initial)
        obs = env.set_init_state(initial)
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            require(not done, "scene already completed")
        judge = Grasp(env) if case["task"] in plan.HELD or index_fixture else None
        if prefix is not None:
            require(judge is not None and not judge.held(), "invalid precondition")
            obs = env.set_init_state(prefix.copy())
            require(judge.elevated() and not env.check_success(), "invalid restored grasp")
        yield env, obs, judge
    finally:
        env.close()


@lru_cache(maxsize=4)
def prefix_for(task, init, reset_seed):
    """Generate one legal *test fixture*, never a policy success or a demo input.

    A deterministic simulator-side grasp produces the start for requested place.
    Never apply these controls in AUTO, the scored window or retry episodes.
    """
    case = {"task": task, "init": init, "reset_seed": reset_seed}
    offsets = (
        [
            (0, 0.045, 0.008),
            (0, -0.045, 0.008),
            (0, 0.055, 0),
            (0, -0.055, 0),
            (0, 0.038, 0.018),
            (0, -0.038, 0.018),
        ]
        if task.startswith("spatial")
        else [(0, 0, 0.01), (0, 0, 0.025), (0, 0, -0.005), (0, 0.008, 0.015), (0, -0.008, 0.015)]
    )
    # Only for the new development controls. Do not change held task fixtures.
    if task == "object04":
        offsets = [(0, 0, 0.07), (0, 0, 0.06), (0, 0, 0.05)] + offsets
    if task in ("spatial04", "spatial06"):
        offsets += [
            (x, sign * y, z)
            for x, y, z in (
                (-0.045, 0.027, 0.002),
                (-0.054, 0.015, 0.002),
                (-0.035, 0.034, 0.003),
                (-0.04, 0.04, -0.02),
            )
            for sign in (1, -1)
        ]
    for dx, dy, dz in offsets:
        with scene(case, render=False, index_fixture=True) as (env, o, judge):
            p = judge.initial
            for off, grip, count in [
                ((0, 0, 0.17), -1, 44),
                ((dx, dy, dz), -1, 40),
                ((dx, dy, dz), 1, 13),
                ((dx, dy, dz + 0.1), 1, 27),
            ]:
                for _ in range(count):
                    dp = np.clip((p + off - o["robot0_eef_pos"]) * 8, -0.6, 0.6)
                    o, _, ended, _ = env.step([*dp, 0.0, 0.0, 0.0, grip])
                    if ended:
                        break
                if ended:
                    break
            if not ended and judge.elevated() and not env.check_success():
                state = env.get_sim_state().copy()
                o = env.set_init_state(state.copy())
                if judge.elevated() and not env.check_success():
                    return state
    return None


def initial_digest(env, obs):
    top, wrist = common.obs_to_images(obs)
    state = common.obs_to_state(obs)
    return array_hash(env.get_sim_state(), state), array_hash(top, wrist, state)
