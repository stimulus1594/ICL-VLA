"""Test helpers (CPU, no rendering, no model): a stochastic stand-in policy with ContextFlowPolicy's random-number
handling, a pure-Python fake env, LIBERO envs without cameras, fake camera images."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np


class NoisePolicy:
    """Like ContextFlowPolicy: jax.random.key(seed) in _rng, split at every query. The 10 x 7 chunk depends on the
    state and the noise: translation towards a fixed point plus noise, gripper open / close by the noise's sign."""

    def __init__(self, seed: int = 7, target=(0.0, 0.1, 1.0), gain: float = 0.6, noise: float = 0.4):
        import jax

        self._rng = jax.random.key(seed)
        self.target, self.gain, self.noise = np.asarray(target), gain, noise
        self.histories: list[list] = []
        self.prompts: list[str] = []

    def infer(self, image, wrist, state, prompt):
        import jax

        self._rng, rng = jax.random.split(self._rng)
        z = np.asarray(jax.random.normal(rng, (10, 7)), dtype=np.float32)
        a = np.zeros((10, 7), dtype=np.float32)
        a[:, :3] = np.tanh(self.gain * (self.target - state[:3]) * 10)[None] * 0.5 + self.noise * z[:, :3]
        a[:, 3:6] = 0.05 * z[:, 3:6]
        a[:, 6] = np.where(z[:, 6] > 0.3, 1.0, -1.0)
        self.prompts.append(prompt)
        return a, {}


class HistoryPolicy(NoisePolicy):
    """NoisePolicy that records what set_history gave it before every attempt."""

    def set_history(self, records):
        self.histories.append([(r["attempt"], r.get("branch")) for r in records])


def fake_images(obs, size: int = 224):
    """Deterministic stand-in for common.obs_to_images (CPU envs have no cameras): a gradient plus the eef position."""
    p = np.asarray(obs["robot0_eef_pos"], dtype=float)
    base = (np.arange(size * size * 3).reshape(size, size, 3) % 251).astype(np.int64)
    img = ((base + int(abs(p[0]) * 1000)) % 256).astype(np.uint8)
    wrist = ((base * 3 + int(abs(p[1]) * 1000)) % 256).astype(np.uint8)
    return img, wrist


def args_for(suite: str, num_trials: int, **kw) -> argparse.Namespace:
    d = dict(policy="contextflow", config="test", checkpoint="none", suite=suite, task_ids="0", exclude="",
             num_trials=num_trials, init_offset=0, replan_steps=5, seed=7, buffer="task", buffer_task_ids=None,
             buffer_eps=20, retrieval="knn", interp="default", num_retrieved=None, demo="task", demo_images="task",
             demo_state="task", demo_actions="task", no_prompt=0, norm="config", out_dir="x", video=0,
             save_retrieval=0, shard="0/1", reclaim_hours=6.0)
    d.update(kw)
    return argparse.Namespace(**d)


def cpu_env_factory(log: list | None = None):
    """common.make_env without cameras / offscreen renderer (the physics is the same). With log: every reset starts a
    new list in log and every env.step appends the action it got (as floats)."""
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    def make_env(task, resolution=256, seed=0):
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=False, use_camera_obs=False)
        env.seed(seed)
        if log is not None:
            orig_step, orig_reset = env.step, env.reset

            def step(a):
                log[-1].append([float(v) for v in a])
                return orig_step(a)

            def reset():
                log.append([])
                return orig_reset()

            env.step, env.reset = step, reset
        return env

    return make_env


# ----------------------------------------------------------------------------------------------------------------------
# pure-Python env with the attributes the runner touches

class _State:
    def __init__(self, v):
        self.v = np.asarray(v, dtype=np.float64)

    def flatten(self):
        return self.v.copy()


class _Model:
    def __init__(self):
        self.body_pos = np.zeros((4, 3))
        self.body_quat = np.tile([1.0, 0, 0, 0], (4, 1))
        self._model = type("M", (), {"tex_colorspace": np.array([1, 1, 1])})()

    def get_xml(self):
        return "<mujoco model='fake'/>"


class _Sim:
    def __init__(self, owner):
        self.owner, self.model = owner, _Model()

    def get_state(self):
        o = self.owner
        return _State(np.concatenate([[o.t], o.pos, [o.grip]]))


class _Inner:
    def __init__(self, owner, predicates):
        self.owner, self.sim, self.predicates = owner, _Sim(owner), predicates

    def _eval_predicate(self, p):
        """predicates: tuple(p) -> step from which it holds (policy steps counted by the owner)."""
        k = self.predicates.get(tuple(p))
        return k is not None and self.owner.policy_steps > k


class FakeEnv:
    """reset / set_init_state / step / close. The end effector moves by 0.01 * action[:3]; `done` when it is more than
    `goal_dist` from where the init state put it (along x: positive x actions help). Placement noise: reset draws from
    the global numpy generator (like LIBERO) and shifts body_pos, which set_init_state does not restore."""

    def __init__(self, goal_dist: float = 0.2, predicates: dict | None = None):
        self.goal_dist = goal_dist
        self.env = _Inner(self, predicates or {})
        self.t, self.pos, self.grip, self.start = 0, np.zeros(3), -1.0, np.zeros(3)
        self.policy_steps, self.steps_log = 0, [[]]
        self.resets = 0

    def seed(self, s):
        np.random.seed(s)

    def reset(self):
        self.resets += 1
        self.env.sim.model.body_pos[1, :2] = np.random.uniform(-0.01, 0.01, size=2)
        self.steps_log.append([])
        return self._obs()

    def set_init_state(self, s):
        s = np.asarray(s, dtype=float)
        self.t, self.pos, self.grip, self.policy_steps = 0, s[:3].copy(), -1.0, 0
        self.start = self.pos.copy()
        return self._obs()

    def _obs(self):
        return {"robot0_eef_pos": self.pos.copy(), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([0.04, -0.04])}

    def step(self, a):
        a = np.asarray(a, dtype=float)
        self.steps_log[-1].append(a.tolist())
        self.t += 1
        if not (np.all(a[:6] == 0) and a[6] == -1.0):
            self.policy_steps += 1
        self.pos = self.pos + 0.01 * np.clip(a[:3], -1, 1)
        self.grip = a[6]
        done = bool(self.pos[0] - self.start[0] > self.goal_dist)
        return self._obs(), 0.0, done, {}

    def close(self):
        pass


class FakeTask:
    def __init__(self, language="do the thing", name="fake_task"):
        self.language, self.name = language, name


class FakeSuite:
    def __init__(self, n_init: int = 6):
        self.inits = [np.array([0.0, 0.01 * i, 1.0]) for i in range(n_init)]

    def get_task(self, i):
        return FakeTask()

    def get_task_init_states(self, i):
        return self.inits
