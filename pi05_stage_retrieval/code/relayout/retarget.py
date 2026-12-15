"""R7: oracle re-targeting of the test demonstration (a causal test of replay).

If a ContextFlow-style policy executes the demonstrated trajectory, then translating the demonstration's end-effector
path to where the objects are now should bring back its unperturbed success. The policy gets the same demonstration
(images untouched), with its states and actions rewritten the way relayout.gen rewrites a source: offset o(t) from 0 to
the target's displacement d_T over the approach, d_T through grasp and lift, d_T -> d_P during transport, d_P after the
release; states: EE position + o(t); actions: position part + (o(t+1) - o(t)) / G. The displacements are read from the
simulator (oracle perception): the target's place now minus its place in the demonstration's own scene.

The demonstration's scene: the test demonstrations are LeRobot episodes (A8: S1 1278, S2 1280, O1 814, O2 821) without
simulator states; `sources` finds the original LIBERO HDF5 demonstration each of them was regenerated from (replaying
every demonstration of the task with the regenerate.py protocol and matching the proprioceptive state sequence) and
records where every object settled.

  python -m relayout.retarget sources --out $RL/outputs/retarget/demo_sources.json
  eval: python -m layout_eval --perturb shift10 --policy retarget --config cf_a2 --checkpoint ... (eval_libero)
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
# target object, place object, objects moved together with the target (layout_test's spec)
SPEC = {"S1": ("akita_black_bowl_1", "plate_1"), "S2": ("akita_black_bowl_1", "plate_1"),
        "O1": ("milk_1", "basket_1"), "O2": ("tomato_sauce_1", "basket_1")}
SOURCES = "/high_perf_store3/users/fuhu/zero-wam/relayout/outputs/retarget/demo_sources.json"


def find_sources(out: str) -> dict:
    from contextflow import data as _data
    from contextflow.policy import TaskInfo
    from relayout import gen

    gen._patch_render()
    info = TaskInfo()
    res = {}
    for key, (suite, tid) in HELD.items():
        ep_idx = info.demo_episode(suite, tid, "task")
        ep = _data.find_episode(info.data_dir, ep_idx)
        target_state = np.asarray(ep.load("state"), dtype=np.float64)
        spec = {"suite": suite, "suite_task_id": tid}
        task, env = gen.make_env(spec)
        best = None
        for src in gen.load_sources(task):
            if abs(len(src["actions"]) - len(target_state)) > 2:
                continue
            r = gen.run(env, src)
            S = r["P"][:-1]
            n = min(len(S), len(target_state))
            err = float(np.abs(S[:n] - target_state[:n, :3]).mean())
            if best is None or err < best[0]:
                ph = gen.phases(src["actions"], r["P"])
                best = (err, src["key"], len(src["actions"]), {k: v.tolist() for k, v in r["settled_xy"].items()},
                        r["success"], ph)
        env.close()
        err, k, n, settled, ok, ph = best
        res[key] = {"suite": suite, "task_id": tid, "lerobot_episode": ep_idx, "lerobot_length": int(len(target_state)),
                    "hdf5_demo": k, "hdf5_length": n, "mean_abs_eef_error_m": err, "replay_success": ok,
                    "settled_xy": settled, "phases": ph}
        print(key, res[key]["hdf5_demo"], f"err {err:.2e}", "len", n, len(target_state), flush=True)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    return res


def retarget_arrays(state: np.ndarray, actions: np.ndarray, d_t, d_p) -> tuple[np.ndarray, np.ndarray]:
    """Translate a demonstration (full length, env units) with the objects: see the module docstring."""
    from relayout import gen

    P = np.concatenate([state[:, :3], state[-1:, :3]], 0)  # EE position before each action (+ one more)
    ph = gen.phases(actions, P)
    o = gen.offset_schedule(len(actions), ph, np.asarray(d_t, float), np.asarray(d_p, float))
    s2, a2 = state.copy(), actions.copy()
    s2[:, :3] += o[: len(state)]
    a2[:, :3] = np.clip(a2[:, :3] + (o[1:len(actions) + 1] - o[:len(actions)]) / gen.G_STEADY, -1.0, 1.0)
    return s2.astype(np.float32), a2.astype(np.float32)


class RetargetPolicy:
    """ContextFlowPolicy whose demonstration is re-targeted at the first inference of every trial."""

    def __init__(self, config_name: str, checkpoint_dir: str, *, no_prompt: bool = False, seed: int = 0):
        from contextflow.policy import ContextFlowPolicy

        self.inner = ContextFlowPolicy(config_name, checkpoint_dir, demo="task", no_prompt=no_prompt, seed=seed)
        self.sources = json.loads(pathlib.Path(SOURCES).read_text())
        self.env = None
        self.key = None
        self.demo_info = None
        self.fresh = True
        self.trials = []

    def attach_env(self, env) -> None:
        self.env = env

    def set_task(self, suite: str, suite_task_id: int) -> None:
        from contextflow import data as _data

        self.key = next(k for k, v in HELD.items() if v == (suite, suite_task_id))
        self.inner.set_task(suite, suite_task_id)  # also sets the untouched cache (used if nothing moved)
        ep = _data.find_episode(self.inner.tasks.data_dir, self.sources[self.key]["lerobot_episode"])
        self.ep = ep
        self.state = np.asarray(ep.load("state"), dtype=np.float64)
        self.actions = np.asarray(ep.load("actions"), dtype=np.float64)[:, :7]
        self.demo_info = {**self.inner.demo_info, "retarget": True, "hdf5_demo": self.sources[self.key]["hdf5_demo"]}

    def reset(self) -> None:
        self.fresh = True

    def _retarget(self) -> dict:
        import jax
        import jax.numpy as jnp

        from contextflow import data as _data
        from contextflow.model import CFObservation

        e = self.env.env
        tgt, plc = SPEC[self.key]
        now = {n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]][:2]) for n in (tgt, plc)}
        demo = {n: np.asarray(self.sources[self.key]["settled_xy"][n]) for n in (tgt, plc)}
        d_t, d_p = now[tgt] - demo[tgt], now[plc] - demo[plc]
        s2, a2 = retarget_arrays(self.state, self.actions, d_t, d_p)
        mc, ns = self.inner.mc, self.inner.norm_stats
        fi = _data.uniform_indices(len(s2), mc.demo_frames)
        si = _data.uniform_indices(len(s2), mc.demo_steps)
        d = {"demo_images": {cam: np.asarray(self.ep.load(f)[fi]) for cam, f in _data.CAMERA_FILES.items()},
             "demo_state": _data.quantile_normalize(s2[si].astype(np.float32), ns["state"]),
             "demo_actions": _data.quantile_normalize(a2[si].astype(np.float32), ns["actions"]),
             "demo_mask": np.bool_(True)}
        obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                       **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
        self.inner.cache = self.inner._demo_cache(obs)
        return {"d_target_xy": [round(float(x), 5) for x in d_t], "d_place_xy": [round(float(x), 5) for x in d_p]}

    def infer(self, image, wrist_image, state, prompt):
        info = {}
        if self.fresh:
            info = self._retarget()
            self.fresh = False
        actions, _ = self.inner.infer(image, wrist_image, state, prompt)
        return actions, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sources"])
    p.add_argument("--out", default=SOURCES)
    a = p.parse_args()
    find_sources(a.out)


if __name__ == "__main__":
    main()


class RetargetReplayPolicy:
    """Open-loop replay of the re-targeted demonstration (no model): checks the re-targeting itself."""

    def __init__(self, replan_steps: int = 5, horizon: int = 10):
        from relayout.replay_policy import ReplayPolicy

        self.inner = ReplayPolicy("open", horizon=horizon, replan_steps=replan_steps)
        self.sources = json.loads(pathlib.Path(SOURCES).read_text())
        self.env, self.fresh, self.demo_info = None, True, None

    def attach_env(self, env) -> None:
        self.env = env

    def set_task(self, suite: str, suite_task_id: int) -> None:
        self.key = next(k for k, v in HELD.items() if v == (suite, suite_task_id))
        self.inner.set_task(suite, suite_task_id)
        self.state0, self.actions0 = self.inner.states.copy(), self.inner.actions.copy()
        self.demo_info = {**self.inner.demo_info, "retarget": True, "hdf5_demo": self.sources[self.key]["hdf5_demo"]}

    def reset(self) -> None:
        self.inner.reset()
        self.fresh = True

    def infer(self, image, wrist_image, state, prompt):
        info = {}
        if self.fresh:
            e = self.env.env
            tgt, plc = SPEC[self.key]
            now = {n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]][:2]) for n in (tgt, plc)}
            demo = {n: np.asarray(self.sources[self.key]["settled_xy"][n]) for n in (tgt, plc)}
            d_t, d_p = now[tgt] - demo[tgt], now[plc] - demo[plc]
            s2, a2 = retarget_arrays(self.state0, self.actions0, d_t, d_p)
            self.inner.states, self.inner.actions = s2.astype(np.float64), a2.astype(np.float64)
            info = {"d_target_xy": [round(float(x), 5) for x in d_t], "d_place_xy": [round(float(x), 5) for x in d_p]}
            self.fresh = False
        chunk, i2 = self.inner.infer(image, wrist_image, state, prompt)
        return chunk, {**info, **i2}


class TrackPolicy:
    """Non-learned one-shot imitation by trajectory transfer (a test-time MimicGen / DOME-style baseline): the test
    demonstration's end-effector path translated with the objects (displacements from `locate`), followed in closed loop
    with relayout.gen's controller (feed-forward of the source action and the offset change, proportional correction of
    the tracking error at every inference). locate = 'oracle' reads the displacements from the simulator."""

    def __init__(self, locate: str = "oracle", replan_steps: int = 5, horizon: int = 10):
        from contextflow.policy import TaskInfo

        assert locate in ("oracle", "dino"), locate
        self.locate, self.replan_steps, self.horizon = locate, replan_steps, horizon
        self.tasks = TaskInfo()
        self.sources = json.loads(pathlib.Path(SOURCES).read_text())
        self.env, self.fresh, self.demo_info = None, True, None
        self.locator = None

    def attach_env(self, env) -> None:
        self.env = env

    def set_task(self, suite: str, suite_task_id: int) -> None:
        from contextflow import data as _data

        self.key = next(k for k, v in HELD.items() if v == (suite, suite_task_id))
        ep = _data.find_episode(self.tasks.data_dir, self.sources[self.key]["lerobot_episode"])
        self.ep = ep
        self.state0 = np.asarray(ep.load("state"), dtype=np.float64)
        self.actions0 = np.asarray(ep.load("actions"), dtype=np.float64)[:, :7]
        self.demo_info = {"mode": "task", "lerobot_episode": self.sources[self.key]["lerobot_episode"], "track": self.locate}
        if self.locate == "dino" and self.locator is None:
            from relayout.locate import DinoLocator

            self.locator = DinoLocator()
        if self.locator is not None:
            self.locator.set_demo(self.key, ep, self.state0, self.actions0, self.env)

    def reset(self) -> None:
        self.fresh = True
        self.t = 0

    def _displacements(self, image):
        tgt, plc = SPEC[self.key]
        if self.locate == "oracle":
            e = self.env.env
            now = {n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]][:2]) for n in (tgt, plc)}
            demo = {n: np.asarray(self.sources[self.key]["settled_xy"][n]) for n in (tgt, plc)}
            return now[tgt] - demo[tgt], now[plc] - demo[plc], {}
        d_t, d_p, extra = self.locator.displacements(image)
        e = self.env.env  # logging only: the oracle displacements, to measure the locator's error
        now = {n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]][:2]) for n in (tgt, plc)}
        demo = {n: np.asarray(self.sources[self.key]["settled_xy"][n]) for n in (tgt, plc)}
        extra["oracle_d_target_xy"] = [round(float(x), 5) for x in now[tgt] - demo[tgt]]
        extra["oracle_d_place_xy"] = [round(float(x), 5) for x in now[plc] - demo[plc]]
        return d_t, d_p, extra

    def infer(self, image, wrist_image, state, prompt):
        from relayout import gen

        info = {}
        if self.fresh:
            d_t, d_p, extra = self._displacements(image)
            P = np.concatenate([self.state0[:, :3], self.state0[-1:, :3]], 0)
            ph = gen.phases(self.actions0, P)
            self.o = gen.offset_schedule(len(self.actions0), ph, d_t, d_p)
            self.P = P
            info = {"d_target_xy": [round(float(x), 5) for x in d_t], "d_place_xy": [round(float(x), 5) for x in d_p], **extra}
            self.fresh = False
        T = len(self.actions0)
        chunk = np.zeros((self.horizon, 7))
        p = np.asarray(state, dtype=np.float64)[:3]
        for k in range(self.horizon):
            t = min(self.t + k, T - 1)
            a = self.actions0[t].copy() if self.t + k < T else np.r_[np.zeros(6), self.actions0[-1, 6]]
            if self.t + k < T:
                ff = (self.o[t + 1] - self.o[t]) / gen.G_STEADY
                # the error measured at the chunk start is corrected at every executed step of the chunk
                fb = gen.KAPPA * (self.P[self.t] + self.o[self.t] - p) / gen.G_STEADY if k < self.replan_steps else 0.0
                a[:3] = np.clip(a[:3] + ff + fb, -1.0, 1.0)
            chunk[k] = a
        self.t += self.replan_steps
        return chunk, info
