"""Extension evaluation entry (GOAL_EXT.md sections 4, 5): the main task's official_eval ($EXT/core at official_m1,
read-only import) with a policy that adds request fields through OfficialPolicy's extension point (request_fn):

  python -m ext_eval --condition <name> [--retarget | --no_prompt | --demo_off | --demo_episode k | --arrays_identity]
      <arguments of official_eval: --perturb ... --render ... --port ... --run ... --suite ... --task_ids ... ...>

  --retarget         at the first inference of every trial (after the 10 settle steps) d_T / d_P = the settled xy of
                     the target / place object now minus their settled xy in the demo's own scene
                     (relayout/outputs/retarget/demo_sources.json), and the A8 demo's full state and action sequences
                     (LeRobot physical-intelligence/libero, the rows the server reads) are rewritten with
                     relayout.retarget.retarget_arrays (relayout_code at f7a82b9) and sent as demo_arrays with every
                     request of the trial; d_T, d_P and the arrays' sha1 go into the trial record ("retrieval").
  --arrays_identity  the same field with the dataset's arrays unchanged (equivalence check).
  --no_prompt        prompt "" (demo as usual).
  --demo_off         demo_off: every demo mask False on the server (instruction given).
  --demo_episode k   demo_parts: all three parts from the task's k-th LeRobot episode in episode order (k = 2, 3).
The policy is attached to the env (relayout's attach_env) by wrapping libero_icl.common.make_env after
layout_eval's wrapper, and a new trial starts at every set_init_state. task_XX.json additionally names the condition,
its flags and the git version of $EXT (args.condition, args.ext_flags, args.ext_version).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np

EXT = pathlib.Path(__file__).resolve().parents[1]
CO = EXT.parent
LEROBOT = CO / ".cache" / "lerobot" / "physical-intelligence" / "libero"
SOURCES = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout/outputs/retarget/demo_sources.json")
PARTS = ("images", "states", "actions")


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                           text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def lerobot_arrays(episode: int) -> tuple[np.ndarray, np.ndarray]:
    """state (T, 8) and actions (T, 7) of a LeRobot episode, float32, from the parquet file the server's dataset reads."""
    import pyarrow.parquet as pq

    info = json.loads((LEROBOT / "meta" / "info.json").read_text())
    path = LEROBOT / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    tab = pq.read_table(path, columns=["state", "actions", "frame_index"])
    fi = np.asarray(tab.column("frame_index").to_pylist())
    assert np.array_equal(fi, np.arange(len(fi))), f"episode {episode}: frames not in order"
    st = np.asarray(tab.column("state").to_pylist(), dtype=np.float32)
    ac = np.asarray(tab.column("actions").to_pylist(), dtype=np.float32)
    return st, ac


def arrays_sha1(states: np.ndarray, actions: np.ndarray) -> str:
    """Same digest as serve_ext.arrays_sha1 (float32 arrays)."""
    h = hashlib.sha1()
    for a in (np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)):
        a = np.ascontiguousarray(a)
        h.update(f"{a.shape}:{a.dtype}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def make_ext_policy_class():
    from official_client import OfficialPolicy, TASK_KEYS, default_request

    class ExtPolicy(OfficialPolicy):
        def __init__(self, port, host="127.0.0.1", run=None, *, mode: str = "plain", demo_episode: int | None = None,
                     client=None):
            super().__init__(port, host, demo_parts="task", run=run, request_fn=self._request, client=client)
            self.mode, self.demo_episode = mode, demo_episode
            self.env = None
            self.fresh = True
            self.pending: dict = {}
            self.arrays = None
            self.retarget_sources = json.loads(SOURCES.read_text()) if mode == "retarget" else None  # demo_sources.json

        # -- relayout RetargetPolicy's hooks
        def attach_env(self, env) -> None:
            self.env = env

        def new_trial(self) -> None:
            self.fresh = True
            self.pending = {}
            if self.mode == "retarget":
                self.arrays = None

        def set_task(self, suite: str, task_id: int) -> None:
            super().set_task(suite, task_id)
            own = self.meta.first_episode(self.task_index)
            d = self.demo_info
            d["ext_mode"] = self.mode
            if self.mode == "demo_episode":
                ep = self.meta.episodes[self.task_index][self.demo_episode - 1]
                self.demo_parts = dict.fromkeys(PARTS, ep)
                d["demo_parts"] = dict(self.demo_parts)
                d["expected_part_episodes"] = dict(self.demo_parts)
                d["demo_episode_rank"] = self.demo_episode
            if self.mode in ("retarget", "arrays_identity"):
                self.base_states, self.base_actions = lerobot_arrays(own)
                d["arrays_base"] = {"episode": own, "source": "LeRobot physical-intelligence/libero parquet",
                                    "length": int(len(self.base_states)),
                                    "sha1": arrays_sha1(self.base_states, self.base_actions)}
                if self.mode == "arrays_identity":
                    self.arrays = (self.base_states, self.base_actions)
            if self.mode == "retarget":
                from relayout.retarget import SPEC

                key = TASK_KEYS[(suite, task_id)]
                src = self.retarget_sources[key]
                assert src["lerobot_episode"] == own, (src["lerobot_episode"], own)
                self.key, self.spec = key, SPEC[key]
                d["retarget"] = {"target": self.spec[0], "place": self.spec[1], "hdf5_demo": src["hdf5_demo"],
                                 "demo_settled_xy": {n: src["settled_xy"][n] for n in self.spec}}

        def _retarget(self) -> dict:
            from relayout.retarget import retarget_arrays

            e = self.env.env
            tgt, plc = self.spec
            now = {n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]][:2]) for n in (tgt, plc)}
            demo = {n: np.asarray(self.retarget_sources[self.key]["settled_xy"][n]) for n in (tgt, plc)}
            d_t, d_p = now[tgt] - demo[tgt], now[plc] - demo[plc]
            # relayout's RetargetPolicy passes float64 arrays; the float32 dataset values are widened exactly
            s2, a2 = retarget_arrays(self.base_states.astype(np.float64), self.base_actions.astype(np.float64), d_t, d_p)
            self.arrays = (s2, a2)
            return {"d_target_xy": [round(float(x), 5) for x in d_t], "d_place_xy": [round(float(x), 5) for x in d_p],
                    "target_xy_now": [round(float(x), 5) for x in now[tgt]],
                    "place_xy_now": [round(float(x), 5) for x in now[plc]]}

        def _request(self, policy, image, wrist, state, language) -> dict:
            req = default_request(policy, image, wrist, state, language)
            if self.fresh:
                if self.mode == "retarget":
                    self.pending = self._retarget()
                if self.arrays is not None:
                    self.pending["arrays_sha1"] = arrays_sha1(*self.arrays)
                self.fresh = False
            if self.mode == "no_prompt":
                req["prompt"] = ""
            elif self.mode == "demo_off":
                req["demo_off"] = True
            if self.arrays is not None:
                req["demo_arrays"] = {"states": np.asarray(self.arrays[0], dtype=np.float32),
                                      "actions": np.asarray(self.arrays[1], dtype=np.float32)}
            return req

        def infer(self, image, wrist, state, language):
            actions, _ = super().infer(image, wrist, state, language)
            info, self.pending = self.pending, {}
            return actions, info

        def check_source(self, src) -> None:
            if self.mode not in ("retarget", "arrays_identity"):
                if self.mode == "demo_off" and not (src or {}).get("demo_off"):
                    raise RuntimeError(f"server did not mask the demo: {src}")
                return super().check_source(src)
            own = self.demo_info["lerobot_episode"]
            want = {"images": own, "states": "arrays", "actions": "arrays", "arrays_episode": own,
                    "arrays_sha1": arrays_sha1(*self.arrays)}
            got = {k: (src or {}).get(k) for k in want}
            if got != want:
                raise RuntimeError(f"server demo source {got}, expected {want}")
            self.demo_info["part_episodes"] = {"images": own, "states": "arrays", "actions": "arrays"}

    return ExtPolicy


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="ext_eval", add_help=False)
    p.add_argument("--condition", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--retarget", action="store_true")
    g.add_argument("--arrays_identity", action="store_true")
    g.add_argument("--no_prompt", action="store_true")
    g.add_argument("--demo_off", action="store_true")
    g.add_argument("--demo_episode", type=int, choices=[2, 3])
    known, rest = p.parse_known_args(argv)
    mode = ("retarget" if known.retarget else "arrays_identity" if known.arrays_identity else
            "no_prompt" if known.no_prompt else "demo_off" if known.demo_off else
            "demo_episode" if known.demo_episode else "plain")
    if "--demo_parts" in rest:
        raise SystemExit("ext_eval sets the demo itself; do not pass --demo_parts")

    def make_policy(k, args):
        from libero_icl import common

        ExtPolicy = make_ext_policy_class()
        pol = ExtPolicy(k.port, k.host, run=k.run, mode=mode, demo_episode=known.demo_episode)
        layout_make_env = common.make_env  # layout_eval's wrapper (installed by official_eval.main)

        def make_env(task, *a, **kw):
            env = layout_make_env(task, *a, **kw)
            pol.attach_env(env)
            set_init = env.set_init_state  # layout_eval's LayoutRecorder.set_init_state

            def set_init_state(init_state):
                pol.new_trial()
                return set_init(init_state)

            env.set_init_state = set_init_state
            return env

        common.make_env = make_env
        args.condition = known.condition
        args.ext_flags = {"mode": mode, "demo_episode": known.demo_episode}
        args.ext_version = git_describe(EXT)
        args.ext_core_version = git_describe(EXT / "core")
        args.relayout_code_version = git_describe(EXT / "relayout_code") if mode == "retarget" else None
        return pol

    import official_eval

    official_eval.main(rest, make_policy=make_policy)


if __name__ == "__main__":
    main()
