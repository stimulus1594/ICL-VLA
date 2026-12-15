"""Client policy for our evaluation loop (libero_icl.eval_libero.run_task) that queries an ici_vla policy server
(iv/server.py, iv/fake_server.py, iv/vla0_server.py) over the openpi websocket client (cf_official
code_official/packages/openpi-client, loaded by file path as pi0_check A does). Runs in env_client.sh.

Copied from $PA/lib/pc_client.py (pi0_check A 149cd9c, clone $IV/clones/pa) and changed for ici_vla (GOAL.md 4.3):
  - the request carries, besides observation/image, observation/wrist_image (uint8 224x224x3, rotated 180 degrees
    and resize_with_pad, libero_icl.common.obs_to_images = openpi's main.py), observation/state (8 values, float64)
    and prompt (the task's own language; --instruction is always "true" here), the cell (model, library, planner),
    the task (suite, task_id, LeRobot task_index), the episode number and the policy step of this query;
  - new_episode(init_state, env) is called by eval_main's make_env wrapper right after env.set_init_state of every
    trial: it starts a new episode number (the server then resets the subtask pointer, the cached demos and the last
    confidence) and, with the ground-truth planner, a new GtPlanner on this trial's simulator;
  - on_step(...) is called after every env.step: it counts the policy steps and updates the ground-truth planner,
    whose current subtask index goes with the next request (gt_subtask);
  - with send_raw_256 (VLA-0 check, GOAL.md 4.4) the request also carries observation/image_256 and
    observation/wrist_image_256: the rotated 256x256 renders before resize_with_pad (eval_main stores them);
  - infer returns the server's per-query record as the info that eval_libero writes into trials[i].retrieval.
IvPolicy has the interface of the policies in libero_icl.eval_libero: set_task(suite, task_id),
infer(image, wrist, state, language) -> (actions, info), and demo_info (written into task_XX.json as "demo").
"""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np

from iv.consts import CF_SPLITS, ZW

CO = ZW / "cf_official"
OFFICIAL_CLIENT_SRC = CO / "code_official" / "packages" / "openpi-client" / "src" / "openpi_client"
REQUEST_FIELDS = ("observation/image", "observation/wrist_image", "observation/state", "prompt", "suite", "task_id",
                  "task_index", "episode", "step", "query", "cell", "gt_subtask")
RAW = {}  # eval_main stores the latest rotated 256x256 renders here (send_raw_256)


def load_official_websocket_client():
    """code_official's openpi_client/websocket_client_policy.py as module official_websocket_client_policy."""
    name = "official_websocket_client_policy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, OFFICIAL_CLIENT_SRC / "websocket_client_policy.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def task_language(suite: str, task_id: int) -> str:
    from libero_icl import common

    return common.get_suite(suite).get_task(task_id).language


def lerobot_task_index(language: str) -> int | None:
    """LeRobot task_index of a LIBERO task, by its language (contextflow_pi05/data/splits.json lists the 8 used in
    pi0_check; the rest via data/index/episodes.json)."""
    from iv.consts import DATA

    tasks = json.load(open(DATA / "index" / "episodes.json"))["tasks"]
    hits = [int(k) for k, v in tasks.items() if v == language]
    return hits[0] if len(hits) == 1 else None


class IvPolicy:
    def __init__(self, port: int, host: str = "127.0.0.1", cell: dict | None = None, replan_steps: int = 25,
                 send_raw_256: bool = False, client=None):
        self.port, self.host = port, host
        self.cell = dict(cell or {})
        self.replan_steps = replan_steps
        self.send_raw_256 = send_raw_256
        if client is None:
            client = load_official_websocket_client().WebsocketClientPolicy(host, port)
        self.client = client
        self.server = (client.get_server_metadata() or {}).get("ici_vla", {})
        served = self.server.get("models")
        if served is not None and self.cell.get("model") not in served:
            raise RuntimeError(f"the server on port {port} serves {served}, not {self.cell.get('model')}")
        self.suite = self.task_id = self.task_description = self.task_index = None
        self.demo_info = None
        self.episode = -1
        self.step = 0
        self.n_query = 0
        self.init_state = None
        self.gt = None

    def set_task(self, suite: str, task_id: int) -> None:
        self.suite, self.task_id = suite, task_id
        self.task_description = task_language(suite, task_id)
        self.task_index = lerobot_task_index(self.task_description)
        self.demo_info = {
            "mode": "iv_client", "cell": self.cell, "task_language": self.task_description,
            "task_index": self.task_index, "request_fields": list(REQUEST_FIELDS), "port": self.port,
            "server": self.server, "replan_steps": self.replan_steps, "send_raw_256": self.send_raw_256,
            "num_inferences": 0, "episodes": 0, "gt_events": [],
        }

    # -- called by eval_main's make_env wrapper
    def _flush_gt(self) -> None:
        """Keep the finished trial's ground-truth planner events (the per-query records only hold those up to the
        trial's last query)."""
        if self.gt is not None:
            self.demo_info["gt_events"].append({"episode": self.episode, "init_state": self.init_state,
                                                "events": list(self.gt.events), "final_subtask": int(self.gt.idx)})
            self.gt = None

    def end_task(self) -> None:
        """Called by eval_main's env.close wrapper (after the task's last trial)."""
        self._flush_gt()

    def new_episode(self, init_state: int, env) -> None:
        self._flush_gt()
        self.episode += 1
        self.n_env_steps = 0
        self.step = 0
        self.n_query = 0
        self.init_state = int(init_state)
        self.demo_info["episodes"] += 1
        self.gt = None
        if self.cell.get("planner") == "gt":
            from iv.gt_planner import GtPlanner, plan_phases

            self.gt = GtPlanner(env.env, plan_phases(self.task_index))
            self.gt.reset()

    def on_step(self, env, action, ret) -> None:
        """After every env.step of the trial, the settle steps included; self.step = the policy step of the next
        action (eval_libero's t - NUM_STEPS_WAIT)."""
        from libero_icl import common

        self.n_env_steps += 1
        policy_step = self.n_env_steps - common.NUM_STEPS_WAIT  # 1-based count of executed policy actions
        if self.gt is not None and policy_step > 0:
            self.gt.update(policy_step - 1, action)
        self.step = max(0, policy_step)

    def infer(self, image, wrist, state, language):
        if language != self.task_description:
            raise RuntimeError(f"run_task passed {language!r}, set_task chose {self.task_description!r}")
        req = {
            "observation/image": image, "observation/wrist_image": wrist,
            "observation/state": np.asarray(state, dtype=np.float64), "prompt": str(language),
            "suite": self.suite, "task_id": int(self.task_id),
            "task_index": -1 if self.task_index is None else int(self.task_index),
            "episode": int(self.episode), "step": int(self.step), "query": int(self.n_query),
            "init_state": -1 if self.init_state is None else int(self.init_state),
            "cell": self.cell, "gt_subtask": -1 if self.gt is None else int(self.gt.idx),
        }
        if self.send_raw_256:
            req["observation/image_256"] = RAW["image"]
            req["observation/wrist_image_256"] = RAW["wrist"]
        out = self.client.infer(req)
        self.n_query += 1
        self.demo_info["num_inferences"] += 1
        info = dict(out.get("info") or {})
        info.update(episode=self.episode, query=self.n_query - 1, step=self.step)
        if self.gt is not None:
            info["gt_subtask"] = int(self.gt.idx)
            info["gt_events"] = list(self.gt.events)
        if out.get("episode") is not None and out["episode"] != self.episode:
            raise RuntimeError(f"server answered for episode {out['episode']}, client is in {self.episode}")
        return np.asarray(out["actions"]), info
