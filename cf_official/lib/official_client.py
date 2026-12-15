"""Client policy for our evaluation loop (libero_icl.eval_libero.run_task) that queries an official ContextFlow policy
server (serve_official.py) over the official websocket client (code_official/packages/openpi-client, loaded by file
path because our openpi_client package of the same name comes first on PYTHONPATH; image_tools / msgpack_numpy /
base_policy are identical in both packages). Runs in our client environment (env_client.sh).

OfficialPolicy has the interface of the policies in libero_icl.eval_libero: set_task(suite, task_id),
infer(image, wrist, state, language) -> (actions, info), and demo_info (written into task_XX.json as "demo").

The request is built by OfficialPolicy.request_fn(policy, image, wrist, state, language) (extension point, see
READY_M1.json; default: default_request). default_request sends exactly the fields of main_incontext.py:
observation/image and observation/wrist_image (uint8 224x224x3, rotated 180 degrees and resize_with_pad, as
libero_icl.common.obs_to_images makes them), observation/state (8 values: eef position, axis-angle, two finger
positions; float64 as main_incontext.py computes it, see official_eval.obs_to_state_f64), prompt (the task language),
task_index (from meta/tasks.jsonl of the LeRobot dataset, by the task language) and "split": "test"; plus demo_parts
when a demo part is replaced.

Demo-part conditions (GOAL.md 4.2): task (no demo_parts field), images, states, actions, states_actions, all. The
replaced parts come from the paired held-out task's demonstration (S1<->S2, O1<->O2), i.e. the paired task's first
LeRobot episode (1278<->1280, 814<->821).
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np

CO = pathlib.Path(__file__).resolve().parents[1]
OFFICIAL_CLIENT_SRC = CO / "code_official" / "packages" / "openpi-client" / "src" / "openpi_client"
LEROBOT_META = CO / ".cache" / "lerobot" / "physical-intelligence" / "libero" / "meta"
DEMO_PARTS = ("images", "states", "actions")
PART_CONDITIONS = {
    "task": (),
    "images": ("images",),
    "states": ("states",),
    "actions": ("actions",),
    "states_actions": ("states", "actions"),
    "all": ("images", "states", "actions"),
}
# the four held-out tasks (GOAL.md 1.2) and their pairs (demo_swap)
HELD_OUT = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1",
            ("libero_object", 5): "O2"}
TASK_KEYS = {**HELD_OUT, ("libero_object", 9): "TO1", ("libero_object", 4): "TO2"}
PAIR = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
KEY_TASK = {v: k for k, v in TASK_KEYS.items()}
EXPECTED_DEMO = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821, "TO1": 807, "TO2": 808}  # GOAL.md 1.2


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


class LeRobotMeta:
    """task language -> task_index (meta/tasks.jsonl, as main_incontext.py) and task_index -> episodes ascending
    (meta/episodes.jsonl, as the server's lookup_tables.build_task_to_episode)."""

    def __init__(self, meta_dir: pathlib.Path = LEROBOT_META):
        self.task_index = {}
        for line in open(meta_dir / "tasks.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                self.task_index[r["task"]] = r["task_index"]
        self.episodes: dict[int, list[int]] = {}
        for line in open(meta_dir / "episodes.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for t in r["tasks"]:
                    self.episodes.setdefault(self.task_index[t], []).append(int(r["episode_index"]))
        self.episodes = {k: sorted(v) for k, v in self.episodes.items()}

    def first_episode(self, task_index: int) -> int:
        return self.episodes[task_index][0]


def task_language(suite: str, task_id: int) -> str:
    from libero_icl import common

    return common.get_suite(suite).get_task(task_id).language


def demo_parts_for(condition: str, suite: str, task_id: int, meta: LeRobotMeta) -> dict | None:
    """demo_parts request field of a demo-part condition (None for "task": the official request)."""
    replaced = PART_CONDITIONS[condition]
    if not replaced:
        return None
    key = HELD_OUT.get((suite, task_id))
    if key is None:
        raise ValueError(f"demo part condition {condition!r} is only defined for the held-out tasks")
    own = meta.first_episode(meta.task_index[task_language(suite, task_id)])
    ps, pt = KEY_TASK[PAIR[key]]
    paired = meta.first_episode(meta.task_index[task_language(ps, pt)])
    return {p: (paired if p in replaced else own) for p in DEMO_PARTS}


def default_request(policy: "OfficialPolicy", image, wrist, state, language) -> dict:
    """The request main_incontext.py sends (field names, values, dtypes), plus demo_parts if a part is replaced."""
    req = {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": str(language),
        "task_index": policy.task_index,
        "split": "test",
    }
    if policy.demo_parts is not None:
        req["demo_parts"] = dict(policy.demo_parts)
    return req


class OfficialPolicy:
    def __init__(self, port: int, host: str = "127.0.0.1", demo_parts: str = "task", run: str | None = None,
                 request_fn=None, client=None):
        if demo_parts not in PART_CONDITIONS:
            raise ValueError(f"unknown demo part condition {demo_parts!r}")
        self.port, self.host, self.condition, self.run = port, host, demo_parts, run
        self.request_fn = request_fn or default_request
        if client is None:
            client = load_official_websocket_client().WebsocketClientPolicy(host, port)
        self.client = client
        self.server = (client.get_server_metadata() or {}).get("cf_official", {})
        if run is not None and self.server.get("run") not in (None, run):
            raise RuntimeError(f"the server on port {port} serves {self.server.get('run')}, not {run}")
        self.meta = LeRobotMeta()
        self.suite = self.task_id = self.task_index = self.task_description = None
        self.demo_parts = None
        self.demo_info = None
        self.sources: dict[str, int] = {}

    def set_task(self, suite: str, task_id: int) -> None:
        self.suite, self.task_id = suite, task_id
        self.task_description = task_language(suite, task_id)
        self.task_index = self.meta.task_index[self.task_description]
        self.demo_parts = demo_parts_for(self.condition, suite, task_id, self.meta)
        own = self.meta.first_episode(self.task_index)
        key = TASK_KEYS.get((suite, task_id))
        if key is not None and own != EXPECTED_DEMO[key]:
            raise RuntimeError(f"{key}: first LeRobot episode {own}, GOAL.md 1.2 says {EXPECTED_DEMO[key]}")
        self.sources = {}
        self.demo_info = {
            "mode": "official_server", "task_key": key, "task_index": self.task_index, "lerobot_episode": own,
            "condition": self.condition, "demo_parts": self.demo_parts,
            "expected_part_episodes": self.demo_parts or dict.fromkeys(DEMO_PARTS, own),
            "part_episodes": None, "server_sources": {}, "num_inferences": 0, "port": self.port,
            "server": self.server,
        }

    def infer(self, image, wrist, state, language):
        req = self.request_fn(self, image, wrist, state, language)
        out = self.client.infer(req)
        src = out.get("demo_source")
        k = json.dumps(src, sort_keys=True)
        self.sources[k] = self.sources.get(k, 0) + 1
        self.demo_info["num_inferences"] += 1
        self.demo_info["server_sources"] = dict(self.sources)
        self.check_source(src)
        return np.asarray(out["actions"]), {}

    def check_source(self, src: dict | None) -> None:
        """The server's demo_source must name the expected episode for every demo part, the same for the whole task
        (overridable: the extension task sends demos that are not plain episodes)."""
        if src is None:  # the official serve_policy.py does not report it (M2a only)
            return
        d = self.demo_info
        got = {p: src.get(p) for p in DEMO_PARTS}
        if d["part_episodes"] is None:
            d["part_episodes"] = got
        elif d["part_episodes"] != got:
            raise RuntimeError(f"demo source changed during the task: {d['part_episodes']} -> {got}")
        if got != d["expected_part_episodes"]:
            raise RuntimeError(f"server used demo parts {got}, expected {d['expected_part_episodes']}")
