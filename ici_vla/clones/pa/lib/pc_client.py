"""Client policy for our evaluation loop (libero_icl.eval_libero.run_task) that queries an A policy server
(lib/pc_serve.py) over the official websocket client (code_official/packages/openpi-client, loaded by file path
because our openpi_client package of the same name comes first on PYTHONPATH). Runs in env_client.sh.

Copied from $PA/cfo/lib/official_client.py (cf_official official_m1 = 176de5b) and changed for the plain pi0 server:
  - the request has only the fields of the official examples/libero/main.py: observation/image and
    observation/wrist_image (uint8 224x224x3, rotated 180 degrees and resize_with_pad, as
    libero_icl.common.obs_to_images makes them = main.py), observation/state (8 values, float64 as main.py computes
    it, see pc_eval.obs_to_state_f64), prompt. No task_index, split or demo_parts;
  - the prompt depends on the instruction condition (GOAL.md 5): "true" = the task's own language (main.py's
    str(task_description)), "butter" = BUTTER (libero_object task 6, LeRobot task_index 27), "empty" = "";
  - the demonstration / demo-part logic and LeRobot lookups are removed; the server's response field server_prompt
    (pc_serve.EchoPolicy) is checked against the prompt sent, server_step against the expected step.
PcPolicy has the interface of the policies in libero_icl.eval_libero: set_task(suite, task_id),
infer(image, wrist, state, language) -> (actions, info), and demo_info (written into task_XX.json as "demo").
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
OFFICIAL_CLIENT_SRC = CO / "code_official" / "packages" / "openpi-client" / "src" / "openpi_client"
BUTTER = "pick up the butter and place it in the basket"
INSTRUCTIONS = ("true", "butter", "empty")
REQUEST_FIELDS = ("observation/image", "observation/wrist_image", "observation/state", "prompt")
# held-out and training tasks of GOAL.md 1.2 / 1.3
TASK_KEYS = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1",
             ("libero_object", 5): "O2", ("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2",
             ("libero_object", 9): "TO1", ("libero_object", 4): "TO2"}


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


def prompt_for(instruction: str, language: str) -> str:
    if instruction == "true":
        return str(language)
    if instruction == "butter":
        return BUTTER
    if instruction == "empty":
        return ""
    raise ValueError(f"unknown instruction condition {instruction!r}")


def default_request(policy: "PcPolicy", image, wrist, state, language) -> dict:
    """The request main.py sends (field names, values, dtypes), with the prompt of the instruction condition."""
    return {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": policy.prompt,
    }


class PcPolicy:
    def __init__(self, port: int, host: str = "127.0.0.1", instruction: str = "true", model: str | None = None,
                 step: int | None = None, request_fn=None, client=None):
        if instruction not in INSTRUCTIONS:
            raise ValueError(f"unknown instruction condition {instruction!r}")
        self.port, self.host, self.instruction = port, host, instruction
        self.request_fn = request_fn or default_request
        if client is None:
            client = load_official_websocket_client().WebsocketClientPolicy(host, port)
        self.client = client
        self.server = (client.get_server_metadata() or {}).get("pi0_check_a", {})
        if model is not None and self.server.get("model") not in (None, model):
            raise RuntimeError(f"the server on port {port} serves {self.server.get('model')}, not {model}")
        if step is not None and self.server.get("step") not in (None, step):
            raise RuntimeError(f"the server on port {port} serves step {self.server.get('step')}, not {step}")
        self.expected_step = step
        self.suite = self.task_id = self.task_description = self.prompt = None
        self.demo_info = None
        self.prompts: dict[str, int] = {}

    def set_task(self, suite: str, task_id: int) -> None:
        self.suite, self.task_id = suite, task_id
        self.task_description = task_language(suite, task_id)
        self.prompt = prompt_for(self.instruction, self.task_description)
        self.prompts = {}
        self.demo_info = {
            "mode": "pc_serve", "task_key": TASK_KEYS.get((suite, task_id)), "task_language": self.task_description,
            "instruction": self.instruction, "prompt_sent": self.prompt, "request_fields": list(REQUEST_FIELDS),
            "server_prompts": {}, "server_steps": {}, "num_inferences": 0, "port": self.port, "server": self.server,
        }

    def infer(self, image, wrist, state, language):
        if language != self.task_description:
            raise RuntimeError(f"run_task passed {language!r}, set_task chose {self.task_description!r}")
        req = self.request_fn(self, image, wrist, state, language)
        out = self.client.infer(req)
        d = self.demo_info
        d["num_inferences"] += 1
        sp, ss = out.get("server_prompt"), out.get("server_step")
        d["server_prompts"][str(sp)] = d["server_prompts"].get(str(sp), 0) + 1
        d["server_steps"][str(ss)] = d["server_steps"].get(str(ss), 0) + 1
        if sp is not None and sp != req["prompt"]:
            raise RuntimeError(f"server received prompt {sp!r}, the client sent {req['prompt']!r}")
        if ss is not None and self.expected_step is not None and ss != self.expected_step:
            raise RuntimeError(f"server answered with step {ss}, expected {self.expected_step}")
        return np.asarray(out["actions"]), {}
