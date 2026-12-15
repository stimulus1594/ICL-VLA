"""Policy server for the A checkpoints (pi0_check GOAL.md 3.6). Runs in env_server.sh (fallback_env python,
PYTHONPATH = official code + $PA/lib); code_official is imported read only, nothing in it is changed.

  python -m pc_serve --config <pc_a32|pc_a40> --checkpoint <checkpoints/<config>/<exp>/<step>> --port <port>

Builds the policy as the official scripts/serve_policy.py does for a non-in-context config
(create_policy_from_checkpoint -> policy_config.create_trained_policy(train_config, checkpoint_dir,
default_prompt=None): parameters restored in bfloat16, norm stats from <checkpoint>/assets, the data config's input /
output transforms), with the derived config object of lib/pc_configs.py instead of a registered name, and serves it
with the official WebsocketPolicyServer. Differences to serve_policy.py, both outside the policy:
  - the server binds 127.0.0.1 (serve_policy.py: 0.0.0.0);
  - the served object is EchoPolicy: it calls the official Policy.infer unchanged and adds two response fields,
    "server_prompt" (the prompt of the request as received) and "server_step" (the checkpoint step), so the client can
    check what the model was given. Clients that do not read them (the official examples/libero/main.py) are unaffected.
The startup log line "[pc_serve] start {...}" names the official commit, config, checkpoint (path, step, sha256 of
the norm stats it carries), the $PA version and the relevant environment variables; the same information is in the
server metadata (key "pi0_check_a") every client receives on connect. "[pc_serve] serving" marks readiness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pathlib
import socket
import subprocess
import sys
import time

import pc_configs

PA = pc_configs.PA
CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
OFFICIAL = CO / "code_official"
ENV_VARS = ("CUDA_VISIBLE_DEVICES", "JAX_DEFAULT_MATMUL_PRECISION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_PLATFORMS", "JAX_COMPILATION_CACHE_DIR", "PYTHONPATH",
            "LEROBOT_HOME", "HF_LEROBOT_HOME", "HF_DATASETS_CACHE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
            "OPENPI_DATA_HOME", "XDG_CACHE_HOME", "TMPDIR", "PYTHONDONTWRITEBYTECODE")
MODEL_OF = {"pc_a32": "a32", "pc_a40": "a40"}
logger = logging.getLogger("pc_serve")


def _git(path: pathlib.Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args], capture_output=True, text=True,
                           timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def server_info(config: str, checkpoint: pathlib.Path, port: int) -> dict:
    ns = checkpoint / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
    try:
        step = int(checkpoint.name)
    except ValueError:
        step = None
    return {"config": config, "model": MODEL_OF[config], "checkpoint": str(checkpoint), "step": step,
            "norm_stats": str(ns), "norm_stats_sha256": hashlib.sha256(ns.read_bytes()).hexdigest(),
            "official_commit": _git(OFFICIAL, "rev-parse", "HEAD"),
            "pa_version": _git(PA, "describe", "--tags", "--always", "--dirty"), "host": socket.gethostname(),
            "port": port, "pid": os.getpid(), "python": sys.executable, "loader": "policy_config.create_trained_policy",
            "params_dtype": "bfloat16", "env": {k: os.environ.get(k) for k in ENV_VARS}}


class EchoPolicy:
    """The official Policy, plus the response fields server_prompt and server_step (module docstring)."""

    def __init__(self, policy, info: dict):
        self.policy = policy
        self.info = info
        self.num_inferences = 0

    def infer(self, obs: dict) -> dict:
        prompt = obs.get("prompt")
        out = self.policy.infer(obs)
        self.num_inferences += 1
        out["server_prompt"] = prompt.item() if hasattr(prompt, "item") else prompt
        out["server_step"] = self.info["step"]
        return out

    @property
    def metadata(self) -> dict:
        return {**(self.policy.metadata or {}), "pi0_check_a": self.info}


def create_policy(config: str, checkpoint: pathlib.Path):
    """The policy as serve_policy.py's create_policy_from_checkpoint builds it for a plain (non in-context) config."""
    from openpi.policies import policy_config as _policy_config

    cfg = pc_configs.derive(config)
    return _policy_config.create_trained_policy(cfg, str(checkpoint), default_prompt=None)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_serve")
    p.add_argument("--config", choices=pc_configs.NAMES, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)
    # as scripts/serve_policy.py: allocate GPU memory on demand (XLA_PYTHON_CLIENT_MEM_FRACTION still caps it)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    ckpt = pathlib.Path(args.checkpoint).resolve()
    info = server_info(args.config, ckpt, args.port)
    logger.info("[pc_serve] start %s", json.dumps(info, sort_keys=True))
    policy = EchoPolicy(create_policy(args.config, ckpt), info)
    from openpi.serving import websocket_policy_server

    logger.info("[pc_serve] policy ready after %.1f s", time.time() - t0)
    logger.info("[pc_serve] serving %s:%d", args.host, args.port)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host=args.host, port=args.port,
                                                  metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
