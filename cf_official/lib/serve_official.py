"""Policy server for the official ContextFlow checkpoints (GOAL.md sections 3.2 and 5). Runs in the official server
environment (env_server.sh: tools/fallback_env python, PYTHONPATH = code_official only); code_official is imported
read-only and nothing in it is changed.

  python -m serve_official --run run1 --port 8101             # this module's server (M2b, T2 and the extension task)
  python -m serve_official --run run1 --port 8101 --official  # code_official/scripts/serve_policy.py itself (M2a)

Both build the policy the way `scripts/serve_policy.py policy:checkpoint --policy.config=ContextFlow
--policy.dir=<checkpoint> --policy.inference_dtype=float32` does (create_trained_policy_incontext, float32, with
JAX_DEFAULT_MATMUL_PRECISION=float32 from the environment), with one change to the config object made in this process:
`policy_local_files_only=True` (dataclasses.replace of the data config). The official default False asks the HF hub
for the dataset version and fails offline; the change does not touch the model or the demonstration.

--official runs code_official/scripts/serve_policy.py through runpy after replacing openpi.training.config.get_config by
a function that returns the offline config, so the server, its transforms and its demo selection are the official ones.

Without --official the same policy is served by DemoServer, which accepts optional request fields on top of the ones
main_incontext.py sends (observation/image, observation/wrist_image, observation/state, prompt, task_index, split):
  demo_parts  {"images": ep, "states": ep, "actions": ep} (LeRobot episode_index of each demo part; a missing part is
              the task's own demo). Each part is cut from its episode by the official
              CustomLeRobotDataset.load_incontext_demonstration (select_incontext_episode is replaced for the call so
              that it returns that episode), so the frame / step selection is the official one.
Extension fields are removed from the request before the official transforms run. The demo is built by
DemoServer.build_demo(task_index, request) and cached under (task_index, demo_key(task_index, request)); both are
attributes of the server object and can be replaced (extension point, see READY_M1.json). build_demo returns the
fields the official transform InjectDemoFromCustomDataset would set (dem_prompt_images, dem_prompt_states,
dem_prompt_actions, selected_episode), "source" (sent back to the client as response field "demo_source") and
"post_inputs" (None or a function applied to the data right after CustomLeRobotLiberoIncontextInputs, i.e. after the
demo masks exist and before Normalize). Without extension fields build_demo makes the official choice (the task's
first episode, as InjectDemoFromCustomDataset does for split "test") with the same dataset call, so the actions are the
official server's bit for bit (tests/test_server.py). Requests with split != "test" go to the official transform.

The startup log names the official code commit, the checkpoint and its MANIFEST sha256, the $CO version and the
relevant environment variables. The server metadata sent to every client on connect carries the same information.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import runpy
import socket
import subprocess
import sys
import time

import numpy as np

CO = pathlib.Path(__file__).resolve().parents[1]
OFFICIAL = CO / "code_official"
RUNS = ("run1", "run2", "run3")
CONFIG_NAME = "ContextFlow"
OFFICIAL_FIELDS = ("observation/image", "observation/wrist_image", "observation/state", "prompt", "task_index", "split")
DEMO_PARTS = ("images", "states", "actions")
ENV_VARS = ("CUDA_VISIBLE_DEVICES", "JAX_DEFAULT_MATMUL_PRECISION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_PLATFORMS", "JAX_COMPILATION_CACHE_DIR", "PYTHONPATH",
            "HF_LEROBOT_HOME", "LEROBOT_HOME", "HF_DATASETS_CACHE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
            "OPENPI_DATA_HOME", "XDG_CACHE_HOME", "TMPDIR", "PYTHONDONTWRITEBYTECODE")
logger = logging.getLogger("serve_official")


# ----------------------------------------------------------------------------------------------------------------------
# versions, checkpoints, config

def checkpoint_dir(run: str) -> pathlib.Path:
    return CO / "checkpoints" / "ContextFlow" / f"ContextFlow_{run}" / "19999"


def manifest_sha256(run: str) -> str:
    return hashlib.sha256((CO / "checkpoints" / f"MANIFEST_ContextFlow_{run}.txt").read_bytes()).hexdigest()


def _git(path: pathlib.Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def official_commit() -> str:
    """HEAD of code_official (rev-parse only: no command that could refresh the index of the user's checkout)."""
    return _git(OFFICIAL, "rev-parse", "HEAD")


def co_version() -> str:
    return _git(CO, "describe", "--tags", "--always", "--dirty")


def offline_config(name: str = CONFIG_NAME):
    """The official training config with policy_local_files_only=True (the only change, GOAL.md 3.2)."""
    from openpi.training import config as _config

    cfg = _config.get_config(name)
    return dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, policy_local_files_only=True))


def server_info(run: str, port: int, mode: str) -> dict:
    import lerobot

    return {"mode": mode, "run": run, "checkpoint": str(checkpoint_dir(run)), "manifest_sha256": manifest_sha256(run),
            "official_commit": official_commit(), "co_version": co_version(), "host": socket.gethostname(),
            "port": port, "pid": os.getpid(), "python": sys.executable, "lerobot": lerobot.__file__,
            "config": CONFIG_NAME, "policy_local_files_only": True, "inference_dtype": "float32",
            "env": {k: os.environ.get(k) for k in ENV_VARS}}


def log_startup(info: dict) -> None:
    logger.info("[serve_official] start %s", json.dumps(info, sort_keys=True))


# ----------------------------------------------------------------------------------------------------------------------
# the official server (M2a)

def run_official(run: str, port: int) -> None:
    """code_official/scripts/serve_policy.py with the offline config (runpy, the official __main__ block)."""
    from openpi.training import config as _config

    orig_get_config = _config.get_config

    def get_config(name: str):
        cfg = orig_get_config(name)
        if name != CONFIG_NAME:
            return cfg
        return dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, policy_local_files_only=True))

    _config.get_config = get_config
    # tyro: the top-level options (--port) come before the policy:checkpoint subcommand
    sys.argv = [str(OFFICIAL / "scripts" / "serve_policy.py"), f"--port={port}", "policy:checkpoint",
                f"--policy.config={CONFIG_NAME}", f"--policy.dir={checkpoint_dir(run)}", "--policy.inference_dtype=float32"]
    logger.info("[serve_official] official serve_policy.py %s", " ".join(sys.argv[1:]))
    runpy.run_path(sys.argv[0], run_name="__main__")


# ----------------------------------------------------------------------------------------------------------------------
# this module's server

def create_official_policy(run: str):
    """The policy exactly as serve_policy.py's create_policy_from_checkpoint builds it for ContextFlow."""
    from openpi.policies import policy_config as _policy_config

    return _policy_config.create_trained_policy_incontext(offline_config(), str(checkpoint_dir(run)),
                                                          default_prompt=None, inference_dtype="float32")


def _canonical(x):
    """Hashable, order-independent form of a request value (arrays by shape, dtype and sha1 of their bytes)."""
    if isinstance(x, dict):
        return tuple((str(k), _canonical(x[k])) for k in sorted(x, key=str))
    if isinstance(x, (list, tuple)):
        return tuple(_canonical(v) for v in x)
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return ("array", a.shape, str(a.dtype), hashlib.sha1(a.tobytes()).hexdigest())
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


class _InjectHook:
    """Takes the place of InjectDemoFromCustomDataset in the policy's input transforms."""

    def __init__(self, server: "DemoServer"):
        self.server = server

    def __call__(self, data: dict) -> dict:
        return self.server._inject(data)


class _PostInputsHook:
    """Placed right after CustomLeRobotLiberoIncontextInputs: applies the demo's post_inputs function, if any."""

    def __init__(self, server: "DemoServer"):
        self.server = server

    def __call__(self, data: dict) -> dict:
        demo = self.server._demo
        fn = None if demo is None else demo.get("post_inputs")
        return data if fn is None else fn(data)


class DemoServer:
    """The official policy plus request extension fields (module docstring). Served by the official
    WebsocketPolicyServer (it calls infer())."""

    def __init__(self, policy, info: dict):
        from openpi import transforms as _transforms
        from openpi.policies import libero_incontext_policy

        self.policy = policy
        self.info = info
        steps = list(policy._input_transform.transforms)
        i_inj = [i for i, t in enumerate(steps) if isinstance(t, _transforms.InjectDemoFromCustomDataset)]
        i_inp = [i for i, t in enumerate(steps)
                 if isinstance(t, libero_incontext_policy.CustomLeRobotLiberoIncontextInputs)]
        assert len(i_inj) == 1 and len(i_inp) == 1 and i_inp[0] == i_inj[0] + 1, [type(t).__name__ for t in steps]
        self.official_inject = steps[i_inj[0]]
        self.dataset = self.official_inject.dataset
        steps[i_inj[0]] = _InjectHook(self)
        steps.insert(i_inp[0] + 1, _PostInputsHook(self))
        policy._input_transform = _transforms.compose(steps)
        self.transform_names = [type(t).__name__ for t in steps]
        self.episode_task = {int(ep): int(ti) for ti, eps in self.dataset.task_to_episode.items() for ep in eps}
        # extension points (READY_M1.json): replace these attributes to add request fields / change the demo
        self.ext_fields: set[str] = {"demo_parts"}
        self.build_demo = self.build_demo_default
        self.demo_key = self.demo_key_default
        self.cache: dict = {}
        self._req: dict | None = None
        self._demo: dict | None = None
        self._source: dict | None = None

    @classmethod
    def create(cls, run: str, port: int) -> "DemoServer":
        info = server_info(run, port, "demo_server")
        log_startup(info)
        return cls(create_official_policy(run), info)

    @property
    def metadata(self) -> dict:
        return {**(self.policy.metadata or {}), "cf_official": {**self.info, "ext_fields": sorted(self.ext_fields),
                                                                "transforms": self.transform_names}}

    # -- requests
    def infer(self, obs: dict) -> dict:
        obs = dict(obs)
        ext = {k: obs.pop(k) for k in list(obs) if k not in OFFICIAL_FIELDS}
        unknown = sorted(set(ext) - self.ext_fields)
        if unknown:
            raise ValueError(f"unknown request fields {unknown} (known: {sorted(self.ext_fields)})")
        prompt = obs.get("prompt")
        self._req = {"task_index": int(obs["task_index"]), "split": obs.get("split", "train"),
                     "prompt": prompt.item() if hasattr(prompt, "item") else prompt, **ext}
        self._demo = self._source = None
        try:
            out = self.policy.infer(obs)
        finally:
            self._req = None
        out["demo_source"] = self._source
        return out

    def _inject(self, data: dict) -> dict:
        req = self._req
        if req is None or req["split"] != "test":  # not a request through infer() or a training-split request
            data = self.official_inject(data)
            ep = int(np.asarray(data["selected_episode"]).ravel()[0])
            self._source = {"task_index": int(data["task_index"]), **dict.fromkeys(DEMO_PARTS, ep), "official": True}
            return data
        ti = req["task_index"]
        if int(data["task_index"]) != ti:
            raise RuntimeError(f"task_index changed inside the transforms: {data['task_index']} != {ti}")
        key = (ti, self.demo_key(ti, req))
        demo = self.cache.get(key)
        if demo is None:
            demo = self.build_demo(ti, req)
            self.cache[key] = demo
            logger.info("[serve_official] demo for task_index %d %r: %s (cache key %s)", ti, req.get("prompt"),
                        json.dumps(demo["source"], sort_keys=True), str(key[1])[:200])
        for k in ("dem_prompt_images", "dem_prompt_states", "dem_prompt_actions", "selected_episode"):
            data[k] = demo[k]
        self._demo, self._source = demo, demo["source"]
        return data

    # -- default extension point implementations
    def demo_key_default(self, task_index: int, request: dict):
        return _canonical({k: request[k] for k in request if k in self.ext_fields})

    def task_episodes(self, task_index: int) -> tuple[int, ...]:
        return tuple(int(e) for e in self.dataset.task_to_episode[task_index])

    def load_episode(self, episode: int) -> dict:
        """The official load_incontext_demonstration for one given episode: select_incontext_episode is replaced for
        the call (instance attribute) so that it returns `episode`; frames and steps are cut by the official code."""
        ds = self.dataset
        if episode not in self.episode_task:
            raise ValueError(f"episode {episode} is not in the dataset")
        ti = self.episode_task[episode]
        saved = ds.random_select
        ds.random_select = False
        ds.select_incontext_episode = lambda other_episodes, **kw: episode
        try:
            demo = ds.load_incontext_demonstration(current_ep_idx=-1, task_index=ti)
        finally:
            del ds.select_incontext_episode
            ds.random_select = saved
        assert int(demo["selected_episode"][0]) == episode
        return demo

    def build_demo_default(self, task_index: int, request: dict) -> dict:
        """demo_parts only (module docstring). Without it: the official choice for split "test", the task's first
        episode, loaded with exactly the call InjectDemoFromCustomDataset makes."""
        own = self.task_episodes(task_index)[0]
        parts = request.get("demo_parts")
        if parts is None:
            ds = self.dataset
            saved = ds.random_select
            ds.random_select = False
            try:
                demo = ds.load_incontext_demonstration(current_ep_idx=-1, task_index=task_index)
            finally:
                ds.random_select = saved
            ep = int(demo["selected_episode"][0])
            src = {"task_index": task_index, **dict.fromkeys(DEMO_PARTS, ep), "official": True}
            return {**demo, "source": src, "post_inputs": None}
        bad = set(parts) - set(DEMO_PARTS)
        if bad:
            raise ValueError(f"demo_parts: unknown parts {sorted(bad)}")
        spec = {p: int(parts.get(p, own)) for p in DEMO_PARTS}
        loaded = {ep: self.load_episode(ep) for ep in sorted(set(spec.values()))}
        src = {"task_index": task_index, **spec, "official": False,
               "part_tasks": {p: self.episode_task[e] for p, e in spec.items()}}
        return {"dem_prompt_images": loaded[spec["images"]]["dem_prompt_images"],
                "dem_prompt_states": loaded[spec["states"]]["dem_prompt_states"],
                "dem_prompt_actions": loaded[spec["actions"]]["dem_prompt_actions"],
                "selected_episode": loaded[spec["images"]]["selected_episode"],
                "source": src, "post_inputs": None}

    def serve(self, host: str = "127.0.0.1") -> None:
        from openpi.serving import websocket_policy_server

        logger.info("[serve_official] serving %s:%d (transforms %s)", host, self.info["port"], self.transform_names)
        websocket_policy_server.WebsocketPolicyServer(policy=self, host=host, port=self.info["port"],
                                                      metadata=self.metadata).serve_forever()


def main(argv: list[str] | None = None, setup=None) -> None:
    """setup(server) is called before serving (the extension task's wrapper uses it to replace the extension points)."""
    p = argparse.ArgumentParser(prog="serve_official")
    p.add_argument("--run", choices=RUNS, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--official", action="store_true", help="run code_official/scripts/serve_policy.py (M2a)")
    args = p.parse_args(argv)
    # as scripts/serve_policy.py: allocate GPU memory on demand (XLA_PYTHON_CLIENT_MEM_FRACTION still caps it)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    if args.official:
        log_startup(server_info(args.run, args.port, "official_serve_policy"))
        run_official(args.run, args.port)
        return
    srv = DemoServer.create(args.run, args.port)
    if setup is not None:
        setup(srv)
    logger.info("[serve_official] policy ready after %.1f s", time.time() - t0)
    srv.serve()


if __name__ == "__main__":
    main()
