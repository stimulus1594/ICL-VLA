"""Evaluation policy for ContextFlow-pi0.5 and the pi0.5 baselines (B0/B1).

The demo block's KV cache is computed once per task (set_task) and reused for every inference call.

demo modes (6.3 of the task book):
  task      the A8 demonstration of the evaluated task                    (c1)
  none      all demo tokens masked                                         (c2)
  mismatch  A8 demonstration of the paired held-out task (splits.json)     (c3)
  full      A8 demonstration, every frame / step (no down-sampling)        (c5)
  other     the second-smallest episode of the same task                   (c6)
`no_prompt` replaces the instruction by an empty string (c4).

Demo component swap (demo_swap GOAL.md section 4), only with demo mode `task`: `demo_images`, `demo_state` and
`demo_actions` ("task" or "mismatch") say whether each part of the demo is taken from the evaluated task's demonstration
or from the paired held-out task's (the `mismatch` demonstration). Each part is down-sampled as usual (8 frames /
128 steps) from its own episode. With all three "task" the demo is built exactly as before.
"""

from __future__ import annotations

import json
import logging

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CFObservation
from openpi.models import model as _model
from openpi.shared import nnx_utils

logger = logging.getLogger(__name__)
ROOT = "/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot"
DEMO_PARTS = ("images", "state", "actions")  # demo components that can be swapped, in the order of the demo arrays


class TaskInfo:
    """suite_map.json / splits.json lookups."""

    def __init__(self, cf_root: str = _config.CF_ROOT):
        self.data_dir = f"{cf_root}/data/libero4"
        self.suite_map = json.load(open(f"{self.data_dir}/suite_map.json"))
        self.splits = json.load(open(f"{cf_root}/data/splits.json"))
        self.episodes: dict[int, list[int]] = {}
        names = {json.loads(l)["task"]: json.loads(l)["task_index"] for l in open(f"{ROOT}/meta/tasks.jsonl")}
        for line in open(f"{ROOT}/meta/episodes.jsonl"):
            r = json.loads(line)
            self.episodes.setdefault(names[r["tasks"][0]], []).append(r["episode_index"])

    def task_index(self, suite: str, suite_task_id: int) -> int:
        return next(o["task_index"] for o in self.suite_map if o["suite"] == suite and o["suite_task_id"] == suite_task_id)

    def held_name(self, task_index: int) -> str | None:
        return next((k for k, v in self.splits["held_out"].items() if v["task_index"] == task_index), None)

    def demo_episode(self, suite: str, suite_task_id: int, mode: str) -> int | None:
        """LeRobot episode_index of the demonstration for this task and mode (None for 'none')."""
        ti = self.task_index(suite, suite_task_id)
        if mode == "none":
            return None
        if mode == "mismatch":
            name = self.held_name(ti)
            assert name is not None, "mismatch demos are defined for held-out tasks only"
            return self.splits["held_out"][self.splits["mismatch"][name]]["demo_lerobot_episode_index"]
        eps = sorted(self.episodes[ti])
        return eps[1] if mode == "other" else eps[0]  # A8: smallest episode_index


class ContextFlowPolicy:
    def __init__(self, config_name: str, checkpoint_dir: str, *, demo: str = "task", no_prompt: bool = False,
                 num_steps: int = 10, seed: int = 0, demo_images: str = "task", demo_state: str = "task",
                 demo_actions: str = "task"):
        cfg = _config.get_config(config_name)
        self.cfg, self.mc = cfg, cfg.model
        self.demo_mode, self.no_prompt, self.num_steps = demo, no_prompt, num_steps
        self.demo_parts = {"images": demo_images, "state": demo_state, "actions": demo_actions}
        if any(v not in ("task", "mismatch") for v in self.demo_parts.values()):
            raise ValueError(f"demo parts must be 'task' or 'mismatch': {self.demo_parts}")
        if demo != "task" and any(v != "task" for v in self.demo_parts.values()):
            raise ValueError(f"swapping demo parts {self.demo_parts} needs demo mode 'task', not {demo!r}")
        logger.info(f"loading {checkpoint_dir}")
        model = self.mc.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        self._sample = nnx_utils.module_jit(model.sample_actions)
        self._demo_cache = nnx_utils.module_jit(model.demo_cache)
        self._rng = jax.random.key(seed)
        self.norm_stats = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        self.transform = _data.CFTransform(self.norm_stats, self.mc.max_token_len, self.mc.action_dim,
                                           self.mc.continuous_state)
        self.tasks = TaskInfo()
        self.cache = None
        self.demo_info = None

    def set_task(self, suite: str, suite_task_id: int) -> None:
        """Select the demonstration for the task about to be evaluated and cache its KV."""
        if not self.mc.use_demo:
            return
        ep_idx = self.tasks.demo_episode(suite, suite_task_id, self.demo_mode)
        if any(v != "task" for v in self.demo_parts.values()):
            # demo_swap: the task's and the paired task's demonstrations, each down-sampled on its own; every part
            # comes from the one its flag names
            src = {m: self.tasks.demo_episode(suite, suite_task_id, m) for m in ("task", "mismatch")}
            arrays = {m: _data.demo_arrays(_data.find_episode(self.tasks.data_dir, e), self.norm_stats,
                                           frames=self.mc.demo_frames, steps=self.mc.demo_steps) for m, e in src.items()}
            d = {"demo_images": arrays[self.demo_parts["images"]]["demo_images"],
                 "demo_state": arrays[self.demo_parts["state"]]["demo_state"],
                 "demo_actions": arrays[self.demo_parts["actions"]]["demo_actions"],
                 "demo_mask": np.bool_(True)}
            part_episodes = {p: src[m] for p, m in self.demo_parts.items()}
        elif ep_idx is None:
            d = _data.empty_demo(self.mc.demo_frames, self.mc.demo_steps)
            part_episodes = {p: None for p in DEMO_PARTS}
        else:
            ep = _data.find_episode(self.tasks.data_dir, ep_idx)
            d = _data.demo_arrays(ep, self.norm_stats, frames=self.mc.demo_frames, steps=self.mc.demo_steps,
                                  full=self.demo_mode == "full")
            part_episodes = {p: ep_idx for p in DEMO_PARTS}
        # lerobot_episode: the demonstration of the demo mode; part_episodes: the LeRobot episode of each part
        self.demo_info = {"mode": self.demo_mode, "lerobot_episode": ep_idx,
                          "frames": int(d["demo_state"].shape[0]) if self.demo_mode == "full" else self.mc.demo_frames,
                          "parts": dict(self.demo_parts), "part_episodes": part_episodes}
        obs = CFObservation.from_dict({
            "image": None, "image_mask": None, "tokens": None, "token_mask": None,
            **jax.tree.map(lambda x: jnp.asarray(x)[None], d),
        })
        self.cache = self._demo_cache(obs)
        logger.info(f"task {suite}/{suite_task_id}: demo {self.demo_info}")

    def infer(self, image, wrist_image, state, prompt):
        cur = self.transform.current(image, wrist_image, state, "" if self.no_prompt else prompt)
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None], cur)
        obs = CFObservation.from_dict(batch)
        self._rng, rng = jax.random.split(self._rng)
        actions_n = np.asarray(self._sample(rng, obs, num_steps=self.num_steps, cache=self.cache))[0]
        actions = _data.quantile_unnormalize(actions_n[:, :7], self.norm_stats["actions"])
        return actions, {}
