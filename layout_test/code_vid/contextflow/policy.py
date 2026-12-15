"""Evaluation policy for ContextFlow-pi0.5 and the pi0.5 baselines (B0/B1).

The demo block's KV cache is computed once per task (set_task) and reused for every inference call.

demo modes (6.3 of the task book):
  task      the A8 demonstration of the evaluated task                    (c1)
  none      all demo tokens masked                                         (c2)
  mismatch  A8 demonstration of the paired held-out task (splits.json)     (c3)
  full      A8 demonstration, every frame / step (no down-sampling)        (c5)
  other     the second-smallest episode of the same task                   (c6)
`no_prompt` replaces the instruction by an empty string (c4).

video_icl models (demo = one video stream, GOAL.md 6.4 / 8):
  human                 the task's LIBERO-Ego video demo_00 (demo_index 1 / 2: demo_01 / demo_02)
  human_mismatch        demo_00 of the paired held-out task (splits.json mismatch: S1<->S2, O1<->O2)
  robot_video           top camera of the task's fixed robot demonstration (as 'task'), demo_frames frames
  robot_video_mismatch  the same for the paired held-out task
  none                  all demo tokens masked
The number of demo frames is read from the checkpoint (the image compressor's temporal embedding).
"""

from __future__ import annotations

import dataclasses
import json
import logging

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import VIDEO_CAMERA, CFObservation
from openpi.models import model as _model
from openpi.shared import nnx_utils

logger = logging.getLogger(__name__)
ROOT = "/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot"
CF_MODES = ("task", "mismatch", "full", "other")
VIDEO_MODES = ("human", "human_mismatch", "robot_video", "robot_video_mismatch")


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

    def paired_task(self, suite: str, suite_task_id: int) -> tuple[str, int]:
        """(suite, suite_task_id) of the paired held-out task (splits.json mismatch)."""
        name = self.held_name(self.task_index(suite, suite_task_id))
        assert name is not None, "mismatch demos are defined for held-out tasks only"
        other = self.splits["held_out"][self.splits["mismatch"][name]]
        return other["suite"], other["suite_task_id"]


class ContextFlowPolicy:
    def __init__(self, config_name: str, checkpoint_dir: str, *, demo: str = "task", no_prompt: bool = False,
                 num_steps: int = 10, seed: int = 0, demo_index: int = 0):
        cfg = _config.get_config(config_name)
        self.cfg, self.mc = cfg, cfg.model
        self.demo_mode, self.no_prompt, self.num_steps, self.demo_index = demo, no_prompt, num_steps, demo_index
        video = self.mc.use_demo and tuple(self.mc.demo_cameras) == (VIDEO_CAMERA,)
        if self.mc.use_demo and demo != "none":
            assert demo in (VIDEO_MODES if video else CF_MODES), f"--demo {demo} does not fit config {config_name}"
        assert demo_index == 0 or demo in ("human", "human_mismatch"), "--demo_index goes with --demo human"
        logger.info(f"loading {checkpoint_dir}")
        params = _model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16)
        if self.mc.use_demo and "image" in self.mc.demo_modalities:
            n = int(params["demo_image_comp"]["pos"].shape[0])  # trained with this many demo frames (GOAL.md 7)
            if n != self.mc.demo_frames:
                logger.info(f"checkpoint has {n} demo frames (config {self.mc.demo_frames})")
                self.mc = dataclasses.replace(self.mc, demo_frames=n)
        model = self.mc.load(params)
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
        mode, mc = self.demo_mode, self.mc
        if mode in ("human", "human_mismatch"):
            s, t = (suite, suite_task_id) if mode == "human" else self.tasks.paired_task(suite, suite_task_id)
            path = f"{self.cfg.ego_frames_dir}/{s}/task{t:02d}/demo_{self.demo_index:02d}.npz"
            d = _data.human_demo_arrays(path, mc.demo_frames)
            self.demo_info = {"mode": mode, "demo_index": self.demo_index, "ego_video": f"{s}/task{t:02d}/demo_{self.demo_index:02d}",
                              "file": path, "frames": mc.demo_frames}
        elif mode in ("robot_video", "robot_video_mismatch"):
            ep_idx = self.tasks.demo_episode(suite, suite_task_id, "task" if mode == "robot_video" else "mismatch")
            ep = _data.find_episode(self.tasks.data_dir, ep_idx)
            d = _data.robot_video_demo_arrays(ep, mc.demo_frames)
            self.demo_info = {"mode": mode, "lerobot_episode": ep_idx, "camera": "top_image", "frames": mc.demo_frames,
                              "episode_dir": str(ep.path)}
        else:
            ep_idx = self.tasks.demo_episode(suite, suite_task_id, mode)
            if ep_idx is None:
                d = _data.empty_demo(mc.demo_frames, mc.demo_steps, cameras=tuple(mc.demo_cameras),
                                     modalities=tuple(mc.demo_modalities))
            else:
                ep = _data.find_episode(self.tasks.data_dir, ep_idx)
                d = _data.demo_arrays(ep, self.norm_stats, frames=mc.demo_frames, steps=mc.demo_steps,
                                      full=mode == "full")
            self.demo_info = {"mode": mode, "lerobot_episode": ep_idx,
                              "frames": int(d["demo_state"].shape[0]) if mode == "full" else mc.demo_frames}
        self.demo_info["no_prompt"] = bool(self.no_prompt)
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
