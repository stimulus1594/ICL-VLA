"""Evaluation policy for ContextFlow-pi0.5 and the pi0.5 baselines (B0/B1).

The demo block's KV cache is computed once per task (set_task) and reused for every inference call.

demo modes (6.3 of the task book):
  task      the A8 demonstration of the evaluated task                    (c1)
  none      all demo tokens masked                                         (c2)
  mismatch  A8 demonstration of the paired held-out task (splits.json)     (c3)
  full      A8 demonstration, every frame / step (no down-sampling)        (c5)
  other     the second-smallest episode of the same task                   (c6)
`no_prompt` replaces the instruction by an empty string (c4).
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
ROOT = "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot"  # ctx_index: LeRobot meta/ of the new shared directory (GOAL.md section 2)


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
        """LeRobot episode_index of the demonstration for this task and mode (None for 'none'); mode 'from:<suite>:<id>'
        gives the A8 demonstration of that other task (relayout's scene-versus-demonstration probe)."""
        if mode.startswith("from:"):
            _, s, tid = mode.split(":")
            return sorted(self.episodes[self.task_index(s, int(tid))])[0]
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
                 num_steps: int = 10, seed: int = 0):
        cfg = _config.get_config(config_name)
        self.cfg, self.mc = cfg, cfg.model
        self.demo_mode, self.no_prompt, self.num_steps = demo, no_prompt, num_steps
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
        if ep_idx is None:
            d = _data.empty_demo(self.mc.demo_frames, self.mc.demo_steps)
        else:
            ep = _data.find_episode(self.tasks.data_dir, ep_idx)
            d = _data.demo_arrays(ep, self.norm_stats, frames=self.mc.demo_frames, steps=self.mc.demo_steps,
                                  full=self.demo_mode == "full")
        self.demo_info = {"mode": self.demo_mode, "lerobot_episode": ep_idx,
                          "frames": int(d["demo_state"].shape[0]) if self.demo_mode == "full" else self.mc.demo_frames}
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


DEMO_PARTS = ("images", "state", "actions")  # demonstration parts that can be swapped (demo_swap's flags)


class CtxIndexPolicy(ContextFlowPolicy):
    """ctx_index (GOAL.md sections 3.3 and 3.4): ContextFlowPolicy with the demonstration index of its training config
    (TrainConfig.demo_index, contextflow.ctx_index) and a test-time alignment signal.

      U, K   static: the demonstration arrays and their KV cache are computed once per task (set_task), as in
             ContextFlowPolicy; force_recompute=True re-takes the arrays and recomputes the cache at every inference (G2)
      L, GL  dynamic: at every inference the arrays are re-taken around the alignment position j and the demonstration
             KV cache is recomputed (model.demo_cache) and passed to sample_actions
    align: phase (section 3.2, the training rule), time (j = min(t, L - 1)), state (relayout.replay_policy's rule:
    nearest EE position + finger opening in [j_prev, j_prev + 20]), vis (DINOv2 top-image features of
    libero_icl.dinov2, L2-nearest frame over the whole demonstration). Only L / GL use j; U / K record it as a diagnostic.
    Part swap (demo_images / demo_state / demo_actions = mismatch): that part comes from the paired held-out task's A8
    demonstration, indexed on its own episode (U: its uniform frames / steps; K: its own key frames; L / GL: the same
    (q, t - tau_q) mapped onto its own segments, so only with phase alignment).
    Per inference the info (eval_libero saves it in trials[i].retrieval) has: t_pol (steps since the first inference),
    phase q, tau, j, j_phase, the gripper signs executed since the last inference, EE position, finger opening, timings.
    reset() (eval_libero calls it before every trial) clears the history, phase and j; the random key carries over
    across trials and tasks as in ContextFlowPolicy.
    """

    def __init__(self, config_name, checkpoint_dir: str | None, *, demo: str = "task", no_prompt: bool = False,
                 num_steps: int = 10, seed: int = 0, align: str = "phase", replan_steps: int = 5,
                 force_recompute: bool = False, demo_images: str = "task", demo_state: str = "task",
                 demo_actions: str = "task", model=None):
        from contextflow import ctx_index as _ci

        if model is None:
            super().__init__(config_name, checkpoint_dir, demo=demo, no_prompt=no_prompt, num_steps=num_steps, seed=seed)
        else:  # unit tests: a given model (random weights) instead of a checkpoint; the parent's attributes otherwise
            cfg = config_name if isinstance(config_name, _config.TrainConfig) else _config.get_config(config_name)
            self.cfg, self.mc = cfg, cfg.model
            self.demo_mode, self.no_prompt, self.num_steps = demo, no_prompt, num_steps
            self._sample = nnx_utils.module_jit(model.sample_actions)
            self._demo_cache = nnx_utils.module_jit(model.demo_cache)
            self._rng = jax.random.key(seed)
            self.norm_stats = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
            self.transform = _data.CFTransform(self.norm_stats, self.mc.max_token_len, self.mc.action_dim,
                                               self.mc.continuous_state)
            self.tasks = TaskInfo()
            self.cache = None
            self.demo_info = None
        assert self.mc.use_demo, "ctxindex needs a model with a demonstration"
        self.index = self.cfg.demo_index
        if self.index not in _ci.INDICES:
            raise ValueError(f"unknown demonstration index {self.index!r}")
        if (self.mc.demo_frames, self.mc.demo_steps) != _ci.SIZES[self.index]:
            raise ValueError(f"index {self.index} needs {_ci.SIZES[self.index]} frames / steps, the model has "
                             f"{(self.mc.demo_frames, self.mc.demo_steps)}")
        if align not in _ci.ALIGNS:
            raise ValueError(f"unknown alignment {align!r}")
        self.align, self.replan_steps, self.force_recompute = align, replan_steps, bool(force_recompute)
        self.dynamic = _ci.needs_alignment(self.index)
        self.parts = {"images": demo_images, "state": demo_state, "actions": demo_actions}
        if any(v not in ("task", "mismatch") for v in self.parts.values()):
            raise ValueError(f"demo parts must be 'task' or 'mismatch': {self.parts}")
        swapped = any(v != "task" for v in self.parts.values())
        if swapped and demo != "task":
            raise ValueError(f"swapping demo parts {self.parts} needs demo mode 'task', not {demo!r}")
        if swapped and self.dynamic and align != "phase":
            raise ValueError("swapped parts of a dynamic index are mapped by phase; use align phase")
        if demo in ("none", "full"):
            raise ValueError(f"ctxindex takes a demonstration with content, not demo mode {demo!r}")
        self.tracker = _ci.PhaseTracker(replan_steps)
        self._dino = None
        self.src = {}
        self.reset()

    # -- demonstration
    def set_task(self, suite: str, suite_task_id: int) -> None:
        import time as _time

        from contextflow import ctx_index as _ci

        t0 = _time.perf_counter()
        eps = {"task": self.tasks.demo_episode(suite, suite_task_id, self.demo_mode)}
        if "mismatch" in self.parts.values():
            eps["mismatch"] = self.tasks.demo_episode(suite, suite_task_id, "mismatch")
        self.src = {}
        for m, e in eps.items():
            ep = _data.find_episode(self.tasks.data_dir, e)
            arr = {k: np.asarray(ep.load(k)) for k in ("top_image", "wrist_image", "state", "actions")}
            self.src[m] = {"episode": e, "arrays": arr, "seg": _ci.segment_demo(arr["actions"], arr["state"])}
        self.seg = self.src["task"]["seg"]
        self.length = self.seg.length
        if self.align == "vis":
            self._vis_setup()
        static_idx = None
        self.cache, self.static_d = None, None
        if not self.dynamic:
            self.static_d, static_idx = self._build(None)
            self.cache = self._cache_of(self.static_d)
        self.demo_info = {"mode": self.demo_mode, "lerobot_episode": eps["task"], "frames": self.mc.demo_frames,
                          "steps": self.mc.demo_steps, "index": self.index, "align": self.align,
                          "dynamic": self.dynamic, "force_recompute": self.force_recompute,
                          "replan_steps": self.replan_steps, "parts": dict(self.parts),
                          "part_episodes": {p: eps[m] for p, m in self.parts.items()},
                          "segments": {m: s["seg"].to_json() for m, s in self.src.items()},
                          "static_indices": static_idx, "set_task_seconds": round(_time.perf_counter() - t0, 3)}
        logger.info(f"task {suite}/{suite_task_id}: demo {self.demo_info}")

    def _build(self, j_src: dict | None) -> tuple[dict, dict]:
        """Model demonstration inputs for alignment positions j_src = {'task': j, 'mismatch': j'} (None: static index)
        -> (inputs, raw frame / step indices per source episode)."""
        from contextflow import ctx_index as _ci

        per = {}
        for m in dict.fromkeys(self.parts.values()):
            s = self.src[m]
            per[m] = _ci.index_arrays(s["arrays"], self.index, j=None if j_src is None else j_src[m], seg=s["seg"])
        a = {"top_image": per[self.parts["images"]]["top_image"], "wrist_image": per[self.parts["images"]]["wrist_image"],
             "state": per[self.parts["state"]]["state"], "actions": per[self.parts["actions"]]["actions"]}
        idx = {m: {"frames": [int(x) for x in v["frames"]], "steps": [int(v["steps"][0]), int(v["steps"][-1])]}
               for m, v in per.items()}
        return _data.index_demo(a, self.norm_stats), idx

    def _cache_of(self, d: dict):
        obs = CFObservation.from_dict({
            "image": None, "image_mask": None, "tokens": None, "token_mask": None,
            **jax.tree.map(lambda x: jnp.asarray(x)[None], d),
        })
        return self._demo_cache(obs)

    def _vis_setup(self) -> None:
        import torch

        from libero_icl import dinov2

        if self._dino is None:
            self._dino = dinov2.load_dinov2("cuda" if torch.cuda.is_available() else "cpu")
        self.vis_feats = self.vis_embed(self.src["task"]["arrays"]["top_image"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vis_embed(self, images) -> np.ndarray:
        """DINOv2 features (libero_icl.dinov2.embed_batched, unchanged) of uint8 [n, 224, 224, 3] images."""
        from libero_icl import dinov2

        return dinov2.embed_batched(np.asarray(images), self._dino)

    # -- trials
    def reset(self) -> None:
        self.tracker.reset()
        self.j_prev = 0

    def align_position(self, image, state) -> tuple[int, int, dict]:
        """Book the history, then -> (t, j, diagnostics) for the current inference."""
        from contextflow import ctx_index as _ci

        t = self.tracker.observe(state)
        ph = self.tracker.phase()
        j_phase = _ci.phase_position(self.seg, ph.q, ph.tau, t)
        diag = {"q": ph.q, "tau": ph.tau, "j_phase": j_phase}
        if self.align == "phase":
            j = j_phase
        elif self.align == "time":
            j = min(t, self.length - 1)
        elif self.align == "state":
            j, d = _ci.state_position(self.src["task"]["arrays"]["state"], state, self.j_prev)
            diag["state_dist"] = round(d, 5)
        else:
            f = self.vis_embed(np.asarray(image)[None])[0]
            dist = np.linalg.norm(self.vis_feats - f[None], axis=1)
            j = int(np.argmin(dist))
            diag["vis_dist"] = round(float(dist[j]), 3)
        self.j_prev = j
        if "mismatch" in self.src and self.dynamic:
            diag["j_mismatch"] = _ci.map_phase(self.src["mismatch"]["seg"], ph.q, ph.tau, t)
        return t, j, diag

    def infer(self, image, wrist_image, state, prompt):
        import time as _time

        t_start = _time.perf_counter()
        t, j, diag = self.align_position(image, state)
        t_cache = None
        if self.dynamic or self.force_recompute:
            j_src = None if not self.dynamic else {"task": j, **({"mismatch": diag["j_mismatch"]} if "j_mismatch" in diag else {})}
            d, _ = self._build(j_src)
            tc = _time.perf_counter()
            cache = jax.block_until_ready(self._cache_of(d))
            t_cache = round(1000 * (_time.perf_counter() - tc), 2)
        else:
            cache = self.cache
        cur = self.transform.current(image, wrist_image, state, "" if self.no_prompt else prompt)
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None], cur)
        obs = CFObservation.from_dict(batch)
        self._rng, rng = jax.random.split(self._rng)
        actions_n = np.asarray(self._sample(rng, obs, num_steps=self.num_steps, cache=cache))[0]
        actions = _data.quantile_unnormalize(actions_n[:, :7], self.norm_stats["actions"])
        self.tracker.returned(actions)
        s = np.asarray(state, dtype=np.float64)
        info = {"t_pol": t, "j": int(j), **diag, "g": self.tracker.signs[-self.replan_steps:] if t > 0 else [],
                "eef": [round(float(x), 5) for x in s[:3]], "grip": round(float(s[6] - s[7]), 5),
                "infer_ms": round(1000 * (_time.perf_counter() - t_start), 2), "cache_ms": t_cache}
        return actions, info
