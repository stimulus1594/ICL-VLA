"""Evaluation policy for CapPro and the LoRA baseline (cappro GOAL.md 7), used by libero_icl.eval_libero
(--policy cappro) and contextflow.vid_eval (same conditions and protocol as video_icl).

demo modes (--demo, --demo_index):
  human           the task's LIBERO-Ego video demo_<demo_index> (00 unless h7) from the support bank
  human_mismatch  demo_00 of the paired held-out task (splits.json mismatch: S1<->S2, O1<->O2)
  none            the released make_null_video_support: 8 black frames, support_image_mask all False
                  (for a model without video, e.g. pi05lora_l36: no support fields at all)
`no_prompt` replaces the instruction by "" (the discretised state stays in the prompt, as in video_icl).
The video is loaded once per task (set_task); every call runs the released Pi0.sample_actions on the current
observation (B0's format, contextflow.cappro_model) with the support fields attached by the released
attach_video_support. chunk_progress is set to 0: the model never reads it (include_chunk_progress=False on both
paths of the released pi0.py; tested in contextflow/tests/test_cappro.py). Parameters are restored in bfloat16, as
the released create_trained_policy does.
"""

from __future__ import annotations

import json
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import cappro_config as _config
from contextflow import data as _data
from contextflow.cappro_model import robot_observation
from contextflow.policy import TaskInfo
from openpi.models import model as _model
from openpi.models import tokenizer as _tokenizer
from openpi.policies import support_video as _support_video
from openpi.shared import nnx_utils

logger = logging.getLogger(__name__)
MODES = ("human", "human_mismatch", "none")
TASK_CONFIG, VIEW = "libero", "ego"


class CapproPolicy:
    def __init__(self, config_name: str, checkpoint_dir: str, *, demo: str = "human", no_prompt: bool = False,
                 num_steps: int = 10, seed: int = 0, demo_index: int = 0):
        cfg = _config.get_config(config_name)
        self.cfg, self.mc = cfg, cfg.model
        assert demo in MODES, demo
        assert self.mc.use_support_context or demo == "none", f"--demo {demo} needs a model with video ({config_name})"
        assert demo_index == 0 or demo == "human", "--demo_index goes with --demo human"
        self.demo_mode, self.no_prompt, self.num_steps, self.demo_index = demo, no_prompt, num_steps, demo_index
        logger.info(f"loading {checkpoint_dir}")
        model = self.mc.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        self._sample = nnx_utils.module_jit(model.sample_actions)
        self._rng = jax.random.key(seed)
        self.norm_stats = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        self.tok = _tokenizer.PaligemmaTokenizer(self.mc.max_token_len)
        self.bank = _support_video.SupportVideoBank(cfg.bank_root, num_frames=self.mc.num_support_frames)
        self.tasks = TaskInfo()
        self.support = None
        self.demo_info = None
        self.infer_seconds: list[float] = []

    def set_task(self, suite: str, suite_task_id: int) -> None:
        """Select the support video for the task about to be evaluated."""
        mode = self.demo_mode
        if not self.mc.use_support_context:
            self.support = None
            self.demo_info = {"mode": "none", "video": None, "no_prompt": bool(self.no_prompt),
                              "note": "model without video (use_support_context=False)"}
            return
        if mode == "none":
            self.support = _support_video.make_null_video_support(num_frames=self.mc.num_support_frames)
            self.demo_info = {"mode": "none", "video": None, "support": "make_null_video_support (black frames, mask False)"}
        else:
            s, t = (suite, suite_task_id) if mode == "human" else self.tasks.paired_task(suite, suite_task_id)
            k = self.demo_index if mode == "human" else 0
            task, sid = f"{s}_task{t:02d}", f"demo_{k:02d}"
            self.support = self.bank.load(task, TASK_CONFIG, sid, VIEW)
            path = self.bank.root / "human" / task / TASK_CONFIG / sid / VIEW
            self.demo_info = {"mode": mode, "demo_index": k, "ego_video": f"{s}/task{t:02d}/{sid}",
                              "file": str(path / "frames.npy"), "frames": int(self.mc.num_support_frames),
                              "progress": [float(x) for x in self.support["support_frame_progress"]],
                              "acting_hand": json.loads((path / "meta.json").read_text())["acting_hand"]}
        self.demo_info["no_prompt"] = bool(self.no_prompt)
        logger.info(f"task {suite}/{suite_task_id}: support {self.demo_info}")

    def observation(self, image, wrist_image, state, prompt) -> dict:
        state_n = _data.quantile_normalize(np.asarray(state, np.float32), self.norm_stats["state"])
        tokens, mask = self.tok.tokenize("" if self.no_prompt else prompt, state_n)
        obs = robot_observation(np.asarray(image), np.asarray(wrist_image), state_n, tokens, mask, self.mc.action_dim)
        if self.support is not None:
            obs = _support_video.attach_video_support(obs, self.support, chunk_progress=0.0)
        return obs

    def infer(self, image, wrist_image, state, prompt):
        obs = self.observation(image, wrist_image, state, prompt)
        batch = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], obs))
        self._rng, rng = jax.random.split(self._rng)
        t0 = time.time()
        actions_n = np.asarray(self._sample(rng, batch, num_steps=self.num_steps))[0]
        self.infer_seconds.append(time.time() - t0)
        return _data.quantile_unnormalize(actions_n[:, :7], self.norm_stats["actions"]), {}
