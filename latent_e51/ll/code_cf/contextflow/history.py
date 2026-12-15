"""E7.1 (libero_latent GOAL_e71.md): one earlier attempt of the same scene as ContextFlow's context.

attempt_context() is the one function that turns "the arrays of one attempt" into the model's demo inputs. Training
(contextflow.e71_data, the stored failed attempts of E0.4) and inference (HistoryPolicy.set_history_arrays, the arrays
the libero_latent runner recorded during the earlier attempts) both call it. It is ContextFlow's demo format, exactly
as contextflow.data.demo_arrays builds it from an episode: 8 frames x 2 cameras at uniform_indices(T, 8), state and
executed actions resampled to 128 steps at uniform_indices(T, 128), quantile-normalised with B0's statistics.

An attempt is a dict
  top, wrist    uint8 [N, 224, 224, 3]: the policy's camera inputs (common.obs_to_images), either at every policy step
                (N = T) or only at the frames the context uses (frame_index = uniform_indices(T, 8), N = 8)
  state         [T, 8]  the policy's state input at every policy step (common.obs_to_state)
  actions       [T, 7]  the action at every policy step: the command handed to env.step (E7.1: the executed action,
                        the same thing without an L2 rotation; E5.1: before the rotation, see below)
  frame_index   optional [N]: the policy steps of top / wrist (missing or None: every step)
  success       optional bool (HistoryPolicy uses the most recent attempt with success False)
state and actions are cast to float32 first (what the stored episodes hold), so float64 records of the runner give
the same context as the float32 files.

HistoryPolicy is ContextFlowPolicy with demo mode "history" (eval_libero --demo history): set_task sets the empty
context; set_history_arrays(attempts) sets the context to the most recent failed attempt of the list, or to the empty
context if there is none, and recomputes the demo KV cache. The runner calls it before every attempt. E5.1:
set_context_arrays(attempt) sets the context to the given attempt whatever its outcome (None: empty), for the runner's
--context_bank controls. The actions of an attempt are the commands the policy side handed to env.step (for the L2
scenes of E5.1 before the env's rotation; without a rotation they are the executed actions).
"""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import data as _data
from contextflow import e51_config as _e51_config  # noqa: F401  (registers e51_h / e51_nh for get_config)
from contextflow import e71_config as _e71_config  # noqa: F401  (registers e71_h / e71_nh for get_config)
from contextflow.model import CFObservation
from contextflow.policy import ContextFlowPolicy

logger = logging.getLogger(__name__)
CAMS = {"base_0_rgb": "top", "left_wrist_0_rgb": "wrist"}


def attempt_frames(attempt: dict, frames: int = 8) -> dict[str, np.ndarray]:
    """camera -> the attempt's frames at uniform_indices(T, frames) (T = number of policy steps)."""
    T = len(attempt["state"])
    if T < 1 or len(attempt["actions"]) != T:
        raise ValueError(f"attempt with {T} states and {len(attempt['actions'])} actions")
    fi = _data.uniform_indices(T, frames)
    have = attempt.get("frame_index")
    out = {}
    for cam, key in CAMS.items():
        img = np.asarray(attempt[key])
        if have is None:
            if len(img) != T:
                raise ValueError(f"{key}: {len(img)} frames for {T} steps and no frame_index")
            out[cam] = img[fi]
        else:
            # stored frames: exactly the frames at uniform_indices(T, frames), in that order
            if len(img) != len(fi) or not np.array_equal(np.asarray(have, dtype=np.int64), fi):
                raise ValueError(f"{key}: stored frames at {list(have)} are not uniform_indices({T}, {frames})")
            out[cam] = img
    return out


def attempt_context(attempt: dict, norm_stats, *, frames: int = 8, steps: int = 128) -> dict:
    """Demo inputs (demo_images, demo_state, demo_actions, demo_mask) of one attempt; see the module docstring."""
    T = len(attempt["state"])
    si = _data.uniform_indices(T, steps)
    state = np.asarray(attempt["state"], dtype=np.float32)[si]
    actions = np.asarray(attempt["actions"], dtype=np.float32)[si][:, :7]
    return {
        "demo_images": attempt_frames(attempt, frames),
        "demo_state": _data.quantile_normalize(state, norm_stats["state"]),
        "demo_actions": _data.quantile_normalize(actions, norm_stats["actions"]),
        "demo_mask": np.bool_(True),
    }


def last_failure(attempts: list[dict]) -> dict | None:
    """The most recent attempt with success False (attempts in order), or None."""
    return next((a for a in reversed(list(attempts)) if not a.get("success", False)), None)


class HistoryPolicy(ContextFlowPolicy):
    """ContextFlowPolicy, demo mode "history" (see the module docstring)."""

    def __init__(self, config_name: str, checkpoint_dir: str, **kw):
        kw["demo"] = "history"
        super().__init__(config_name, checkpoint_dir, **kw)
        if not self.mc.use_demo:
            raise ValueError(f"--demo history needs a model with a context ({config_name} has use_demo=False)")
        self.history_info = None

    def _set_context(self, d: dict, info: dict) -> None:
        obs = CFObservation.from_dict({
            "image": None, "image_mask": None, "tokens": None, "token_mask": None,
            **jax.tree.map(lambda x: jnp.asarray(x)[None], d),
        })
        self.cache = self._demo_cache(obs)
        self.history_info = info
        self.demo_info = {"mode": "history", **info}

    def empty_context(self) -> dict:
        return _data.empty_demo(self.mc.demo_frames, self.mc.demo_steps)

    def set_task(self, suite: str, suite_task_id: int) -> None:
        self._set_context(self.empty_context(), {"context_attempt": None, "context_branch": None, "context_steps": None})
        logger.info(f"task {suite}/{suite_task_id}: history mode, empty context")

    def set_history_arrays(self, attempts: list[dict]) -> None:
        a = last_failure(attempts)
        if a is None:
            self._set_context(self.empty_context(), {"context_attempt": None, "context_branch": None,
                                                     "context_steps": None})
            return
        d = attempt_context(a, self.norm_stats, frames=self.mc.demo_frames, steps=self.mc.demo_steps)
        self._set_context(d, {"context_attempt": a.get("attempt"), "context_branch": a.get("branch"),
                              "context_steps": int(len(a["state"]))})

    def set_context_arrays(self, attempt: dict | None) -> None:
        """E5.1 controls (the runner's --context_bank, latent_e51/GOAL_train.md section 1.7): the context is the given
        attempt whatever its outcome (set_history_arrays only ever takes a failure, so a successful attempt can only
        get in here); None gives the empty context. history_info says the context came from the bank."""
        if attempt is None:
            self._set_context(self.empty_context(), {"context_attempt": None, "context_branch": None,
                                                     "context_steps": None, "context_source": "bank"})
            return
        d = attempt_context(attempt, self.norm_stats, frames=self.mc.demo_frames, steps=self.mc.demo_steps)
        self._set_context(d, {"context_attempt": attempt.get("attempt"), "context_branch": attempt.get("branch"),
                              "context_steps": int(len(attempt["state"])), "context_source": "bank"})
