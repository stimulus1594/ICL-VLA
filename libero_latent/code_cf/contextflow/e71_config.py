"""E7.1 training configs (libero_latent GOAL_e71.md section 1.2), kept out of contextflow/config.py so that the original
configs and config.py itself stay unchanged (contextflow/tests/test_demo_swap.py compares config.py with ce84a63).

Importing this module adds e71_h, e71_nh and the CPU debug configs debug_e71 / debug_e71_b0 to config._CONFIGS, so
config.get_config finds them (contextflow.train, contextflow.history and the tests import it).

  e71_h / e71_nh  B0's model plus the three context compressors (use_demo=True, ctx_init="pretrained": without it
                  merge_pretrained would skip the LLM layers), initialised from B0 step 29999, batch 32, 10k steps,
                  cosine 500 warmup 2.5e-5 -> 2.5e-6, AdamW as B0, seed 42, no EMA, checkpoints at steps 5000 and
                  9999 only, under libero_latent/outputs/checkpoints; data: contextflow.e71_data (E0.4 attempts +
                  libero4). The two differ only in e71_history (H: a failed attempt of the same scene as context; NH:
                  the context is always empty).
"""

from __future__ import annotations

import dataclasses
import os

from contextflow import config as _config
from contextflow.model import ContextFlowConfig
from openpi.training import optimizer as _optimizer

LL_ROOT = os.environ.get("LL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/libero_latent")
B0_PARAMS = f"{_config.CF_ROOT}/outputs/checkpoints/b0/run/29999/params"


@dataclasses.dataclass(frozen=True)
class E71TrainConfig(_config.TrainConfig):
    e71_dir: str | None = None  # data/e71 written by libero_latent/lib/e71_data.py
    e71_history: bool = True  # H: failed attempt of the same scene as context; False (NH): context always empty


# B0's model (config._B0_MODEL) plus the context compressors
E71_MODEL = dataclasses.replace(_config._B0_MODEL, use_demo=True, ctx_init="pretrained")


def _e71(name: str, history: bool) -> E71TrainConfig:
    return E71TrainConfig(
        name, E71_MODEL, B0_PARAMS, batch_size=32, num_train_steps=10_000,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6),
        save_interval=5000, keep_period=5000, checkpoint_base_dir=f"{LL_ROOT}/outputs/checkpoints",
        e71_dir=f"{LL_ROOT}/data/e71", e71_history=history,
    )


def _debug_model(use_demo: bool) -> ContextFlowConfig:
    """Tiny fp32 models for the CPU tests: E7.1's structure (use_demo=True) and B0's (use_demo=False)."""
    return ContextFlowConfig(use_demo=use_demo, ctx_init="pretrained", paligemma_variant="dummy",
                             action_expert_variant="dummy", freeze_siglip=False, action_horizon=5, dtype="float32",
                             num_queries=4, comp_width=32, comp_heads=2, img_layers=1, vec_layers=1)


CONFIGS = {
    "e71_h": _e71("e71_h", True),
    "e71_nh": _e71("e71_nh", False),
    "debug_e71": E71TrainConfig(
        "debug_e71", _debug_model(True), None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1,
        save_interval=100, keep_period=None, overwrite=True, task_limit=2,
    ),
    "debug_e71_b0": E71TrainConfig(
        "debug_e71_b0", _debug_model(False), None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1,
        save_interval=100, keep_period=None, overwrite=True, task_limit=2,
    ),
}

for _name, _cfg in CONFIGS.items():
    if _config._CONFIGS.get(_name, _cfg) is not _cfg:
        raise RuntimeError(f"config {_name} already defined in contextflow/config.py")
    _config._CONFIGS[_name] = _cfg
