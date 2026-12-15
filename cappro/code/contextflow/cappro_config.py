"""Training configs of the cappro task (GOAL.md 6). Recipe = B0's (contextflow.config "b0"): batch 32, 30k steps,
AdamW (openpi defaults: b1 0.9, b2 0.95, weight decay 1e-10, gradient clipping 1.0), cosine schedule (warmup 1,000,
2.5e-5 -> 2.5e-6 at step 30k), no EMA, seed 42; the 36 training tasks of the text split, the libero4 data and
normalisation statistics of B0. Checkpoints every 2,000 steps under $CP/checkpoints/<name>/<exp_name>/<step>, the latest
plus every 10,000 (10000, 20000) kept, 29999 written at the end.

  cappro_l36         CapPro (contextflow.cappro_model.cappro_model): human video + phase captions (weight 0.1)
  pi05lora_l36       the same model class and LoRA variants without video and caption branches
  cappro_l36_nocap   cappro_l36 with caption_loss_weight = 0 (T2)
  debug_cappro / debug_pi05lora   CPU unit-test configs (dummy Gemma sizes; SigLIP keeps its real size)
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib

import flax.nnx as nnx

from contextflow import cappro_model
from openpi.models import pi0_config
from openpi.training import optimizer as _optimizer

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")
PI05_BASE = f"{SHARED_ROOT}/models/pi05_base/params"


@dataclasses.dataclass(frozen=True)
class CapproTrainConfig:
    name: str
    model: pi0_config.Pi0Config
    init_params: str | None = PI05_BASE  # None: random init (debug only)
    split: str = "text"
    data_dir: str = f"{CF_ROOT}/data/libero4"
    norm_stats_dir: str = f"{CF_ROOT}/data"
    asset_id: str = "libero4"
    bank_root: str = f"{CP_ROOT}/data/support_bank"
    caption_dir: str = f"{CP_ROOT}/data/captions"
    phases_path: str = f"{CP_ROOT}/data/phases/phases.json"
    exp_name: str = "run"
    checkpoint_base_dir: str = f"{CP_ROOT}/checkpoints"
    batch_size: int = 32
    num_train_steps: int = 30_000
    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(
        default_factory=lambda: _optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30_000,
                                                               decay_lr=2.5e-6))
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = None
    fsdp_devices: int = 1
    seed: int = 42
    num_workers: int = 16
    log_interval: int = 50
    save_interval: int = 2000
    keep_period: int | None = 10_000
    overwrite: bool = False
    resume: bool = False
    task_limit: int | None = None  # smoke tests: only the first n training tasks

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def freeze_filter(self) -> nnx.filterlib.Filter:
        return self.model.get_freeze_filter()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    @property
    def use_video(self) -> bool:
        return bool(self.model.use_support_context)

    @property
    def use_captions(self) -> bool:
        return bool(self.model.use_caption_supervision)

    def splits(self) -> dict:
        return json.load(open(f"{CF_ROOT}/data/splits.json"))

    def train_task_ids(self) -> list[int]:
        """Converted-data task ids (100 + LeRobot task_index), the order of contextflow.config.TrainConfig."""
        ids = [100 + i for i in self.splits()[f"{self.split}_train_task_indices"]]
        return ids[: self.task_limit] if self.task_limit else ids


def _debug_model(**kw) -> pi0_config.Pi0Config:
    return cappro_model.cappro_model(paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=5,
                                     max_token_len=64, caption_max_len=24, **kw)


_DEBUG = dict(init_params=None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1, save_interval=100,
              keep_period=None, overwrite=True, task_limit=2)

_CONFIGS = {
    "cappro_l36": CapproTrainConfig("cappro_l36", cappro_model.cappro_model()),
    "pi05lora_l36": CapproTrainConfig("pi05lora_l36", cappro_model.baseline_model()),
    "cappro_l36_nocap": CapproTrainConfig("cappro_l36_nocap", cappro_model.nocap_model()),
    "debug_cappro": CapproTrainConfig("debug_cappro", _debug_model(), **_DEBUG),
    "debug_pi05lora": CapproTrainConfig(
        "debug_pi05lora", _debug_model(use_support_context=False, use_caption_supervision=False), **_DEBUG),
}


def get_config(name: str) -> CapproTrainConfig:
    return _CONFIGS[name]


def names() -> list[str]:
    return list(_CONFIGS)
