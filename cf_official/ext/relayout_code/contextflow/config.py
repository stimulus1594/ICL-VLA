"""Training configs: ContextFlow-pi0.5 (variants A/B), the pi0.5 baselines B0/B1 and tiny debug configs."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib

import flax.nnx as nnx

from contextflow.model import ContextFlowConfig
from openpi.training import optimizer as _optimizer

CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")
PI05_BASE = f"{SHARED_ROOT}/models/pi05_base/params"
RL_ROOT = os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout")


@dataclasses.dataclass(frozen=True)
class ConstantSchedule(_optimizer.LRScheduleConfig):
    lr: float = 2.5e-5

    def create(self):
        import optax

        return optax.constant_schedule(self.lr)


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    name: str
    model: ContextFlowConfig
    init_params: str | None  # None: random init (debug only)
    split: str = "text"  # "text" (36 training tasks) or "strict" (35)
    data_dir: str = f"{CF_ROOT}/data/libero4"
    norm_stats_dir: str = f"{CF_ROOT}/data"
    asset_id: str = "libero4"
    exp_name: str = "run"
    checkpoint_base_dir: str = f"{CF_ROOT}/outputs/checkpoints"
    batch_size: int = 32
    num_train_steps: int = 20_000
    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(
        default_factory=lambda: _optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=20_000, decay_lr=2.5e-6)
    )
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
    b1_task: str | None = None  # fine-tune on the A8 demonstration of this held-out task (S1/S2/O1/O2)
    # relayout (relayout/data.py): re-arranged demos and the context pairing rule; None = CFDataset as before
    relayout_dir: str | None = None
    pairing: str = "native"  # native | coupled | decoupled
    relayout_share: float = 0.5  # share of the target frames of a re-arranged task that come from re-arranged demos
    native_context: float = 0.5  # decoupled, re-arranged target: probability that the context is a native demo
    appearance_dir: str | None = None  # relayout.gen_app appearance groups (decoupled pairs within a group, empty prompt)
    appearance_share: float = 0.0  # share of the targets of a task with appearance groups that come from them

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def freeze_filter(self) -> nnx.filterlib.Filter:
        return self.model.get_freeze_filter()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def splits(self) -> dict:
        return json.load(open(f"{CF_ROOT}/data/splits.json"))

    def train_task_ids(self) -> list[int]:
        """Converted-data task ids (100 + LeRobot task_index)."""
        if self.b1_task is not None:
            return [100 + self.splits()["held_out"][self.b1_task]["task_index"]]
        ids = [100 + i for i in self.splits()[f"{self.split}_train_task_indices"]]
        return ids[: self.task_limit] if self.task_limit else ids


def _cf(variant: str) -> ContextFlowConfig:
    return ContextFlowConfig(use_demo=True, ctx_init="random" if variant == "A" else "pretrained")


def _cf_paper() -> ContextFlowConfig:
    """CF-A' (closer to the paper): continuous state token in the action expert, SigLIP fine-tuned, context expert with
    MLP 4096 (~0.6B) and random init."""
    return ContextFlowConfig(use_demo=True, ctx_init="random", paligemma_variant="gemma_2b_mlp4096",
                             continuous_state=True, freeze_siglip=False)


_B0_MODEL = ContextFlowConfig(use_demo=False, action_expert_variant="gemma_300m", freeze_siglip=False)

_CONFIGS = {
    "cf_a": TrainConfig("cf_a", _cf("A"), PI05_BASE),
    "cf_b": TrainConfig("cf_b", _cf("B"), PI05_BASE),
    # EMA experiment: identical to cf_a / cf_b (same seed, data order, schedule) plus an EMA of the trainable weights
    "cf_a_ema": TrainConfig("cf_a_ema", _cf("A"), PI05_BASE, ema_decay=0.999),
    "cf_b_ema": TrainConfig("cf_b_ema", _cf("B"), PI05_BASE, ema_decay=0.999),
    "cf_b_strict": TrainConfig("cf_b_strict", _cf("B"), PI05_BASE, split="strict"),
    "b0": TrainConfig(
        "b0", _B0_MODEL, PI05_BASE, num_train_steps=30_000,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30_000, decay_lr=2.5e-6),
    ),
    "b0_strict": TrainConfig(
        "b0_strict", _B0_MODEL, PI05_BASE, num_train_steps=30_000, split="strict",
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30_000, decay_lr=2.5e-6),
    ),
    # B1: from the B0 checkpoint (set --init_params), one demonstration, 100 steps, batch 2, constant lr.
    "b1": TrainConfig(
        "b1", _B0_MODEL, None, num_train_steps=100, batch_size=2, lr_schedule=ConstantSchedule(2.5e-5),
        num_workers=2, log_interval=10, save_interval=100, keep_period=None,
    ),
    # B1 with the paper's learning rate (2.5e-6)
    "b1_paper": TrainConfig(
        "b1_paper", _B0_MODEL, None, num_train_steps=100, batch_size=2, lr_schedule=ConstantSchedule(2.5e-6),
        num_workers=2, log_interval=10, save_interval=100, keep_period=None,
    ),
    "cf_a2": TrainConfig("cf_a2", _cf_paper(), PI05_BASE),
    # ablation of cf_a2: the whole action expert is trained (no LoRA), so that it can learn to read the new state token
    "cf_a2_full": TrainConfig("cf_a2_full", dataclasses.replace(_cf_paper(), action_expert_variant="gemma_300m"), PI05_BASE),
    # cf_a2 with a separate SigLIP for the demo frames, initialised from pi05_base and trained (in cf_a2 the demo frames go
    # through the current-image SigLIP with stop_gradient)
    "cf_a2_demo_siglip": TrainConfig("cf_a2_demo_siglip", dataclasses.replace(_cf_paper(), demo_siglip=True), PI05_BASE),
    # relayout project: CF* (cf_a2) recipe on native + re-arranged demos of the 16 Spatial/Object training tasks;
    # only the context pairing differs between the two (relayout/data.py)
    "rl_dec": TrainConfig("rl_dec", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                          relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled"),
    "rl_cpl": TrainConfig("rl_cpl", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                          relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="coupled"),
    # rl_dec + appearance groups (identities must be matched between demonstration and scene; relayout.gen_app)
    "rl_app": TrainConfig("rl_app", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                          relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                          appearance_dir=f"{RL_ROOT}/data/relayout_app_v1", appearance_share=0.4),
    # CPU debug configs (dummy sizes; random init).
    "debug_cf": TrainConfig(
        "debug_cf",
        ContextFlowConfig(paligemma_variant="dummy", action_expert_variant="dummy_lora", num_queries=4, comp_width=32,
                          comp_heads=2, img_layers=1, vec_layers=1, action_horizon=5),
        None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1, save_interval=100, keep_period=None,
        overwrite=True, task_limit=2,
    ),
    "debug_cf_a2": TrainConfig(
        "debug_cf_a2",
        ContextFlowConfig(paligemma_variant="dummy", action_expert_variant="dummy_lora", num_queries=4, comp_width=32,
                          comp_heads=2, img_layers=1, vec_layers=1, action_horizon=5, continuous_state=True,
                          freeze_siglip=False),
        None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1, save_interval=100, keep_period=None,
        overwrite=True, task_limit=2,
    ),
    "debug_b0": TrainConfig(
        "debug_b0",
        ContextFlowConfig(use_demo=False, paligemma_variant="dummy", action_expert_variant="dummy", freeze_siglip=False,
                          action_horizon=5),
        None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1, save_interval=100, keep_period=None,
        overwrite=True, task_limit=2,
    ),
}


def get_config(name: str) -> TrainConfig:
    return _CONFIGS[name]
