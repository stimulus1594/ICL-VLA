"""Training configs: ContextFlow-pi0.5 (variants A/B), the pi0.5 baselines B0/B1, the video_icl models (demo = video
pixels only: vid_a, vid_b, vid_a_robot, vid_b_robot; machine D: vid_a_ds, vid_b_ds with a separate demo SigLIP) and
tiny debug configs."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib

import flax.nnx as nnx

from contextflow.model import VIDEO_CAMERA, ContextFlowConfig
from openpi.training import optimizer as _optimizer

CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
VID_ROOT = os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")
PI05_BASE = f"{SHARED_ROOT}/models/pi05_base/params"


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
    # video_icl: where the demo comes from (data.DEMO_SOURCES) and the instruction dropout probability
    demo_source: str = "robot"
    prompt_dropout: float = 0.0
    ego_frames_dir: str = f"{VID_ROOT}/data/ego_frames"
    # video_icl training lock (GOAL.md 2): <lock_dir>/<name>_<exp_name>.lock with host, pid, time, refreshed every 5 min
    lock_dir: str | None = None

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

# video_icl (GOAL.md 6): the demo is one stream of 16 frames (a LIBERO-Ego first-person video, or the robot's top camera
# for machine C's diagnostic models) -> image compressor (4 layers, 64 queries, width 1024, 16 heads, 16 temporal
# position embeddings) -> 64 demo tokens; no state / action compressors. SigLIP is trained, also through the demo
# frames; the action expert is pi05_base's, frozen, with LoRA rank 32 (gemma_300m_lora).
_VIDEO_DEMO = dict(use_demo=True, freeze_siglip=False, demo_modalities=("image",), demo_cameras=(VIDEO_CAMERA,),
                   demo_image_queries=64, demo_frames=16, demo_siglip_grad=True)
# vid_a: context expert as CF-A' (random init, MLP 4096), current state as a continuous action-expert token
_VID_A = ContextFlowConfig(ctx_init="random", paligemma_variant="gemma_2b_mlp4096", continuous_state=True, **_VIDEO_DEMO)
# vid_b: context expert as CF-B (pi05_base weights, Gemma 2B), current state discretised as text in the prefix
_VID_B = ContextFlowConfig(ctx_init="pretrained", **_VIDEO_DEMO)
_VID_CKPT = f"{VID_ROOT}/outputs/checkpoints"
_VID_TRAIN = dict(prompt_dropout=0.5, checkpoint_base_dir=_VID_CKPT, lock_dir=f"{VID_ROOT}/state/locks")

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
    # video_icl models (GOAL.md 6.2): 20k steps, batch 32, cosine 1000 / 2.5e-5 -> 2.5e-6, AdamW (clip 1.0), no EMA
    "vid_a": TrainConfig("vid_a", _VID_A, PI05_BASE, demo_source="human", **_VID_TRAIN),
    "vid_b": TrainConfig("vid_b", _VID_B, PI05_BASE, demo_source="human", **_VID_TRAIN),
    "vid_a_robot": TrainConfig("vid_a_robot", _VID_A, PI05_BASE, demo_source="robot_video", **_VID_TRAIN),
    "vid_b_robot": TrainConfig("vid_b_robot", _VID_B, PI05_BASE, demo_source="robot_video", **_VID_TRAIN),
    # CPU debug configs (dummy sizes; random init).
    "debug_vid": TrainConfig(
        "debug_vid",
        ContextFlowConfig(paligemma_variant="dummy", action_expert_variant="dummy_lora", num_queries=4, comp_width=32,
                          comp_heads=2, img_layers=1, vec_layers=1, action_horizon=5, continuous_state=True,
                          ctx_init="random", **_VIDEO_DEMO),
        None, demo_source="human", prompt_dropout=0.5, checkpoint_base_dir=_VID_CKPT, batch_size=2, num_train_steps=3,
        num_workers=0, log_interval=1, save_interval=100, keep_period=None, overwrite=True, task_limit=2,
    ),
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

# machine D (GOAL_D.md 4): vid_a / vid_b with a separate SigLIP for the demo frames (demo_img: So400m/14, initialised from
# pi05_base's SigLIP, trained, no stop_gradient on the demo path); every other field (data source, instruction dropout,
# checkpoint and lock directories, training recipe) is copied from vid_a / vid_b. debug_vid_ds: the CPU test model.
for _name in ("vid_a", "vid_b", "debug_vid"):
    _c = _CONFIGS[_name]
    _CONFIGS[f"{_name}_ds"] = dataclasses.replace(_c, name=f"{_name}_ds", model=dataclasses.replace(_c.model, demo_siglip=True))


def get_config(name: str) -> TrainConfig:
    return _CONFIGS[name]
