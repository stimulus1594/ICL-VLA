"""Training configs for pi0.5-RICL (same data, retrieval and optimization recipe as the RICL-pi0-FAST LIBERO port)."""

from __future__ import annotations

import dataclasses
import os
import pathlib

import flax.nnx as nnx

from openpi.training import optimizer as _optimizer
from openpi_icl.model import Pi05IclConfig

ICL_ROOT = os.environ.get("ICL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/icl")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")


@dataclasses.dataclass(frozen=True)
class IclTrainConfig:
    name: str
    model: Pi05IclConfig
    init_params: str | None  # None: random init (debug configs only)
    norm_stats_dir: str  # directory with norm_stats.json (asset_id is appended when saving checkpoints)
    asset_id: str = "physical-intelligence/libero"
    data_dir: str = f"{ICL_ROOT}/data/libero90"
    task_ids: tuple[int, ...] = tuple(range(20))
    max_distance_file: str = f"{ICL_ROOT}/data/libero90/ricl_max_distance.json"
    exp_name: str = "run"
    checkpoint_base_dir: str = f"{ICL_ROOT}/outputs/checkpoints"
    batch_size: int = 16
    num_train_steps: int = 10_000
    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(
        default_factory=lambda: _optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=2.5e-5, decay_steps=3000, decay_lr=2.5e-6)
    )
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = None
    freeze_img_encoder: bool = True
    # Probability of removing the task instruction from every block of a training sample (openpi_icl/data.py).
    prompt_dropout: float = 0.0
    fsdp_devices: int = 1
    seed: int = 42
    num_workers: int = 8
    log_interval: int = 10
    save_interval: int = 1000
    keep_period: int | None = 5000
    overwrite: bool = False
    resume: bool = False

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def freeze_filter(self) -> nnx.filterlib.Filter:
        return self.model.get_freeze_filter_frozen_img_encoder() if self.freeze_img_encoder else nnx.Nothing

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))


_CONFIGS = {
    # pi0.5-RICL from pi05_libero; RICL's recipe (frozen SigLIP, batch 16, 10k steps, cosine 2.5e-5 -> 2.5e-6, no EMA).
    "pi05_libero_ricl": IclTrainConfig(
        name="pi05_libero_ricl",
        model=Pi05IclConfig(num_retrieved=4),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
    ),
    # Same recipe, priming on LIBERO-90 tasks 0-19 plus the 40 LIBERO spatial/object/goal/10 tasks that pi05_libero was
    # fine-tuned on (task ids 100-139, libero_icl/convert_lerobot.py, 20 demos each). Keeping the base model's own
    # tasks in the priming set is meant to stop the forgetting seen with the 20-task RICL priming.
    "pi05_libero_ricl_mix": IclTrainConfig(
        name="pi05_libero_ricl_mix",
        model=Pi05IclConfig(num_retrieved=4),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        task_ids=tuple(range(20)) + tuple(range(100, 140)),
        max_distance_file=f"{ICL_ROOT}/data/libero90/ricl_max_distance_mix.json",
    ),
    # pi0.5-ICL v2 (action context): pi05_libero_ricl_mix plus the retrieved action chunks as clean continuous action
    # tokens in the action expert's sequence, so the expert can read (and copy) them directly. Same data and recipe.
    "pi05_libero_ricl_mix_ac": IclTrainConfig(
        name="pi05_libero_ricl_mix_ac",
        model=Pi05IclConfig(num_retrieved=4, action_context=True),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        task_ids=tuple(range(20)) + tuple(range(100, 140)),
        max_distance_file=f"{ICL_ROOT}/data/libero90/ricl_max_distance_mix.json",
    ),
    # pi0.5-ICL v3: v2 plus prompt dropout. v2's context dependence (offline probe) shrank between steps 1000 and 2000
    # and its closed-loop success matched pi05_libero, consistent with the priming tasks being solvable from the
    # instruction alone; without the instruction (half of the samples) the context is the only task information.
    "pi05_libero_ricl_mix_ac_pd": IclTrainConfig(
        name="pi05_libero_ricl_mix_ac_pd",
        model=Pi05IclConfig(num_retrieved=4, action_context=True),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        task_ids=tuple(range(20)) + tuple(range(100, 140)),
        max_distance_file=f"{ICL_ROOT}/data/libero90/ricl_max_distance_mix.json",
        prompt_dropout=0.5,
    ),
    # v3 with an exponential moving average of the weights, decay 0.999 (pi05_libero, the initialization, was trained
    # with 0.999; openpi's default is 0.99). The checkpoint's params are the EMA weights, the raw weights stay in
    # train_state. EMA does not change the updates, so the comparison with pi05_libero_ricl_mix_ac_pd isolates it.
    "pi05_libero_ricl_mix_ac_pd_ema": IclTrainConfig(
        name="pi05_libero_ricl_mix_ac_pd_ema",
        model=Pi05IclConfig(num_retrieved=4, action_context=True),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        task_ids=tuple(range(20)) + tuple(range(100, 140)),
        max_distance_file=f"{ICL_ROOT}/data/libero90/ricl_max_distance_mix.json",
        prompt_dropout=0.5,
        ema_decay=0.999,
    ),
    # v3 + EMA with the learning rate held at its peak after the warmup, like pi05_libero's own recipe (decay_lr equal
    # to peak_lr, EMA 0.999). In the recipe above the LR is at 2.5e-6 from step 3000, so a 0.999 EMA (about the last
    # 1000 steps) barely moves the weights; with a constant 2.5e-5 the EMA is the only averaging of the noisy late
    # weights. Only decay_lr differs from pi05_libero_ricl_mix_ac_pd_ema (the first 300 steps are identical).
    "pi05_libero_ricl_mix_ac_pd_ema_constlr": IclTrainConfig(
        name="pi05_libero_ricl_mix_ac_pd_ema_constlr",
        model=Pi05IclConfig(num_retrieved=4, action_context=True),
        init_params=f"{SHARED_ROOT}/models/pi05_libero/params",
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        task_ids=tuple(range(20)) + tuple(range(100, 140)),
        max_distance_file=f"{ICL_ROOT}/data/libero90/ricl_max_distance_mix.json",
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=2.5e-5, decay_steps=3000, decay_lr=2.5e-5),
        prompt_dropout=0.5,
        ema_decay=0.999,
    ),
    # Tiny random model for testing the training loop (CPU is fine).
    "pi05_libero_ricl_debug": IclTrainConfig(
        name="pi05_libero_ricl_debug",
        model=Pi05IclConfig(num_retrieved=4, paligemma_variant="dummy", action_expert_variant="dummy"),
        init_params=None,
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        batch_size=2,
        num_train_steps=3,
        num_workers=0,
        log_interval=1,
        save_interval=100,
        overwrite=True,
    ),
    "pi05_libero_ricl_ac_debug": IclTrainConfig(
        name="pi05_libero_ricl_ac_debug",
        model=Pi05IclConfig(num_retrieved=4, action_context=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        init_params=None,
        norm_stats_dir=f"{SHARED_ROOT}/models/pi05_libero/assets/physical-intelligence/libero",
        batch_size=2,
        num_train_steps=3,
        num_workers=0,
        log_interval=1,
        save_interval=100,
        overwrite=True,
        prompt_dropout=0.5,
    ),
}


def get_config(name: str) -> IclTrainConfig:
    return _CONFIGS[name]
