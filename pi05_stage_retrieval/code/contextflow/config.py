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
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/evad-autolabeling/fuhu/shared")  # ctx_index: the new shared directory (GOAL.md section 2)
PI05_BASE = f"{SHARED_ROOT}/models/pi05_base/params"
RL_ROOT = os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout")
# ctx_index: checkpoints of the new configs (never under contextflow_pi05 or relayout)
CI_ROOT = "/high_perf_store3/users/fuhu/zero-wam/ctx_index"
# pi05_stage_retrieval: checkpoints, norm stats and logs of the psr_* configs (never under another task's directory)
PSR_ROOT = os.environ.get("PSR_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval")
PSR_STEPS = int(os.environ.get("PSR_STEPS", "20000"))  # frozen in outputs/frozen_plan.json before the training rounds


def psr_schedule(steps: int) -> _optimizer.CosineDecaySchedule:
    """GOAL.md 8.1: cosine, peak 2.5e-5, end 2.5e-6, warmup 5% of the steps but at most 1000."""
    return _optimizer.CosineDecaySchedule(warmup_steps=min(1000, int(round(0.05 * steps))), peak_lr=2.5e-5,
                                          decay_steps=steps, decay_lr=2.5e-6)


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
    task_ids: tuple[int, ...] | None = None  # ctx_index smoke tests: these converted task ids (training tasks only)
    b1_task: str | None = None  # fine-tune on the A8 demonstration of this held-out task (S1/S2/O1/O2)
    b1_episode_dir: str | None = None  # relayout: fine-tune on this one episode directory instead (R8 / R9 demonstrations)
    # relayout (relayout/data.py): re-arranged demos and the context pairing rule; None = CFDataset as before
    relayout_dir: str | None = None
    pairing: str = "native"  # native | coupled | decoupled
    relayout_share: float = 0.5  # share of the target frames of a re-arranged task that come from re-arranged demos
    native_context: float = 0.5  # decoupled, re-arranged target: probability that the context is a native demo
    appearance_dir: str | None = None  # relayout.gen_app appearance groups (decoupled pairs within a group, empty prompt)
    appearance_share: float = 0.0  # share of the targets of a task with appearance groups that come from them
    appearance_keep_prompt: bool = False  # appearance-group targets keep the task's instruction (default: empty)
    prompt_drop: float = 0.0  # probability of an empty instruction for any target (relayout dataset only)
    shuffle_dir: str | None = None  # relayout.gen_shuffle shuffled-scene groups (natural look, instruction kept)
    shuffle_share: float = 0.0  # share of the targets (not drawn from appearance groups) that come from them
    # ctx_index (GOAL.md sections 3 and 4): which frames / steps of the demonstration go into the context
    # (contextflow.ctx_index: U uniform = every config above, K gripper key frames, L local window, GL uniform + local
    # window) and the jitter of the alignment position in training (L / GL)
    demo_index: str = "U"
    align_jitter: int = 0
    # pi05_stage_retrieval (GOAL.md sections 5-8): B / G / R / K context policy on the policy-split queries
    # (psr.train_data.PSRDataset with psr.train_data.StepSampler); None = the datasets above
    psr_model: str | None = None
    psr_limit_tasks: tuple[int, ...] | None = None  # smoke tests only: queries of these LeRobot task indices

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
        if self.task_ids is not None:
            assert set(self.task_ids) <= set(ids), f"not training tasks: {set(self.task_ids) - set(ids)}"
            return list(self.task_ids)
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
    # b1_paper on a demonstration outside libero4 (relayout R9: set --b1_episode_dir and --init_params); checkpoints in relayout
    "b1_novel": TrainConfig(
        "b1_novel", _B0_MODEL, None, num_train_steps=100, batch_size=2, lr_schedule=ConstantSchedule(2.5e-6),
        num_workers=2, log_interval=10, save_interval=100, keep_period=None, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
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
    # the same with 0.8 of the targets of the 16 tasks from appearance groups (dose of the identity randomisation)
    "rl_app8": TrainConfig("rl_app8", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                           relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                           appearance_dir=f"{RL_ROOT}/data/relayout_app_v1", appearance_share=0.8),
    # second-round variants of rl_app (instruction channel; relayout PLAN.md section 8): appearance-group targets keep the
    # instruction (it names the object, the look no longer tells which one it is) / every target loses it with p = 0.5
    "rl_app_kp": TrainConfig("rl_app_kp", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                             appearance_dir=f"{RL_ROOT}/data/relayout_app_v1", appearance_share=0.4,
                             appearance_keep_prompt=True),
    "rl_app_pd": TrainConfig("rl_app_pd", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                             appearance_dir=f"{RL_ROOT}/data/relayout_app_v1", appearance_share=0.4, prompt_drop=0.5),
    # rl_app with shape-and-appearance groups on the Object tasks (relayout.gen_shape; Spatial tasks: gen_app's groups):
    # no identity cue (texture, colour, shape) can be memorised in these pairs
    "rl_shape": TrainConfig("rl_shape", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                            relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                            appearance_dir=f"{RL_ROOT}/data/relayout_shape_v1", appearance_share=0.4),
    "rl_shape8": TrainConfig("rl_shape8", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                             appearance_dir=f"{RL_ROOT}/data/relayout_shape_v1", appearance_share=0.8),
    # rl_app with same-shape groups on the Object tasks (relayout.gen_same, v4; Spatial tasks: gen_app's groups): every
    # movable object of a group is an instance of the target's mesh with a random texture, scale and tint, so within these
    # pairs the look shared by demonstration and scene is the only cue to the target (relayout PLAN.md section 8.1)
    "rl_same": TrainConfig("rl_same", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                           relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                           appearance_dir=f"{RL_ROOT}/data/relayout_same_v1", appearance_share=0.4),
    "rl_same8": TrainConfig("rl_same8", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                            relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                            appearance_dir=f"{RL_ROOT}/data/relayout_same_v1", appearance_share=0.8),
    # rl_app with spot-mate same-shape groups (relayout.gen_mate, v5): every movable object of a group takes the mesh of
    # another training task's target on the same table spot, so the target's shape is not a function of the task
    "rl_mate": TrainConfig("rl_mate", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                           relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                           appearance_dir=f"{RL_ROOT}/data/relayout_mate_v1", appearance_share=0.4),
    # lenient spot-mate groups (gen_mate --held_cues): the held-out targets' meshes and textures may also dress group targets
    "rl_mate_held": TrainConfig("rl_mate_held", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                appearance_dir=f"{RL_ROOT}/data/relayout_mate_held_v1", appearance_share=0.4),
    # rl_mate whose other Object-task targets all come from shuffled-scene groups (relayout.gen_shuffle, natural look,
    # instruction kept): the scene's objects no longer say which task it is, the demonstration and instruction do; the
    # Spatial tasks have no shuffled-scene groups and keep rl_mate's draws (PROGRESS.md 2026-12-03 04:20)
    "rl_mate_shf": TrainConfig("rl_mate_shf", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                               relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                               appearance_dir=f"{RL_ROOT}/data/relayout_mate_v1", appearance_share=0.4,
                               shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # ablation: shuffled-scene groups without identity groups (decoupled pairs; scene shortcut removed, identities kept)
    "rl_dec_shf": TrainConfig("rl_dec_shf", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                              relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                              shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # rl_mate_shf with the lenient spot-mate groups (held-out targets' textures may dress group targets, gen_mate
    # --held_cues): in the two-dimensional model a look that is never a target in training is avoided (toy/runs/bankpool_*:
    # 0% on unseen tasks; looks unrestricted, bankheld / banktex: 56-74%)
    "rl_mate_held_shf": TrainConfig("rl_mate_held_shf", _cf_paper(), PI05_BASE,
                                    checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                    relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                    appearance_dir=f"{RL_ROOT}/data/relayout_mate_held_v1", appearance_share=0.4,
                                    shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # v7 (PROGRESS.md 2026-12-03 13:30-14:10): rl_mate_held_shf at 10k steps locates the object by place (follows a 10 cm
    # shift, takes whatever stands on the old spot after a swap), because most re-arranged pairs move the target only
    # locally (7-13 cm shifts) or not at all (basket moves), so the demonstrated position stays an identity cue. Swap-only
    # groups (gen_shuffle / gen_mate --mode_kinds swap: native layout plus the task's two swaps) make the demonstrated spot
    # hold another object in every pair of the group. _sw: half of the groups of each kind swap-only (merged directories,
    # scripts/merge_groups.py); _swo: swap-only groups only.
    "rl_mate_held_shf_sw": TrainConfig("rl_mate_held_shf_sw", _cf_paper(), PI05_BASE,
                                       checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                       relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                       appearance_dir=f"{RL_ROOT}/data/relayout_mate_held_v2", appearance_share=0.4,
                                       shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v2", shuffle_share=1.0),
    "rl_mate_held_shf_swo": TrainConfig("rl_mate_held_shf_swo", _cf_paper(), PI05_BASE,
                                        checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                        relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                        appearance_dir=f"{RL_ROOT}/data/relayout_mate_held_swap_v1", appearance_share=0.4,
                                        shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_swap_v1", shuffle_share=1.0),
    # rl_mate_held_shf_sw with CF*+DS's separate trainable SigLIP for the demonstration frames (in CF* the demonstration
    # frames go through the current-image SigLIP under stop_gradient): whether the demonstration's object identity is
    # limited by its encoding (PROGRESS.md 2026-12-04 10:50)
    "rl_mate_held_shf_sw_ds": TrainConfig("rl_mate_held_shf_sw_ds", dataclasses.replace(_cf_paper(), demo_siglip=True),
                                          PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                          relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                          appearance_dir=f"{RL_ROOT}/data/relayout_mate_held_v2", appearance_share=0.4,
                                          shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v2", shuffle_share=1.0),
    # v8 (PROGRESS.md 2026-12-04 12:30): rl_mate_held_shf whose identity groups wear procedural texture maps
    # (gen_mate --held_cues --proc_share 0.8: each movable object of a group its own relayout.proctex map with probability
    # 0.8, else a bank texture), so that matching the demonstrated object cannot rely on a bank of looks seen as targets
    "rl_mate_proc_shf": TrainConfig("rl_mate_proc_shf", _cf_paper(), PI05_BASE,
                                    checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                    relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                    appearance_dir=f"{RL_ROOT}/data/relayout_mate_proc_v1", appearance_share=0.4,
                                    shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # v9 (PROGRESS.md 2026-12-04 13:25): rl_mate_held_shf whose identity groups are the lenient spot-mate groups plus
    # natural-look groups (relayout.gen_natmate: the target is a natural object whose category varies with the group,
    # empty instruction), merged by scripts/merge_groups.py into data/relayout_mate_nat_v1 (group ids 0-39 and 300-339)
    "rl_mate_nat_shf": TrainConfig("rl_mate_nat_shf", _cf_paper(), PI05_BASE,
                                   checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                   relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                   appearance_dir=f"{RL_ROOT}/data/relayout_mate_nat_v1", appearance_share=0.4,
                                   shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # v10 (PROGRESS.md 2026-12-05 13:10): rl_mate_nat_shf with its same-mesh spot-mate groups (ids 0-39) replaced by
    # re-textured natural-mesh groups (relayout.gen_natretex, ids 400-439: v9's layouts and donors, natural meshes, each
    # object a procedural texture map with p 0.5 or a bank texture, one distractor with the target's mesh with p 0.5);
    # the natural-look groups (ids 300-339) are kept. Merged by scripts/merge_groups.py into data/relayout_mate_rtx_v1.
    # keep_period 2000: every saved checkpoint is kept, for the time course of held-out swaps during training
    # (v9 and rl_app solved more held-out swaps at 10k than at the end; PROGRESS.md 2026-12-05 13:25)
    "rl_mate_rtx_shf": TrainConfig("rl_mate_rtx_shf", _cf_paper(), PI05_BASE,
                                   checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                   relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                   appearance_dir=f"{RL_ROOT}/data/relayout_mate_rtx_v1", appearance_share=0.4,
                                   shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0, keep_period=2000),
    # the v10 data with CF*+DS's separate trainable SigLIP for the demonstration frames: whether the encoding of the
    # demonstration limits matching on looks no pair showed as a target (PROGRESS.md 2026-12-05 13:10)
    "rl_mate_rtx_shf_ds": TrainConfig("rl_mate_rtx_shf_ds", dataclasses.replace(_cf_paper(), demo_siglip=True), PI05_BASE,
                                      checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                                      relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                                      appearance_dir=f"{RL_ROOT}/data/relayout_mate_rtx_v1", appearance_share=0.4,
                                      shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0),
    # v5 candidates on the v4 data (PLAN.md 8.2): no instruction for any target (the demonstration is the only task
    # specification, so no instruction channel can carry a memorised identity), and every target of the 16 tasks from groups
    "rl_same_ni": TrainConfig("rl_same_ni", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                              relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                              appearance_dir=f"{RL_ROOT}/data/relayout_same_v1", appearance_share=0.4, prompt_drop=1.0),
    "rl_same10": TrainConfig("rl_same10", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                             appearance_dir=f"{RL_ROOT}/data/relayout_same_v1", appearance_share=1.0),
    # the same pairings with CF*+DS's architecture (separate trainable SigLIP for the demonstration frames; PLAN.md R6)
    "rl_dec_ds": TrainConfig("rl_dec_ds", dataclasses.replace(_cf_paper(), demo_siglip=True), PI05_BASE,
                             checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled"),
    "rl_same_ds": TrainConfig("rl_same_ds", dataclasses.replace(_cf_paper(), demo_siglip=True), PI05_BASE,
                              checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                              relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                              appearance_dir=f"{RL_ROOT}/data/relayout_same_v1", appearance_share=0.4),
    # no instruction for any target: the demonstration is the only task specification in training (and at test)
    "rl_app_ni": TrainConfig("rl_app_ni", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{RL_ROOT}/outputs/checkpoints",
                             relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                             appearance_dir=f"{RL_ROOT}/data/relayout_app_v1", appearance_share=0.4, prompt_drop=1.0),
    # ctx_index (GOAL.md section 4.1): cf_a2's recipe (pi05_base, random context expert, trained SigLIP, continuous state
    # token, action-expert LoRA, the 36 text-split training tasks, 20k steps, batch 32, cosine 1000 / 2.5e-5 / 2.5e-6,
    # no EMA, checkpoints every 2000 steps keeping 10000 and the last) with another demonstration index; seed 43 runs use
    # --seed 43 --exp_name s43. GL has 12 frames / 192 steps (the compressors' position tables follow demo_frames /
    # demo_steps); the number of demonstration tokens stays 128.
    "ci_u": TrainConfig("ci_u", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints", demo_index="U"),
    "ci_k": TrainConfig("ci_k", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints", demo_index="K"),
    "ci_l": TrainConfig("ci_l", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints", demo_index="L",
                        align_jitter=8),
    "ci_gl": TrainConfig("ci_gl", dataclasses.replace(_cf_paper(), demo_frames=12, demo_steps=192), PI05_BASE,
                         checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints", demo_index="GL", align_jitter=8),
    # v9 (rl_mate_nat_shf: decoupled pairs, appearance groups 0.4, shuffled scenes 1.0) with each candidate index; the
    # one of section 4.2's best is trained in round 3
    "ci_v9_k": TrainConfig("ci_v9_k", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints",
                           relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                           appearance_dir=f"{RL_ROOT}/data/relayout_mate_nat_v1", appearance_share=0.4,
                           shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0, demo_index="K"),
    "ci_v9_l": TrainConfig("ci_v9_l", _cf_paper(), PI05_BASE, checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints",
                           relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                           appearance_dir=f"{RL_ROOT}/data/relayout_mate_nat_v1", appearance_share=0.4,
                           shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0, demo_index="L",
                           align_jitter=8),
    "ci_v9_gl": TrainConfig("ci_v9_gl", dataclasses.replace(_cf_paper(), demo_frames=12, demo_steps=192), PI05_BASE,
                            checkpoint_base_dir=f"{CI_ROOT}/outputs/checkpoints",
                            relayout_dir=f"{RL_ROOT}/data/relayout_v1", pairing="decoupled",
                            appearance_dir=f"{RL_ROOT}/data/relayout_mate_nat_v1", appearance_share=0.4,
                            shuffle_dir=f"{RL_ROOT}/data/relayout_shuffle_v1", shuffle_share=1.0, demo_index="GL",
                            align_jitter=8),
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


# pi05_stage_retrieval (GOAL.md 6, 8.1): CF*'s recipe (cf_a2: pi05_base, random context expert, trained SigLIP,
# continuous state token, action-expert LoRA, batch 32, AdamW, no EMA) on the policy-split queries with the known
# subtask in the prompt. B / R / K: micro-demonstration layout (3 slots; B's slots always empty); G: CF*'s global
# layout (8 frames / 128 steps). Steps PSR_STEPS (frozen plan), cosine psr_schedule, checkpoints every steps / 10,
# keeping the midpoint (keep_period = steps / 2) and the last. Seed 43: --seed 43 --exp_name s43.
def _psr(model: str, steps: int = PSR_STEPS) -> TrainConfig:
    mc = _cf_paper() if model == "G" else dataclasses.replace(_cf_paper(), demo_kind="micro")
    return TrainConfig(f"psr_{model.lower()}", mc, PI05_BASE, psr_model=model, norm_stats_dir=f"{PSR_ROOT}/data/norm",
                       asset_id="psr_libero", checkpoint_base_dir=f"{PSR_ROOT}/outputs/checkpoints",
                       num_train_steps=steps, lr_schedule=psr_schedule(steps), save_interval=max(1, steps // 10),
                       keep_period=max(1, steps // 2))


for _m in ("B", "G", "R", "K"):
    _CONFIGS[f"psr_{_m.lower()}"] = _psr(_m)
    # CPU unit tests: dummy sizes, random init, two training tasks
    _CONFIGS[f"debug_psr_{_m.lower()}"] = dataclasses.replace(
        _psr(_m, 3), name=f"debug_psr_{_m.lower()}", init_params=None, batch_size=2, num_workers=0, log_interval=1,
        save_interval=100, keep_period=None, overwrite=True, psr_limit_tasks=(20, 21),
        model=dataclasses.replace(_psr(_m).model, paligemma_variant="dummy", action_expert_variant="dummy_lora",
                                  num_queries=4, comp_width=32, comp_heads=2, img_layers=1, vec_layers=1,
                                  action_horizon=5))
