"""Train ContextFlow-pi0.5 and the pi0.5 baselines. Adapted from upstream openpi scripts/train.py (same train state,
sharding, checkpoint format); the weight loading keeps new modules (compressors, LoRA) at their random initialisation.

  source env.sh
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m contextflow.train --config cf_a --exp_name run1 --fsdp_devices 8
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
import os
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm

import openpi.shared.array_typing as at
import openpi.shared.normalize as _normalize
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CFObservation, merge_pretrained
from openpi.models import model as _model


def _jax_cache_dir() -> str:
    """pi05_stage_retrieval (GOAL.md section 2): the JAX compilation cache lives under
    pi05_stage_retrieval/.cache/jax/<hostname> (env.sh sets JAX_COMPILATION_CACHE_DIR), never ~/.cache/jax."""
    default = f"{_config.PSR_ROOT}/.cache/jax/{platform.node()}"
    return str(epath.Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", default)))


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.handlers[0].setFormatter(
        CustomFormatter(fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
                        datefmt="%H:%M:%S")
    )


@dataclasses.dataclass
class _DataConfig:
    norm_stats: dict
    asset_id: str


class CFDataLoader:
    """Yields (CFObservation, actions); data_config() is what openpi's checkpoint code saves as assets.
    pi05_stage_retrieval (config.psr_model): psr.train_data.PSRDataset in the order of psr.train_data.StepSampler from
    start_step (a resumed run continues the same stream); last_ids holds the query indices of the last batch."""

    def __init__(self, config: _config.TrainConfig, sharding_: jax.sharding.Sharding, start_step: int = 0):
        norm_stats = _data.load_norm_stats(f"{config.norm_stats_dir}/norm_stats.json")
        transform = _data.CFTransform(norm_stats, config.model.max_token_len, config.model.action_dim,
                                    config.model.continuous_state)
        self.last_ids = None
        self.psr = config.psr_model is not None
        if self.psr:
            from psr.train_data import PSRDataset, StepSampler

            dataset = PSRDataset(config.psr_model, transform, config.model.action_horizon,
                                 limit_tasks=config.psr_limit_tasks)
            sampler = StepSampler(len(dataset), config.batch_size, config.seed, start_step, config.num_train_steps)
            logging.info(f"psr dataset: model {config.psr_model}, {len(dataset)} queries (sha256 "
                         f"{dataset.queries_sha256[:16]}), start step {start_step}, seed {config.seed}")
            self._loader = _data_loader.TorchDataLoader(
                dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding_, shuffle=False,
                sampler=sampler, num_workers=config.num_workers, seed=config.seed,
            )
            self._data_config = _DataConfig(norm_stats=_normalize.load(config.norm_stats_dir), asset_id=config.asset_id)
            return
        episodes = None
        if config.b1_task is not None:
            ep = _data.find_episode(config.data_dir, config.splits()["held_out"][config.b1_task]["demo_lerobot_episode_index"])
            episodes = {(ep.task_id, ep.ep)}
        if config.b1_episode_dir is not None:  # relayout: one episode directory (training-data format), no demonstration
            from relayout.data import SingleEpisodeDataset

            assert not config.model.use_demo and config.relayout_dir is None and config.b1_task is None
            dataset = SingleEpisodeDataset(config.b1_episode_dir, config.model.action_horizon, transform)
            logging.info(f"single-episode dataset: {config.b1_episode_dir}, {len(dataset)} frames")
        elif config.relayout_dir is not None:
            from relayout.data import LayoutPairDataset

            assert config.model.use_demo and episodes is None
            dataset = LayoutPairDataset(config.data_dir, config.relayout_dir, config.train_task_ids(),
                                        config.model.action_horizon, transform, pairing=config.pairing,
                                        relayout_share=config.relayout_share, native_context=config.native_context,
                                        demo_frames=config.model.demo_frames, demo_steps=config.model.demo_steps,
                                        appearance_dir=config.appearance_dir, appearance_share=config.appearance_share,
                                        appearance_prompt=None if config.appearance_keep_prompt else "",
                                        prompt_drop=config.prompt_drop, shuffle_dir=config.shuffle_dir,
                                        shuffle_share=config.shuffle_share, demo_index=config.demo_index,
                                        align_jitter=config.align_jitter)
            logging.info(f"relayout dataset: {dataset.summary()}")
        else:
            dataset = _data.CFDataset(config.data_dir, config.train_task_ids(), config.model.action_horizon, transform,
                                      use_demo=config.model.use_demo, episodes=episodes, demo_frames=config.model.demo_frames,
                                      demo_steps=config.model.demo_steps, demo_index=config.demo_index,
                                      align_jitter=config.align_jitter)
            logging.info(f"dataset: {len(dataset.episodes)} episodes, {len(dataset)} frames, {len(config.train_task_ids())} tasks")
        logging.info(f"demonstration index {config.demo_index}, alignment jitter {config.align_jitter}, "
                     f"{config.model.demo_frames} frames / {config.model.demo_steps} steps")
        self._loader = _data_loader.TorchDataLoader(
            dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding_, shuffle=True,
            num_workers=config.num_workers, seed=config.seed,
        )
        self._data_config = _DataConfig(norm_stats=_normalize.load(config.norm_stats_dir), asset_id=config.asset_id)

    def data_config(self) -> _DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._loader:
            if self.psr:
                self.last_ids = np.asarray(jax.device_get(batch.pop("query_index")))
            yield CFObservation.from_dict(batch), batch["actions"]


def init_train_state(config: _config.TrainConfig, init_rng, mesh, *, resume: bool) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng, partial_params=None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(merge_pretrained(config.model, state.to_pure_dict(), partial_params))
            model = nnx.merge(graphdef, state)
        params = nnx.state(model)
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)
    if resume:
        return train_state_shape, state_sharding
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    if config.init_params is None:  # debug configs: random init
        train_state = jax.jit(init, in_shardings=replicated_sharding, out_shardings=state_sharding)(init_rng)
        return train_state, state_sharding
    partial_params = _model.restore_params(config.init_params, restore_type=np.ndarray)
    train_state = jax.jit(init, donate_argnums=(1,), in_shardings=replicated_sharding, out_shardings=state_sharding)(
        init_rng, partial_params
    )
    return train_state, state_sharding


def train_step(config: _config.TrainConfig, rng, state: training_utils.TrainState, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        return jnp.mean(model.compute_loss(rng, observation, actions, train=True))

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        # EMA only on the trainable weights; frozen ones (bf16) are copied so that rounding cannot perturb them.
        d = state.ema_decay
        ema_trainable = jax.tree.map(
            lambda old, new: (d * old.astype(jnp.float32) + (1 - d) * new.astype(jnp.float32)).astype(old.dtype),
            state.ema_params.filter(config.trainable_filter), new_params.filter(config.trainable_filter))
        new_state = dataclasses.replace(
            new_state, ema_params=nnx.State.merge(new_params.filter(nnx.Not(config.trainable_filter)), ema_trainable))
    kernel_params = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")), lambda _, x: x.value.ndim > 1),
    )
    return new_state, {"loss": loss, "grad_norm": optax.global_norm(grads), "param_norm": optax.global_norm(kernel_params)}


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}, config {config.name}/{config.exp_name}")
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}.")
    jax.config.update("jax_compilation_cache_dir", _jax_cache_dir())

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")
    if resuming:  # (restore_state does not use the data loader)
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, None)
    start_step = int(train_state.step)
    # pi05_stage_retrieval: the data loader is built after the restore so that its sampler starts at start_step
    data_loader = CFDataLoader(config, data_sharding, start_step=start_step)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    ids = data_loader.last_ids
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")
    id_log = None
    if data_loader.psr:  # query indices of every trained batch, written at every checkpoint (GOAL.md M3)
        id_dir = epath.Path(_config.PSR_ROOT) / "outputs" / "train_logs" / config.name / config.exp_name
        id_dir.mkdir(parents=True, exist_ok=True)
        id_log = {"dir": id_dir, "start": start_step, "ids": []}

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True)
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if id_log is not None:
            id_log["ids"].append(ids)
        if step % config.log_interval == 0:
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items()))
            infos = []
            if not all(np.isfinite(float(v)) for v in reduced_info.values()):  # pi05_stage_retrieval: stop on non-finite
                raise FloatingPointError(f"non-finite training values at step {step}: {reduced_info}")
        if step < config.num_train_steps - 1:
            batch = next(data_iter)
            ids = data_loader.last_ids
        if config.save_interval > 0 and ((step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1):
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            if id_log is not None and id_log["ids"]:
                np.save(str(id_log["dir"] / f"query_ids_{id_log['start']:06d}_{step:06d}.npy"), np.stack(id_log["ids"]))
                id_log["start"], id_log["ids"] = step + 1, []
    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


def cli() -> _config.TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--init_params", default=None)
    p.add_argument("--b1_task", default=None)
    p.add_argument("--b1_episode_dir", default=None, help="relayout: fine-tune on this episode directory (b1_novel)")
    p.add_argument("--task_limit", type=int, default=None)
    p.add_argument("--task_ids", type=lambda x: tuple(int(v) for v in x.split(",")), default=None,
                   help="ctx_index smoke tests: comma-separated converted task ids (training tasks only)")
    p.add_argument("--warmup_steps", type=int, default=None, help="smoke tests: rebuild the cosine schedule for num_train_steps")
    p.add_argument("--peak_lr", type=float, default=None)
    p.add_argument("--exp_name", required=True)
    p.add_argument("--num_train_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--fsdp_devices", type=int, default=None)
    p.add_argument("--save_interval", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--ema_decay", type=float, default=None, help="enable EMA of the weights (the checkpoint then stores the EMA as params)")
    p.add_argument("--seed", type=int, default=None, help="training seed (relayout: second seeds); default: the config's")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = _config.get_config(args.config)
    overrides = {k: v for k, v in vars(args).items() if k not in ("config", "warmup_steps", "peak_lr") and v is not None and v is not False}
    if cfg.psr_model is not None and args.num_train_steps is not None:
        # pi05_stage_retrieval: the schedule and checkpoint spacing follow the number of steps (GOAL.md 8.1)
        n = args.num_train_steps
        overrides.setdefault("lr_schedule", _config.psr_schedule(n))
        overrides.setdefault("save_interval", max(1, n // 10))
        overrides.setdefault("keep_period", max(1, n // 2))
    if args.warmup_steps is not None or args.peak_lr is not None:
        n = args.num_train_steps or cfg.num_train_steps
        overrides["lr_schedule"] = _optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps or 0, peak_lr=args.peak_lr or 2.5e-5, decay_steps=n, decay_lr=(args.peak_lr or 2.5e-5) / 10)
    return dataclasses.replace(cfg, **overrides)


if __name__ == "__main__":
    main(cli())
