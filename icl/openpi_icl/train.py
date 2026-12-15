"""Train pi0.5-RICL. Adapted from upstream openpi scripts/train.py (same train state, sharding, checkpoint format).

  source icl/env.sh openpi
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m openpi_icl.train --config pi05_libero_ricl --exp_name run1
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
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
import openpi.training.weight_loaders as _weight_loaders
from openpi_icl import config as _config
from openpi_icl import data as _data
from openpi_icl.model import IclObservation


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


class IclDataLoader:
    """Yields (IclObservation, actions); data_config() is what openpi's checkpoint code saves as assets."""

    def __init__(self, config: _config.IclTrainConfig, sharding_: jax.sharding.Sharding):
        norm_stats = _data.load_norm_stats(f"{config.norm_stats_dir}/norm_stats.json")
        transform = _data.IclTransform(norm_stats, config.model.num_retrieved, action_dim=config.model.action_dim,
                                       prefix_len=config.model.prefix_len, postfix_len=config.model.postfix_len,
                                       context_actions=config.model.action_context, prompt_dropout=config.prompt_dropout)
        dataset = _data.IclLiberoDataset(config.data_dir, list(config.task_ids), config.model.num_retrieved,
                                         config.model.action_horizon, transform)
        logging.info(f"dataset: {len(dataset.episodes)} episodes, {len(dataset)} frames, tasks {list(config.task_ids)}")
        self._loader = _data_loader.TorchDataLoader(
            dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding_, shuffle=True,
            num_workers=config.num_workers, seed=config.seed,
        )
        self._data_config = _DataConfig(norm_stats=_normalize.load(config.norm_stats_dir), asset_id=config.asset_id)

    def data_config(self) -> _DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._loader:
            yield IclObservation.from_dict(batch), batch["actions"]


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


def init_train_state(config: _config.IclTrainConfig, init_rng, mesh, *, resume: bool) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng, partial_params=None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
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
    partial_params = _load_weights_and_validate(
        _weight_loaders.CheckpointWeightLoader(config.init_params), train_state_shape.params.to_pure_dict()
    )
    train_state = jax.jit(init, donate_argnums=(1,), in_shardings=replicated_sharding, out_shardings=state_sharding)(
        init_rng, partial_params
    )
    return train_state, state_sharding


def train_step(config: _config.IclTrainConfig, rng, state: training_utils.TrainState, batch):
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
        # EMA of the trainable weights only (upstream averages every weight). The frozen weights are stored in bfloat16,
        # where decay * w + (1 - decay) * w does not always round back to w: a constant bfloat16 tensor drifts by up to
        # 1.6% (decay 0.9) and 14% (decay 0.99) in 100 steps; 0.999 happens to stay exact.
        ema = jax.tree.map(lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                           state.ema_params.filter(config.trainable_filter), new_params.filter(config.trainable_filter))
        new_state = dataclasses.replace(new_state, ema_params=nnx.State.merge(new_params, ema))
    kernel_params = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")), lambda _, x: x.value.ndim > 1),
    )
    return new_state, {"loss": loss, "grad_norm": optax.global_norm(grads), "param_norm": optax.global_norm(kernel_params)}


def main(config: _config.IclTrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}, config {config.name}/{config.exp_name}")
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}.")
    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    data_loader = IclDataLoader(config, data_sharding)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")
    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    start_step = int(train_state.step)
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True)
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items()))
            infos = []
        batch = next(data_iter)
        if config.save_interval > 0 and ((step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1):
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


def cli() -> _config.IclTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pi05_libero_ricl")
    p.add_argument("--exp_name", required=True)
    p.add_argument("--num_train_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--fsdp_devices", type=int, default=None)
    p.add_argument("--save_interval", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--ema_decay", type=float, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = _config.get_config(args.config)
    overrides = {k: v for k, v in vars(args).items() if k not in ("config",) and v is not None}
    return dataclasses.replace(cfg, **overrides)


if __name__ == "__main__":
    main(cli())
