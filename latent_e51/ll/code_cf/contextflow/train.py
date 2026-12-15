"""Train ContextFlow-pi0.5 and the pi0.5 baselines. Adapted from upstream openpi scripts/train.py (same train state,
sharding, checkpoint format); the weight loading keeps new modules (compressors, LoRA) at their random initialisation.

  source env.sh
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m contextflow.train --config cf_a --exp_name run1 --fsdp_devices 8
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import logging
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
from contextflow import e51_config as _e51_config  # noqa: F401  (registers the E5.1 configs)
from contextflow import e71_config as _e71_config  # noqa: F401  (registers the E7.1 configs)
from contextflow.model import CFObservation, merge_pretrained
from openpi.models import model as _model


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
    """Yields (CFObservation, actions); data_config() is what openpi's checkpoint code saves as assets."""

    def __init__(self, config: _config.TrainConfig, sharding_: jax.sharding.Sharding):
        norm_stats = _data.load_norm_stats(f"{config.norm_stats_dir}/norm_stats.json")
        transform = _data.CFTransform(norm_stats, config.model.max_token_len, config.model.action_dim,
                                    config.model.continuous_state)
        episodes = None
        if config.b1_task is not None:
            ep = _data.find_episode(config.data_dir, config.splits()["held_out"][config.b1_task]["demo_lerobot_episode_index"])
            episodes = {(ep.task_id, ep.ep)}
        self._e71 = None
        if getattr(config, "e71_dir", None) is not None:  # E7.1 (contextflow/e71_config.py, e71_data.py): E0.4 attempts + libero4
            from contextflow.e71_data import E71Dataset

            assert config.model.use_demo and episodes is None
            dataset = E71Dataset(config.e71_dir, config.data_dir, config.train_task_ids(), config.model.action_horizon,
                                 transform, history=config.e71_history, length=config.num_train_steps * config.batch_size,
                                 seed=config.seed, demo_frames=config.model.demo_frames, demo_steps=config.model.demo_steps)
            counts = dataset.type_counts()
            logging.info(f"e71 dataset: {dataset.summary()}")
            logging.info(f"e71 sample types over all {len(dataset)} indices (history, e04, libero4): {counts} = "
                         f"{[round(c / len(dataset), 4) for c in counts]}")
            self._e71 = {"every": config.log_interval, "counts": [0, 0, 0], "batches": 0, "digest": hashlib.sha1()}
        elif getattr(config, "e51_dir", None) is not None:  # E5.1 (contextflow/e51_config.py, e51_data.py)
            from contextflow.e51_data import TYPES, E51Dataset

            assert config.model.use_demo and episodes is None
            dataset = E51Dataset(config.e51_dir, config.data_dir, config.train_task_ids(), config.model.action_horizon,
                                 transform, history=config.e51_history, length=config.num_train_steps * config.batch_size,
                                 seed=config.seed, demo_frames=config.model.demo_frames, demo_steps=config.model.demo_steps)
            counts = dataset.type_counts()
            logging.info(f"e51 dataset: {dataset.summary()}")
            logging.info(f"e51 sample types over all {len(dataset)} indices ({', '.join(TYPES)}): {counts} = "
                         f"{[round(c / len(dataset), 4) for c in counts]}")
            self._e71 = {"every": config.log_interval, "counts": [0] * len(TYPES), "batches": 0, "digest": hashlib.sha1(),
                         "prefix": "e51", "names": ", ".join(TYPES)}
        else:
            dataset = _data.CFDataset(config.data_dir, config.train_task_ids(), config.model.action_horizon, transform,
                                      use_demo=config.model.use_demo, episodes=episodes, demo_frames=config.model.demo_frames,
                                      demo_steps=config.model.demo_steps)
            logging.info(f"dataset: {len(dataset.episodes)} episodes, {len(dataset)} frames, {len(config.train_task_ids())} tasks")
        self._loader = _data_loader.TorchDataLoader(
            dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding_, shuffle=True,
            num_workers=config.num_workers, seed=config.seed,
        )
        self._data_config = _DataConfig(norm_stats=_normalize.load(config.norm_stats_dir), asset_id=config.asset_id)

    def data_config(self) -> _DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._loader:
            if self._e71 is not None:
                self._log_e71(batch)
            yield CFObservation.from_dict(batch), batch["actions"]

    def _log_e71(self, batch) -> None:
        """Running counts of the sample types and a digest of the target frames (equal for H and NH); E7.1 and E5.1
        (prefix e51: batch keys e51_type / e51_target, five types)."""
        e = self._e71
        pre = e.get("prefix", "e71")
        types = np.asarray(batch[f"{pre}_type"])
        for t in range(len(e["counts"])):
            e["counts"][t] += int(np.sum(types == t))
        e["digest"].update(np.asarray(batch[f"{pre}_target"], dtype=np.int64).tobytes())
        e["batches"] += 1
        if (e["batches"] - 1) % e["every"] == 0:
            n = sum(e["counts"])
            logging.info(f"{pre} batch {e['batches']}: sample types ({e.get('names', 'history, e04, libero4')}) "
                         f"{e['counts']} = {[round(c / n, 4) for c in e['counts']]}, "
                         f"target digest {e['digest'].hexdigest()[:16]}")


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
    if isinstance(config, (_e71_config.E71TrainConfig, _e51_config.E51TrainConfig)):  # E7.1 / E5.1 only; the other
        # configs run exactly as before
        write_param_report(config, train_state_shape.params.to_pure_dict(), partial_params)
    train_state = jax.jit(init, donate_argnums=(1,), in_shardings=replicated_sharding, out_shardings=state_sharding)(
        init_rng, partial_params
    )
    return train_state, state_sharding


def write_param_report(config: _config.TrainConfig, model_params: dict, ckpt_params: dict) -> None:
    """Which tensors come from init_params and which are new (merge_pretrained's rule) -> checkpoint_dir/param_report.json."""
    from contextflow.param_report import merge_report

    rep = merge_report(config.model, model_params, ckpt_params)
    rep["init_params"] = str(config.init_params)
    path = config.checkpoint_dir / "param_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=1))
    logging.info(f"param report {path}: {rep['loaded']} tensors ({rep['loaded_params']:,d} values) from init_params, "
                 f"{rep['new']} new ({rep['new_params']:,d} values) {rep['new_by_module']}, unused checkpoint tensors "
                 f"{len(rep['checkpoint_unused'])}, shape mismatches {len(rep['shape_mismatch'])}")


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
    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    data_loader = CFDataLoader(config, data_sharding)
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


def cli() -> _config.TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--init_params", default=None)
    p.add_argument("--b1_task", default=None)
    p.add_argument("--task_limit", type=int, default=None)
    p.add_argument("--warmup_steps", type=int, default=None, help="smoke tests: rebuild the cosine schedule for num_train_steps")
    p.add_argument("--peak_lr", type=float, default=None)
    p.add_argument("--exp_name", required=True)
    p.add_argument("--num_train_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--fsdp_devices", type=int, default=None)
    p.add_argument("--save_interval", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--ema_decay", type=float, default=None, help="enable EMA of the weights (the checkpoint then stores the EMA as params)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    _e51_config.require(args.config)  # e51_h / e51_nh: LL_ROOT must be the E5.1 repository (no default)
    cfg = _config.get_config(args.config)
    overrides = {k: v for k, v in vars(args).items() if k not in ("config", "warmup_steps", "peak_lr") and v is not None and v is not False}
    if args.warmup_steps is not None or args.peak_lr is not None:
        n = args.num_train_steps or cfg.num_train_steps
        overrides["lr_schedule"] = _optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps or 0, peak_lr=args.peak_lr or 2.5e-5, decay_steps=n, decay_lr=(args.peak_lr or 2.5e-5) / 10)
    return dataclasses.replace(cfg, **overrides)


if __name__ == "__main__":
    main(cli())
