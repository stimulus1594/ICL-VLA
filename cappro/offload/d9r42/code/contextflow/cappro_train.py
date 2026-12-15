"""Train CapPro and its LoRA baseline on libero4 (cappro GOAL.md 6). Adapted from contextflow/train.py (B0's training
loop: same train state, FSDP sharding, optimizer, schedule, checkpoint format, sampler and logging); the CapPro parts:

- model: the released openpi Pi0 with contextflow.cappro_config's model config; loss = the released
  compute_loss_with_metrics (action flow-matching loss + caption_loss_weight x caption loss); its metrics (action loss,
  caption loss / token accuracy / hand-side accuracy, tanh(gate)) are logged.
- weights: pi05_base for every parameter of the same path and shape (contextflow.cappro_model.merge_pi05_base); new
  modules (support_*, caption_query_tokens, caption_action_gate, LoRA) keep their random initialisation. The list of
  loaded / new parameters is logged and written to <checkpoint_dir>/param_report.json.
- freezing: the model config's own get_freeze_filter() (.*llm.* except LoRA; SigLIP and the new modules train).
  Frozen weights are stored in bfloat16 (as in contextflow/train.py and openpi); trainable weights in float32. The
  release creates caption_action_gate, caption_query_tokens and support_role_embeddings in the model dtype (bfloat16),
  where an AdamW step of ~lr = 2.5e-5 is below half the bfloat16 spacing near 0.1 (2^-11) and would be rounded away;
  float32 storage keeps them trainable (the model code casts them to the compute dtype where it uses them).
- data: contextflow.cappro_data.CapproDataset with contextflow.data.EpochSampler (B0's sample order).

  source $CP/env.sh; cd $CP/code
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 CUDA_VISIBLE_DEVICES=0,1,2,3 python -m contextflow.cappro_train \
      --config cappro_l36 --exp_name run --fsdp_devices 4

Metrics go to stdout ("Step N: ...") and to <checkpoint_dir>/metrics.jsonl; the effective config to
<checkpoint_dir>/train_config.json (one line per (re)start).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import os
import platform
import socket
import time

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm

import contextflow.cappro_compat  # noqa: F401  (placeholder TrainConfig for upstream data_loader.py)
from contextflow import cappro_config as _config
from contextflow import cappro_data
from contextflow import data as _cfdata
from contextflow.cappro_model import merge_pi05_base, merge_report, param_groups
from contextflow.train import _DataConfig, _peak_mem_gb, init_logging
from openpi.models import model as _model
import openpi.shared.normalize as _normalize
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils


def make_dataset(config: _config.CapproTrainConfig) -> cappro_data.CapproDataset:
    norm_stats = _cfdata.load_norm_stats(f"{config.norm_stats_dir}/norm_stats.json")
    m = config.model
    return cappro_data.CapproDataset(
        config.data_dir, config.train_task_ids(), m.action_horizon, norm_stats, use_video=config.use_video,
        use_captions=config.use_captions, seed=config.seed, max_token_len=m.max_token_len, action_dim=m.action_dim,
        num_frames=m.num_support_frames, bank_root=config.bank_root, caption_dir=config.caption_dir,
        phases_path=config.phases_path, caption_max_len=m.caption_max_len)


class CapproDataLoader:
    """Yields (openpi Observation, actions); data_config() is what openpi's checkpoint code saves as assets."""

    def __init__(self, config: _config.CapproTrainConfig, sharding_: jax.sharding.Sharding | None):
        self.dataset = make_dataset(config)
        logging.info(f"dataset: {len(self.dataset.episodes)} episodes, {len(self.dataset)} frames, "
                     f"{len(config.train_task_ids())} tasks, video {config.use_video}, captions {config.use_captions}, "
                     f"seed {config.seed}")
        self._loader = _data_loader.TorchDataLoader(
            self.dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding_,
            sampler=_cfdata.EpochSampler(len(self.dataset), config.seed), num_workers=config.num_workers, seed=config.seed,
        )
        self._data_config = _DataConfig(norm_stats=_normalize.load(config.norm_stats_dir), asset_id=config.asset_id)

    def data_config(self) -> _DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._loader:
            yield _model.Observation.from_dict(batch), batch["actions"]


def cast_params(config: _config.CapproTrainConfig, params: nnx.State) -> nnx.State:
    """Frozen weights bfloat16, trainable weights float32 (see the module docstring)."""
    params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
    return nnx_utils.state_map(params, config.trainable_filter, lambda p: p.replace(p.value.astype(jnp.float32)))


def init_train_state(config: _config.CapproTrainConfig, init_rng, mesh, *, resume: bool):
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng, partial_params=None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            merged, _ = merge_pi05_base(state.to_pure_dict(), partial_params)
            state.replace_by_pure_dict(merged)
            model = nnx.merge(graphdef, state)
        params = cast_params(config, nnx.state(model))
        return training_utils.TrainState(
            step=0, params=params, model_def=nnx.graphdef(model), tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)), ema_decay=None, ema_params=None)

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)
    if resume:
        return train_state_shape, state_sharding
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    if config.init_params is None:  # debug configs: random init
        train_state = jax.jit(init, in_shardings=replicated_sharding, out_shardings=state_sharding)(init_rng)
        return train_state, state_sharding
    partial_params = _model.restore_params(config.init_params, restore_type=np.ndarray)
    report = merge_report(nnx.state(nnx.eval_shape(config.model.create, jax.random.key(0))).to_pure_dict(), partial_params)
    trainable = set(_flat_keys(train_state_shape.params.filter(config.trainable_filter)))
    report["trainable_new"] = [k for k in report["new"] if k in trainable]
    report["frozen_new"] = [k for k in report["new"] if k not in trainable]
    report["trainable_loaded_groups"] = param_groups([k for k in report["loaded"] if k in trainable])
    report["frozen_loaded_groups"] = param_groups([k for k in report["loaded"] if k not in trainable])
    report["new_groups"] = param_groups(report["new"])
    report["num_trainable"] = int(sum(x.size for x in jax.tree.leaves(train_state_shape.params.filter(config.trainable_filter))))
    report["num_total"] = int(sum(x.size for x in jax.tree.leaves(train_state_shape.params)))
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (config.checkpoint_dir / "param_report.json").write_text(json.dumps(report, indent=1))
    logging.info(f"from pi05_base: {len(report['loaded'])} tensors (trainable {report['trainable_loaded_groups']}, frozen "
                 f"{report['frozen_loaded_groups']}); new (random init): {len(report['new'])} tensors {report['new_groups']}: "
                 f"{report['new']}; unused checkpoint tensors: {report['unused_checkpoint_keys']}; trainable "
                 f"{report['num_trainable'] / 1e6:.1f}M of {report['num_total'] / 1e6:.1f}M")
    train_state = jax.jit(init, donate_argnums=(1,), in_shardings=replicated_sharding, out_shardings=state_sharding)(
        init_rng, partial_params)
    return train_state, state_sharding


def _flat_keys(state: nnx.State) -> list[str]:
    import flax.traverse_util as traverse_util

    return list(traverse_util.flatten_dict(state.to_pure_dict(), sep="/"))


def train_step(config: _config.CapproTrainConfig, rng, state: training_utils.TrainState, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        loss, metrics = model.compute_loss_with_metrics(rng, observation, actions, train=True)
        return jnp.mean(loss), metrics

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, metrics), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    kernel_params = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")), lambda _, x: x.value.ndim > 1),
    )
    info = {"loss": loss, "grad_norm": optax.global_norm(grads), "param_norm": optax.global_norm(kernel_params),
            "lr": config.lr_schedule.create()(state.step)}
    info.update({k: v.astype(jnp.float32) for k, v in metrics.items()})
    return new_state, info


def write_config(config: _config.CapproTrainConfig) -> None:
    d = dataclasses.asdict(config)
    d["host"], d["time_utc"] = socket.gethostname(), time.strftime("%F %T", time.gmtime())
    d["env"] = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_PREALLOCATE",
                                               "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with open(config.checkpoint_dir / "train_config.json", "a") as f:
        f.write(json.dumps(d, default=str) + "\n")


def main(config: _config.CapproTrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}, config {config.name}/{config.exp_name}, {jax.device_count()} devices")
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}.")
    jax.config.update("jax_compilation_cache_dir",
                      os.environ.get("JAX_COMPILATION_CACHE_DIR") or str(epath.Path("~/.cache/jax").expanduser()))
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume)
    write_config(config)
    data_loader = CapproDataLoader(config, data_sharding)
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
    pbar = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps,
                     dynamic_ncols=True)
    infos = []
    t_log = time.time()
    metrics_file = open(config.checkpoint_dir / "metrics.jsonl", "a")
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            extra = {"step_time": (time.time() - t_log) / len(infos), "peak_mem_gb": _peak_mem_gb()}
            vals = {k: float(v) for k, v in {**reduced_info, **extra}.items()}
            pbar.write(f"Step {step}: " + ", ".join(f"{k}={v:.4g}" if k == "lr" else f"{k}={v:.4f}" for k, v in vals.items()))
            metrics_file.write(json.dumps({"step": step, "time_utc": time.strftime("%F %T", time.gmtime()), **vals}) + "\n")
            metrics_file.flush()
            if not np.isfinite(vals["loss"]):
                logging.error(f"non-finite loss at step {step}; stopping")
                raise SystemExit(3)
            infos = []
            t_log = time.time()
        batch = next(data_iter)
        if config.save_interval > 0 and ((step % config.save_interval == 0 and step > start_step)
                                         or step == config.num_train_steps - 1):
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


def cli() -> _config.CapproTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=_config.names())
    p.add_argument("--exp_name", required=True)
    p.add_argument("--init_params", default=None)
    p.add_argument("--task_limit", type=int, default=None)
    p.add_argument("--warmup_steps", type=int, default=None, help="trial runs: rebuild the cosine schedule for num_train_steps")
    p.add_argument("--peak_lr", type=float, default=None)
    p.add_argument("--num_train_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--fsdp_devices", type=int, default=None)
    p.add_argument("--save_interval", type=int, default=None)
    p.add_argument("--keep_period", type=int, default=None)
    p.add_argument("--log_interval", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--checkpoint_base_dir", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = _config.get_config(args.config)
    overrides = {k: v for k, v in vars(args).items()
                 if k not in ("config", "warmup_steps", "peak_lr") and v is not None and v is not False}
    if args.warmup_steps is not None or args.peak_lr is not None:
        n = args.num_train_steps or cfg.num_train_steps
        peak = args.peak_lr or 2.5e-5
        overrides["lr_schedule"] = _optimizer.CosineDecaySchedule(warmup_steps=args.warmup_steps or 0, peak_lr=peak,
                                                                  decay_steps=n, decay_lr=peak / 10)
    return dataclasses.replace(cfg, **overrides)


if __name__ == "__main__":
    main(cli())
