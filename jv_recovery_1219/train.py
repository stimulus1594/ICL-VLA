"""Controlled FSDP comparison. The only difference between arms is the NNX filter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import network
import numpy as np
import optax
import orbax.checkpoint as ocp
import policy_bridge
from batches import Stream
from flax import nnx
from openpi.training import sharding
from protocol import (
    MARKERS,
    NORM,
    OUT,
    SEED,
    STEPS,
    array_hash,
    atomic,
    identity,
    progress,
    read,
    report_dir,
    require,
)


def norms(state):
    sums = defaultdict(list)
    for path, v in state.flat_state().items():
        sums[network.group(path)].append(jnp.sum(jnp.square(v.value.astype(jnp.float32))))
    return {k: jnp.sqrt(sum(parts)) for k, parts in sums.items()}


def loss(model, rng, batch, probe):
    obs = network.as_observation(batch["current"])
    objective, metrics = policy_bridge.train_loss(
        model,
        rng,
        obs,
        batch["rgb"],
        jnp.ones(batch["request"].shape, bool),
        batch["history"],
        batch["request"],
        batch["actions"],
        batch["mask"],
        batch["labels"],
        batch["groups"],
    )
    return jnp.where(probe, metrics["flow"], objective), metrics


def make_optimizer():
    rate = optax.linear_schedule(0.0, 5e-5, 100)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(rate, weight_decay=1e-4))


def functions(graph, selector, tx):
    def init(params):
        master = jax.tree.map(lambda x: x.astype(jnp.float32), params)
        return master, tx.init(master.filter(selector)), jax.tree.map(jnp.copy, master)

    def step(state, batch, idx, probe):
        params, opt, ema = state
        model = nnx.merge(graph, params)
        rng = jax.random.fold_in(jax.random.key(SEED), idx)
        (objective, metrics), grads = nnx.value_and_grad(
            loss, argnums=nnx.DiffState(0, selector), has_aux=True
        )(model, rng, batch, probe)
        subset = params.filter(selector)
        updates, next_opt = tx.update(grads, opt, subset)
        nnx.update(model, optax.apply_updates(subset, updates))
        next_params = nnx.state(model)
        next_ema = jax.tree.map(lambda old, new: old + (new - old) * 0.001, ema, next_params)
        updated = (next_params, next_opt, next_ema)
        # A flow-only probe cannot change a parameter, EMA or optimizer counter.
        state = jax.lax.cond(probe, lambda _: state, lambda _: updated, operand=None)
        return state, dict(metrics, loss=objective, grad=norms(grads), update=norms(updates))

    return init, step


def check_grad(metrics, role, flow_only=False):
    values = jax.tree.leaves(metrics)
    require(all(np.isfinite(float(x)) for x in values), "nonfinite training metric")
    required = [
        "vision",
        "context",
        "compressor",
        "action_lora",
        "projections",
        "joint_video",
        "joint_stage",
        "joint_history",
        "joint_hist_out",
        "joint_hist_gate",
        "joint_local_out",
    ]
    if role == "full":
        required.append("action_base")
    if not flow_only:
        required += ["joint_angle", "joint_status", "joint_verb"]
    for k in required:
        require(metrics["grad"].get(k, 0) > 0, "missing gradient " + k)
    if role == "partial":
        require("action_base" not in metrics["grad"], "base escaped freeze filter")


def counts(batch):
    history = batch["history"][2].any(axis=1)
    active = batch["request"] >= 0
    valid = batch["mask"].any(axis=1)
    return {
        "history_rows": int(history.sum()),
        "history_actions": int((history & valid).sum()),
        "requested": int(active.sum()),
        "requested_actions": int((active & valid).sum()),
        "status_only": int((active & ~valid).sum()),
        "masked_steps": int((~batch["mask"]).sum()),
        "status_labels": int((batch["labels"]["status"] >= 0).sum()),
    }


def write_checkpoint(ema, out, meta):
    # Export only a complete inference tree, without optimizer/teacher dependencies.
    require(not out.exists(), "refuse to overwrite checkpoint")
    out.mkdir(parents=True)
    values = jax.device_get(ema.to_pure_dict())
    with ocp.PyTreeCheckpointer() as cp:
        cp.save(str((out / "params").resolve()), values)
    shutil.copyfile(NORM, out / "norm_stats.json")
    atomic(out / "manifest.json", meta)


def main(role, batch_size, steps):
    n = len(jax.devices())
    require(
        n == 8 == int(os.environ["FLEET_GPU_COUNT"]) and jax.default_backend() == "gpu",
        "require 8 assigned GPUs",
    )
    require(steps >= 2 and batch_size in (16, 32), "expected paired batches")
    root = report_dir(role)
    progress(phase=1, steps=0, training=0)
    total_start = time.monotonic()
    inputs = Stream(network.transform())
    raw = network.base_params()
    graph, params = network.restore_zero(raw)
    original = network.fingerprints(raw)
    require(original == network.fingerprints(params), "non-joint restoration changed values")
    inv = network.train_inventory(params, role)
    meta = dict(
        identity(role),
        inventory=inv,
        batch=batch_size,
        steps_planned=steps,
        base_digest=hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest(),
        strict_equal=True,
        eligible_request_pairs=len(inputs.slot),
        retry_pairs=len(inputs.retries),
        weak_stage_source="per-episode finger aperture and matched human intervals",
        manifest_sha={
            m: read(MARKERS / (m + ".json"))["files"][p]["sha256"]
            for m, p in (("pairs-bc17r1", "pairs.jsonl"), ("retries-r2", "retries.jsonl"))
        },
        optimizer="AdamW",
        clip_norm=1.0,
        peak_lr=5e-5,
        warmup=100,
        ema=0.999,
    )
    atomic(root / "initialization.json", meta)
    tx = make_optimizer()
    init, train = functions(graph, network.update_selector(role), tx)
    mesh = sharding.make_mesh(n)
    shape = jax.eval_shape(init, params)
    spec = sharding.fsdp_sharding(shape, mesh, log=False)
    replicate = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    state = jax.jit(init, out_shardings=spec)(jax.device_put(params, spec[0]))
    del params, raw
    fn = jax.jit(
        train,
        in_shardings=(spec, split, replicate, replicate),
        out_shardings=(spec, replicate),
        donate_argnums=(0,),
    )
    plan_sha = hashlib.sha256()
    totals = defaultdict(int)
    batch = None
    for j in range(-1, steps):
        probe = j < 0
        if j != 0:
            batch = inputs.batch(max(j, 0), batch_size)
        if not probe:
            stats = counts(batch)
            require(
                stats["history_actions"] > 0 and stats["requested_actions"] + stats["status_only"] > 0,
                "missing branches",
            )
            for k, v in stats.items():
                totals[k] += v
            plan_sha.update(
                array_hash(
                    batch["rgb"],
                    batch["current"]["state"],
                    batch["actions"],
                    batch["mask"],
                    batch["request"],
                    *batch["history"],
                    *[batch["labels"][k] for k in sorted(batch["labels"])],
                    batch["groups"],
                ).encode()
            )
        device_batch = jax.device_put(batch, split)
        with sharding.set_mesh(mesh):
            state, info = fn(state, device_batch, jnp.int32(max(j, 0)), jnp.bool_(probe))
        m = jax.tree.map(float, jax.device_get(info))
        if j <= 0:
            check_grad(m, role, probe)
            atomic(
                root / ("flow_probe.json" if probe else "joint_probe.json"), dict(m, supervision=counts(batch))
            )
        require(all(np.isfinite(x) for x in jax.tree.leaves(m)), "nonfinite update")
        if j == 1:
            for group in (
                "compressor",
                "action_lora",
                "joint_hist_out",
                "joint_local_out",
                "vision",
                "context",
            ) + (("action_base",) if role == "full" else ()):
                require(m["update"][group] > 0, "missing effective update " + group)
            atomic(root / "effective_updates.json", m)
        if probe:
            continue
        count = j + 1
        progress(phase=2, steps=count, training=1, planned=steps, flow=m["flow"], loss=m["loss"])
        if count in (1, 2, steps) or count % 20 == 0:
            snapshot = dict(
                m,
                step=count,
                elapsed_s=time.monotonic() - total_start,
                seen=dict(totals),
                inputs_sha=plan_sha.hexdigest(),
            )
            atomic(root / "train_progress.json", snapshot)
            print(json.dumps(snapshot), flush=True)
        if count in (200, steps):
            out = OUT / "checkpoints" / role / str(count)
            write_checkpoint(state[2], out, dict(meta, step=count, inputs_sha=plan_sha.hexdigest()))
            atomic(root / f"milestone_{count}.json", dict(snapshot, checkpoint_written=True))
    progress(phase=3, steps=steps, training=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["full", "partial"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    main(args.role, args.batch, args.steps)
