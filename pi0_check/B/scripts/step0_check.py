"""Step-0 check of GOAL.md 4.4 (the 4.2 equivalence again, on the real weights): pi0_base in our pi0 path (pc_b36, set
up as training sets it up: merge_pretrained into a fresh model) and in openpi's pi0.Pi0(Pi0Config(pi05=False)), the
first training batch of pc_b36 (CFDataLoader with the training seed, i.e. the batch of step 0), the same rng: the loss
over the first 7 action dimensions (no augmentation, train=False) and sample_actions must agree to < 1e-5 in float32
(CPU). Also reported: our loss with the training augmentation and the step-0 rng, next to the training log's
"Step 0: loss=" (bf16 on GPU, so close, not equal). Writes outputs/report/step0_check.json.
openpi's LIBERO input for pi0 has a third camera (right wrist, zeros, masked out); ours has two. Masked tokens take no
part in the attention, but they change the length of the reductions, so float32 results differ by rounding. To separate
that from a real difference, openpi's model is also run with the third camera left out (preprocess_observation with the
two cameras), i.e. on exactly our token sequence.

  source pi0_check/B/env.sh; cd pi0_check/B/code; JAX_PLATFORMS=cpu python ../scripts/step0_check.py [--batch 32]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import train as _train
from contextflow.model import CAMERAS, merge_pretrained
from openpi.models import model as _model
from openpi.models import pi0_config

PB = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))


class _Capture:
    def __init__(self, lin):
        self.lin, self.out = lin, []

    def __call__(self, x):
        y = self.lin(x)
        self.out.append(y)
        return y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--log", default=str(PB / "logs" / "train_pc_b36.log"))
    args = p.parse_args()
    t0 = time.time()
    cfg = _config.get_config("pc_b36")
    mc = dataclasses.replace(cfg.model, dtype="float32")
    rc = pi0_config.Pi0Config(pi05=False, action_horizon=mc.action_horizon, max_token_len=mc.max_token_len, dtype="float32")
    assert (rc.paligemma_variant, rc.action_expert_variant, rc.action_dim) == (mc.paligemma_variant, mc.action_expert_variant, mc.action_dim)

    # the first training batch (CFDataLoader as in train.main: same dataset, batch size, shuffle seed, workers)
    mesh = jax.sharding.Mesh(jax.devices()[:1], ("batch",))
    loader = _train.CFDataLoader(cfg, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch")))
    obs, actions = next(iter(loader))
    n = args.batch
    obs = jax.tree.map(lambda x: x[:n], obs)
    actions = actions[:n]
    print(f"batch {n} of {cfg.batch_size}, data {time.time() - t0:.0f}s", flush=True)

    # pi0_base -> float32 pure dict; ours via merge_pretrained (training), openpi's via load
    ckpt = _model.restore_params(cfg.init_params, restore_type=np.ndarray)
    ours = mc.create(jax.random.key(0))
    graphdef, state = nnx.split(ours)
    merged = merge_pretrained(mc, state.to_pure_dict(), ckpt)
    flat_m, flat_c = traverse_util.flatten_dict(merged, sep="/"), traverse_util.flatten_dict(ckpt, sep="/")
    assert set(flat_m) == set(flat_c) and all(np.array_equal(np.asarray(flat_m[k]), flat_c[k].astype(np.asarray(flat_m[k]).dtype)) for k in flat_c)
    state.replace_by_pure_dict(merged)
    ours = nnx.merge(graphdef, state)
    ref = rc.load(jax.tree.map(lambda x: np.asarray(x, np.float32), ckpt))
    print(f"models {time.time() - t0:.0f}s", flush=True)

    images = {c: obs.images[c] for c in CAMERAS}
    d = {"image": {"base_0_rgb": np.asarray(images["base_0_rgb"]), "left_wrist_0_rgb": np.asarray(images["left_wrist_0_rgb"]),
                   "right_wrist_0_rgb": np.zeros_like(np.asarray(images["base_0_rgb"]))},
         "image_mask": {"base_0_rgb": np.asarray(obs.image_masks["base_0_rgb"]), "left_wrist_0_rgb": np.asarray(obs.image_masks["left_wrist_0_rgb"]),
                        "right_wrist_0_rgb": np.zeros(n, bool)},
         "state": np.asarray(obs.state), "tokenized_prompt": np.asarray(obs.tokens), "tokenized_prompt_mask": np.asarray(obs.token_mask)}
    ro = _model.Observation.from_dict(jax.tree.map(jnp.asarray, d))

    rng = jax.random.key(123)
    ours.action_out_proj, ref.action_out_proj = _Capture(ours.action_out_proj), _Capture(ref.action_out_proj)
    l_ours = ours.compute_loss(rng, obs, actions, train=False)
    l_ref32 = ref.compute_loss(rng, ro, actions, train=False)
    v_ours, v_ref = ours.action_out_proj.out[-1], ref.action_out_proj.out[-1]
    ours.action_out_proj, ref.action_out_proj = ours.action_out_proj.lin, ref.action_out_proj.lin
    _, noise_rng, _ = jax.random.split(rng, 3)
    u_t = jax.random.normal(noise_rng, actions.shape) - actions
    assert np.allclose(np.asarray(jnp.mean(jnp.square(v_ref - u_t), -1)), np.asarray(l_ref32), rtol=1e-5, atol=1e-6)
    l_ref = jnp.mean(jnp.square(v_ref - u_t)[..., :7], axis=-1)
    print(f"loss {time.time() - t0:.0f}s", flush=True)
    a_ours = ours.sample_actions(jax.random.key(5), obs, num_steps=10)
    a_ref = ref.sample_actions(jax.random.key(5), ro, num_steps=10)
    print(f"sample_actions {time.time() - t0:.0f}s", flush=True)

    # openpi's model on our token sequence: the same observation without the masked third camera
    orig_pre = _model.preprocess_observation
    two = ("base_0_rgb", "left_wrist_0_rgb")
    _model.preprocess_observation = lambda rng_, o, *, train=False, image_keys=two, **k: orig_pre(rng_, o, train=train, image_keys=image_keys, **k)
    try:
        ro2 = dataclasses.replace(ro, images={k: ro.images[k] for k in two}, image_masks={k: ro.image_masks[k] for k in two})
        ref.action_out_proj = _Capture(ref.action_out_proj)
        l_ref2_32 = ref.compute_loss(rng, ro2, actions, train=False)
        v_ref2 = ref.action_out_proj.out[-1]
        ref.action_out_proj = ref.action_out_proj.lin
        a_ref2 = ref.sample_actions(jax.random.key(5), ro2, num_steps=10)
    finally:
        _model.preprocess_observation = orig_pre
    l_ref2 = jnp.mean(jnp.square(v_ref2 - u_t)[..., :7], axis=-1)
    print(f"two-camera openpi {time.time() - t0:.0f}s", flush=True)

    # training-time loss of step 0 (augmentation, rng of train.main / train_step), float32 on CPU
    train_rng = jax.random.split(jax.random.key(cfg.seed))[0]
    l_train = float(jnp.mean(ours.compute_loss(jax.random.fold_in(train_rng, 0), obs, actions, train=True)))
    log_loss = None
    lp = pathlib.Path(args.log)
    if lp.exists():
        m = re.search(r"Step 0: .*?loss=([0-9.]+)", lp.read_text(errors="replace"))
        log_loss = float(m.group(1)) if m else None
    res = {
        "config": "pc_b36", "init_params": cfg.init_params, "batch": n, "dtype": "float32", "device": str(jax.devices()[0]),
        "loss_7dims_ours": float(jnp.mean(l_ours)), "loss_7dims_openpi": float(jnp.mean(l_ref)),
        "loss_7dims_max_abs_diff": float(jnp.abs(l_ours - l_ref).max()),
        "v_t_max_abs_diff": float(jnp.abs(v_ours - v_ref).max()), "v_t_max_abs": float(jnp.abs(v_ref).max()),
        "sample_actions_max_abs_diff": float(jnp.abs(a_ours - a_ref).max()), "sample_actions_max_abs": float(jnp.abs(a_ref).max()),
        "loss_32dims_openpi": float(jnp.mean(l_ref32)),
        "two_camera_openpi": {
            "loss_7dims_max_abs_diff_vs_ours": float(jnp.abs(l_ours - l_ref2).max()),
            "v_t_max_abs_diff_vs_ours": float(jnp.abs(v_ours - v_ref2).max()),
            "sample_actions_max_abs_diff_vs_ours": float(jnp.abs(a_ours - a_ref2).max()),
            "sample_actions_max_abs_diff_vs_three_camera_openpi": float(jnp.abs(a_ref - a_ref2).max()),
            "loss_32dims_max_abs_diff_vs_three_camera_openpi": float(jnp.abs(l_ref32 - l_ref2_32).max()),
        },
        "train_step0_loss_ours_cpu_f32_augmented": l_train, "train_log_step0_loss_bf16_gpu": log_loss,
        "seconds": round(time.time() - t0),
    }
    # GOAL.md 4.4: the step-0 loss of B36 equals openpi pi0's on the same batch and parameters
    res["pass_loss"] = res["loss_7dims_max_abs_diff"] < 1e-5
    res["pass_sample_actions_three_camera"] = res["sample_actions_max_abs_diff"] < 1e-5
    res["pass_sample_actions_two_camera"] = res["two_camera_openpi"]["sample_actions_max_abs_diff_vs_ours"] < 1e-5
    (PB / "outputs" / "report").mkdir(parents=True, exist_ok=True)
    (PB / "outputs" / "report" / "step0_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
