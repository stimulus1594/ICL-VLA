"""E7.1 step-0 check (libero_latent GOAL_e71.md section 1.2): with an empty context, the E7.1 model initialised from B0
gives B0's loss and actions, within the bf16 error of B0 itself.

  python -m contextflow.e71_step0 --data e71 --out $LL/outputs/report/e71_step0.json      (one GPU)

1. Models. B0: config b0's model with the B0 step 29999 params. E7.1: e71_nh's model (the same for e71_h) built and
   initialised exactly as contextflow/train.py does at step 0 (key(seed) -> split -> split, create, merge_pretrained
   with the same params; the three compressors keep their random initialisation). Parameters as train.py holds them
   (as restored, frozen ones in bf16), computation in the model dtype (bf16).
2. One batch of 32 samples. --data e71: indices 0..31 of the E7.1 training data (E71Dataset with history=False, the
   empty context of NH; H draws the same targets); --data e51: the same for the E5.1 training data (E51Dataset,
   latent_e51/GOAL_train.md section 1.4; the model is e51_nh's, which is e71_nh's structure and initialisation);
   --data libero4: 32 frames spread over B0's training data. Fixed
   noise [32, 50, 32] and flow time [32] from jax.random.key(0); no image augmentation (train=False), so that a sample
   gives the same inputs in a batch of any size.
3. Per-sample flow-matching loss (compute_loss's computation with the given noise and time, see loss_given) and the
   sampled action chunk (sample_actions, 10 steps, the given noise) of
     B0 on the 32 samples, B0 on samples 0..15 as a batch of 16 (baseline: the same samples, another batch size), and
     E7.1 with the empty context on the 32 samples.
4. Criterion (section 1.2): max |E7.1 - B0| <= 10 x max |B0 batch 16 - B0 batch 32| on samples 0..15, for the loss and
   for the actions; mean absolute differences are reported too.
5. Control: the E7.1 model with a real context (the demo arrays of the first libero4 training episode for every sample)
   must differ from B0, so that a zero difference in 3. is not a comparison of B0 with itself.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import data as _data
from contextflow import e51_config
from contextflow import e71_config
from contextflow.model import CFObservation, merge_pretrained
from openpi.models import model as _model
from openpi.models import pi0
from openpi.shared import nnx_utils


def loss_given(model, obs: CFObservation, actions, noise, time_):
    """ContextFlow.compute_loss (train=False) with the noise and time given instead of drawn from the key."""
    images = model._current_images(None, obs, train=False)
    te = time_[..., None, None]
    x_t = te * noise + (1 - te) * actions
    u_t = noise - actions
    p_tok, p_mask, p_ar = model.prefix(obs, images)
    s_tok, s_mask, s_ar, adarms = model._embed_actions(x_t, time_, obs.state)
    input_mask = jnp.concatenate([p_mask, s_mask], axis=1)
    ar = jnp.concatenate([p_ar, s_ar], axis=0)
    attn = pi0.make_attn_mask(input_mask, ar)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, s_out), _ = model.PaliGemma.llm([p_tok, s_tok], mask=attn, positions=positions, adarms_cond=[None, adarms])
    v_t = model.action_out_proj(s_out[:, -model.action_horizon:])
    return jnp.mean(jnp.square(v_t - u_t)[..., : model.cfg.loss_dims], axis=-1)


def build(cfg: _config.TrainConfig, params: dict, seed: int):
    """train.py's init at step 0 for cfg (init_rng from key(seed), model key from its split, merge_pretrained)."""
    _, init_rng = jax.random.split(jax.random.key(seed))
    _, model_rng = jax.random.split(init_rng)
    model = cfg.model.create(model_rng)
    graphdef, state = nnx.split(model)
    state.replace_by_pure_dict(merge_pretrained(cfg.model, state.to_pure_dict(), params))
    model = nnx.merge(graphdef, state)
    st = nnx_utils.state_map(nnx.state(model), cfg.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
    nnx.update(model, st)
    model.eval()
    return model


def batch_e71(n: int) -> tuple[list[dict], dict]:
    from contextflow.e71_data import E71Dataset

    cfg = _config.get_config("e71_nh")
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    ds = E71Dataset(cfg.e71_dir, cfg.data_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr, history=False,
                    length=cfg.num_train_steps * cfg.batch_size, seed=cfg.seed)
    items = [ds[i] for i in range(n)]
    return items, {"source": "E71Dataset(history=False) indices 0..%d" % (n - 1), "types": [int(x["e71_type"]) for x in items]}


def batch_e51(n: int) -> tuple[list[dict], dict]:
    from contextflow.e51_data import E51Dataset

    e51_config.require("e51_nh")
    cfg = _config.get_config("e51_nh")
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    ds = E51Dataset(cfg.e51_dir, cfg.data_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr, history=False,
                    length=cfg.num_train_steps * cfg.batch_size, seed=cfg.seed)
    items = [ds[i] for i in range(n)]
    return items, {"source": "E51Dataset(history=False) indices 0..%d" % (n - 1), "types": [int(x["e51_type"]) for x in items],
                   "e51_dir": cfg.e51_dir}


def batch_libero4(n: int) -> tuple[list[dict], dict]:
    cfg = _config.get_config("b0")
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    ds = _data.CFDataset(cfg.data_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr, use_demo=False)
    idx = np.round(np.linspace(0, len(ds) - 1, n)).astype(int)
    items = []
    for i in idx:
        x = ds[int(i)]
        x.update(_data.empty_demo())
        items.append(x)
    return items, {"source": f"CFDataset libero4 ({len(ds)} frames), indices {idx.tolist()}"}


def stack(items: list[dict], keys) -> dict:
    return {k: jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *[it[k] for it in items])
            for k in keys}


def git(path: str) -> str:
    r = subprocess.run(["git", "-C", path, "describe", "--tags", "--always", "--dirty"], capture_output=True, text=True)
    return r.stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["e71", "e51", "libero4"], default="e71")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=32)
    a = p.parse_args()
    t0 = time.time()
    b0_cfg, e_cfg = _config.get_config("b0"), _config.get_config("e51_nh" if a.data == "e51" else "e71_nh")
    assert e_cfg.model == e71_config.E71_MODEL and e_cfg.init_params == e71_config.B0_PARAMS and e_cfg.seed == b0_cfg.seed
    params = _model.restore_params(e_cfg.init_params, restore_type=np.ndarray)
    b0 = build(b0_cfg, params, b0_cfg.seed)
    e71 = build(e_cfg, params, e_cfg.seed)
    del params
    items, src = {"e71": batch_e71, "e51": batch_e51, "libero4": batch_libero4}[a.data](a.n)
    cur = ("image", "image_mask", "tokens", "token_mask")
    demo = ("demo_images", "demo_state", "demo_actions", "demo_mask")
    obs_b0 = CFObservation.from_dict(stack(items, cur))
    obs_e = CFObservation.from_dict(stack(items, cur + demo))
    assert not bool(np.asarray(obs_e.demo_mask).any()), "the E7.1 inputs must have the empty context"
    actions = jnp.asarray(np.stack([x["actions"] for x in items]))
    k_noise, k_time = jax.random.split(jax.random.key(0))
    noise = jax.random.normal(k_noise, actions.shape)
    time_ = jax.random.beta(k_time, 1.5, 1, actions.shape[:1]) * 0.999 + 0.001
    h = a.n // 2

    def sub(o: CFObservation, n: int) -> CFObservation:
        return jax.tree.map(lambda x: x[:n], o)

    @nnx.jit
    def run(model, obs, acts, nz, tm):
        return loss_given(model, obs, acts, nz, tm), model.sample_actions(None, obs, num_steps=10, noise=nz)

    from libero_icl.episodes import list_episodes

    ep = list_episodes(e_cfg.data_dir, e_cfg.train_task_ids()[:1])[0]
    ns = _data.load_norm_stats(f"{e_cfg.norm_stats_dir}/norm_stats.json")
    ctx = _data.demo_arrays(ep, ns, frames=e_cfg.model.demo_frames, steps=e_cfg.model.demo_steps)
    obs_c = CFObservation.from_dict(stack([dict(it, **ctx) for it in items], cur + demo))
    out = {}
    for name, model, obs, n in (("b0_32", b0, obs_b0, a.n), ("b0_16", b0, sub(obs_b0, h), h), ("e71_32", e71, obs_e, a.n),
                                ("e71_ctx_32", e71, obs_c, a.n)):
        l, acts = run(model, obs, actions[:n], noise[:n], time_[:n])
        out[name] = (np.asarray(l, np.float64), np.asarray(acts, np.float64))
    lb, ab = out["b0_32"]
    l16, a16 = out["b0_16"]
    le, ae = out["e71_32"]
    lc, ac = out["e71_ctx_32"]

    def d(x, y):
        return {"max_abs": float(np.max(np.abs(x - y))), "mean_abs": float(np.mean(np.abs(x - y)))}

    res = {
        "what": "GOAL_e71.md section 1.2 step-0 check: E7.1 structure with the empty context vs B0 (same inputs, noise, time)"
                + ("; E5.1 data and config e51_nh (latent_e51/GOAL_train.md section 1.4)" if a.data == "e51" else ""),
        "config": e_cfg.name, "xla_flags": os.environ.get("XLA_FLAGS"),
        "data": src, "n": a.n, "host": platform.node(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jax_devices": [str(x) for x in jax.devices()], "code_cf": git(os.path.dirname(os.path.dirname(__file__))),
        "b0_params": e_cfg.init_params, "e71_model": str(e_cfg.model), "dtype": e_cfg.model.dtype,
        "loss_b0_mean": float(lb.mean()), "loss_e71_mean": float(le.mean()),
        "baseline_b0_16_vs_32": {"loss": d(l16, lb[:h]), "actions": d(a16, ab[:h])},
        "e71_vs_b0_all": {"loss": d(le, lb), "actions": d(ae, ab)},
        "e71_vs_b0_first_half": {"loss": d(le[:h], lb[:h]), "actions": d(ae[:h], ab[:h])},
        "control_e71_with_context_vs_b0": {"loss": d(lc, lb), "actions": d(ac, ab), "context_episode": str(ep.path)},
        "per_sample_loss": {"b0_32": lb.tolist(), "b0_16": l16.tolist(), "e71_32": le.tolist()},
        "seconds": round(time.time() - t0, 1),
    }
    ratio = {}
    for k in ("loss", "actions"):
        base = res["baseline_b0_16_vs_32"][k]["max_abs"]
        diff = res["e71_vs_b0_all"][k]["max_abs"]
        ratio[k] = None if base == 0 else diff / base
    res["ratio_to_baseline"] = ratio
    res["criterion"] = "max |E7.1 - B0| <= 10 x max |B0 batch 16 - B0 batch 32| for the loss and the actions"
    res["ok"] = all(res["e71_vs_b0_all"][k]["max_abs"] <= 10 * res["baseline_b0_16_vs_32"][k]["max_abs"]
                    for k in ("loss", "actions")) and res["control_e71_with_context_vs_b0"]["actions"]["max_abs"] > 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_sample_loss"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
