"""E7.1 offline probe (libero_latent GOAL_e71.md section 1.4): does e71_h read the scene-specific information in the
failed attempt it is given? A diagnostic only.

  python -m contextflow.e71_probe --step 5000 --out $LL/outputs/report/e71_probe_5000.json        (one GPU)

Targets: every frame of every successful attempt of the validation-split mixed scenes (init states 27-29 of the 10
E0.4 tasks; never trained on). For each frame the flow-matching loss (averaged over the 50-step action chunk, as in
training) of e71_h at the given step is computed with
three contexts, with the noise and flow time fixed per frame (jax.random.key(frame number)) and no image augmentation:
  (a) a failed attempt of the same scene;
  (b) a failed attempt of another validation scene of the same task (init state 27-29, any class);
  (c) the empty context.
The failures of (a) and (b) are drawn uniformly per frame with np.random.default_rng([0, frame number]); every scene's
frames use the same rule. Reported per step: the mean losses, (b) - (a) and (c) - (a) averaged over frames, and 95%
intervals from resampling scenes with replacement (2000 resamples, np.random.default_rng(0), percentiles 2.5 / 97.5).
If the model reads what is specific to the scene, (a) should give the lowest loss.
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
from contextflow import e71_config  # noqa: F401  (registers e71_h)
from contextflow import e71_data
from contextflow.e71_step0 import loss_given
from contextflow.history import attempt_context
from contextflow.model import CFObservation
from libero_icl.episodes import action_chunk
from openpi.models import model as _model

VAL_INITS = (27, 28, 29)


def probe_items(e71_dir: str, tr: _data.CFTransform, horizon: int) -> tuple[list[dict], dict]:
    """Target frames of the validation mixed scenes and their (a) / (b) failures."""
    idx = e71_data.load_index(e71_dir)
    val = [s for s in idx["scenes"] if s["split"] == "val"]
    if {s["init_state"] for s in val} - set(VAL_INITS):
        raise ValueError("validation scenes outside init states 27-29")
    fails = {(s["task"], s["init_state"]): [a for a in s["attempts"] if not a["success"]] for s in val}
    items, n = [], 0
    for s in val:
        if s["class"] != "mixed":
            continue
        key = (s["task"], s["init_state"])
        others = [a for (t, i), v in fails.items() if t == s["task"] and i != s["init_state"] for a in v]
        for a in s["attempts"]:
            if not a["success"]:
                continue
            d = os.path.join(e71_dir, a["dir"])
            top = np.load(os.path.join(d, "top_image.npy"), mmap_mode="r")
            wrist = np.load(os.path.join(d, "wrist_image.npy"), mmap_mode="r")
            state = np.load(os.path.join(d, "state.npy"))
            acts = np.load(os.path.join(d, "actions.npy"))
            for step in range(len(state)):
                rng = np.random.default_rng([0, n])
                fa = fails[key][int(rng.integers(len(fails[key])))]
                fb = others[int(rng.integers(len(others)))] if others else None
                items.append({"frame": n, "task": s["task"], "init_state": s["init_state"], "attempt": a["attempt"],
                              "step": step, "top": top[step], "wrist": wrist[step], "state": state[step],
                              "chunk": action_chunk(acts, step, horizon)[:, :7], "prompt": s["prompt"],
                              "a": fa, "b": fb})
                n += 1
    info = {"val_scenes": len(val), "mixed_val_scenes": sum(s["class"] == "mixed" for s in val),
            "scenes_used": sorted({(x["task"], x["init_state"]) for x in items}), "frames": len(items),
            "frames_without_b": sum(x["b"] is None for x in items)}
    return items, info


def scene_bootstrap(per_frame: np.ndarray, scenes: list, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of the mean over frames, scenes resampled with replacement."""
    keys = sorted(set(scenes))
    by = {k: per_frame[[i for i, s in enumerate(scenes) if s == k]] for k in keys}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(len(keys), size=len(keys))
        vals = np.concatenate([by[keys[j]] for j in pick])
        means.append(float(vals.mean()))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="e71_h")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    t0 = time.time()
    cfg = _config.get_config(a.config)
    ckpt = cfg.checkpoint_dir / str(a.step) / "params"
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    items, info = probe_items(cfg.e71_dir, tr, cfg.model.action_horizon)
    model = cfg.model.load(_model.restore_params(str(ckpt), dtype=jnp.bfloat16))
    model.eval()

    @nnx.jit
    def run(model, obs, acts, nz, tm):
        return loss_given(model, obs, acts, nz, tm)

    cache: dict[str, dict] = {}

    def context(rec):
        if rec is None:
            return _data.empty_demo(cfg.model.demo_frames, cfg.model.demo_steps)
        if rec["dir"] not in cache:
            cache[rec["dir"]] = attempt_context(e71_data.load_attempt(cfg.e71_dir, rec, mmap=False), ns,
                                                frames=cfg.model.demo_frames, steps=cfg.model.demo_steps)
        return cache[rec["dir"]]

    losses = {k: np.full(len(items), np.nan) for k in ("a", "b", "c")}
    for s in range(0, len(items), a.batch):
        chunk = items[s: s + a.batch]
        cur = [tr.current(x["top"], x["wrist"], x["state"], x["prompt"]) for x in chunk]
        acts = jnp.asarray(np.stack([tr.actions(x["chunk"]) for x in chunk]))
        keys = [jax.random.key(x["frame"]) for x in chunk]
        nz = jnp.stack([jax.random.normal(jax.random.split(k)[0], acts.shape[1:]) for k in keys])
        tm = jnp.stack([jax.random.beta(jax.random.split(k)[1], 1.5, 1, ()) * 0.999 + 0.001 for k in keys])
        for kind in ("a", "b", "c"):
            # (b) missing (no other validation scene of the task has a failure): empty context, dropped below
            rows = [dict(c, **context(None if kind == "c" else x[kind])) for c, x in zip(cur, chunk)]
            batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(v) for v in xs])), *rows)
            obs = CFObservation.from_dict(batch)
            # per frame: the flow-matching loss averaged over the 50-step chunk (the training loss averages it too)
            l = np.asarray(run(model, obs, acts, nz, tm), np.float64).mean(axis=-1)
            losses[kind][s: s + len(chunk)] = l
        if (s // a.batch) % 20 == 0:
            print(f"{s + len(chunk)}/{len(items)} frames ({time.time() - t0:.0f}s)", flush=True)
    has_b = np.array([x["b"] is not None for x in items])
    losses["b"][~has_b] = np.nan
    scenes = [(x["task"], x["init_state"]) for x in items]
    res = {"what": "GOAL_e71.md section 1.4 offline probe", "config": a.config, "step": a.step, "checkpoint": str(ckpt),
           "host": platform.node(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "code_cf": subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(__file__)), "describe", "--tags",
                                      "--always", "--dirty"], capture_output=True, text=True).stdout.strip(),
           **info, "mean_loss": {k: float(np.nanmean(v)) for k, v in losses.items()}}
    for name, (x, y) in {"b_minus_a": ("b", "a"), "c_minus_a": ("c", "a")}.items():
        m = ~np.isnan(losses[x]) & ~np.isnan(losses[y])
        diff = (losses[x] - losses[y])[m]
        sc = [s for s, keep in zip(scenes, m) if keep]
        res[name] = {"mean": float(diff.mean()), "ci95_scene_bootstrap": scene_bootstrap(diff, sc), "frames": int(m.sum()),
                     "scenes": len(set(sc)),
                     "per_scene_mean": {f"{t}/{i}": float(diff[[j for j, s in enumerate(sc) if s == (t, i)]].mean())
                                        for t, i in sorted(set(sc))}}
    res["scenes_used"] = [list(s) for s in res["scenes_used"]]
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("scenes_used",)}, indent=1)[:3000], flush=True)


if __name__ == "__main__":
    main()
