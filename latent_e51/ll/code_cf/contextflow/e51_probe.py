"""E5.1 offline probe (latent_e51/GOAL_train.md section 1.5): does e51_h read the latent variable of the scene from the
failed attempt it is given? A diagnostic only (never a reason to stop).

  python -m contextflow.e51_probe --step 5000 --out $R/outputs/report/e51_probe_5000.json        (one GPU)

Validation split only (init states 30-34 of data/e51; never trained on). For every target frame the flow-matching loss
(averaged over the 50-step action chunk, as in training; contextflow.e71_step0.loss_given) of the model at the given
step is computed with three contexts, the noise and flow time fixed per frame, no image augmentation:
  L1  every frame of every expert success of hidden goal g in a validation scene (group, init state i), instruction "":
      (a) a failure of the same scene under g (uniform among hidden.<g>.failures);
      (b) an attempt of another validation scene of the same group (init state i' != i), uniform among all attempts
          of those scenes, so the candidate it completed has nothing to do with g;
      (c) the empty context.
  L2  every 4th frame (steps 0, 4, 8, ...) of every compensated expert success of the validation scenes (task, init
      state i, signed theta) with at least one B0 failure, the task's instruction:
      (a) a B0 failure (without compensation) of the same scene (uniform);
      (b) a B0 failure of the same task, another validation init state i' != i, any training angle (uniform);
      (c) the empty context.
The failures are drawn per frame with np.random.default_rng([part, frame number]) (part 1 = L1, 2 = L2); the noise
and time of frame n with jax.random.key(part * 1_000_000 + n). Reported per part: the mean losses, (b) - (a) and
(c) - (a) averaged over frames, 95% intervals from resampling scenes with replacement (e71_probe.scene_bootstrap: 2000
resamples, np.random.default_rng(0)); scenes are (group, init state) for L1 and (task, init state, theta) for L2. If
the model reads what is specific to the scene, (a) gives the lowest loss.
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
from contextflow.e71_data import load_attempt, load_index
from contextflow.e71_probe import scene_bootstrap
from contextflow.e71_step0 import loss_given
from contextflow.history import attempt_context
from contextflow.model import CFObservation
from libero_icl.episodes import action_chunk

VAL_INITS = range(30, 35)
L2_EVERY = 4


def _frames(e51_dir: str, rec: dict, every: int):
    d = os.path.join(e51_dir, rec["dir"])
    top = np.load(os.path.join(d, "top_image.npy"), mmap_mode="r")
    wrist = np.load(os.path.join(d, "wrist_image.npy"), mmap_mode="r")
    state = np.load(os.path.join(d, "state.npy"))
    acts = np.load(os.path.join(d, "actions.npy"))
    return top, wrist, state, acts, range(0, len(state), every)


def probe_items(e51_dir: str, horizon: int) -> tuple[dict[str, list[dict]], dict]:
    """part ("l1", "l2") -> target frames with their (a) / (b) contexts (attempt records with dir)."""
    idx = load_index(e51_dir)
    val = [s for s in idx["scenes"] if s["split"] == "val"]
    if {s["init_state"] for s in val} - set(VAL_INITS):
        raise ValueError("validation scenes outside init states 30-34")
    items = {"l1": [], "l2": []}
    # L1
    l1 = [s for s in val if s["kind"] == "l1"]
    n = 0
    for s in l1:
        others = [a for o in l1 if o["group"] == s["group"] and o["init_state"] != s["init_state"] for a in o["attempts"]]
        for g, r in s["hidden"].items():
            fails = [s["attempts"][f["attempt"]] for f in r["failures"]]
            for j in r["targets"]:
                top, wrist, state, acts, steps = _frames(e51_dir, s["attempts"][j], 1)
                for step in steps:
                    rng = np.random.default_rng([1, n])
                    fa = fails[int(rng.integers(len(fails)))] if fails else None
                    fb = others[int(rng.integers(len(others)))] if others else None
                    items["l1"].append({"frame": n, "scene": f"{s['group']}/{s['init_state']}", "hidden": g,
                                        "step": step, "top": top[step], "wrist": wrist[step], "state": state[step],
                                        "chunk": action_chunk(acts, step, horizon)[:, :7], "prompt": "", "a": fa,
                                        "b": fb, "b_completed": None if fb is None else fb.get("first_goal")})
                    n += 1
    # L2
    l2 = [s for s in val if s["kind"] == "l2"]
    n = 0
    for s in l2:
        if not s["failures"]:
            continue
        fails = [s["attempts"][j] for j in s["failures"]]
        others = [o["attempts"][j] for o in l2 if o["task"] == s["task"] and o["init_state"] != s["init_state"]
                  for j in o["failures"]]
        for j in s["targets"]:
            top, wrist, state, acts, steps = _frames(e51_dir, s["attempts"][j], L2_EVERY)
            for step in steps:
                rng = np.random.default_rng([2, n])
                fa = fails[int(rng.integers(len(fails)))]
                fb = others[int(rng.integers(len(others)))] if others else None
                items["l2"].append({"frame": n, "scene": f"{s['task']}/{s['init_state']}/{s['theta_deg']:+g}",
                                    "step": step, "top": top[step], "wrist": wrist[step], "state": state[step],
                                    "chunk": action_chunk(acts, step, horizon)[:, :7], "prompt": s["prompt"], "a": fa,
                                    "b": fb})
                n += 1
    info = {"val_scenes": {"l1": len(l1), "l2": len(l2)},
            "l2_val_scenes_with_failure": sum(bool(s["failures"]) for s in l2),
            "l2_target_frames_all_steps": sum(s["attempts"][j]["length"] for s in l2 if s["failures"] for j in s["targets"]),
            "frames": {k: len(v) for k, v in items.items()},
            "frames_without_b": {k: sum(x["b"] is None for x in v) for k, v in items.items()}}
    return items, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="e51_h")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    t0 = time.time()
    e51_config.require(a.config)
    cfg = _config.get_config(a.config)
    ckpt = cfg.checkpoint_dir / str(a.step) / "params"
    ns = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tr = _data.CFTransform(ns, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    items, info = probe_items(cfg.e51_dir, cfg.model.action_horizon)
    print(json.dumps(info), flush=True)
    model = cfg.model.load(_model_params(str(ckpt)))
    model.eval()

    @nnx.jit
    def run(model, obs, acts, nz, tm):
        return loss_given(model, obs, acts, nz, tm)

    cache: dict[str, dict] = {}

    def context(rec):
        if rec is None:
            return _data.empty_demo(cfg.model.demo_frames, cfg.model.demo_steps)
        if rec["dir"] not in cache:
            cache[rec["dir"]] = attempt_context(load_attempt(cfg.e51_dir, rec, mmap=False), ns,
                                                frames=cfg.model.demo_frames, steps=cfg.model.demo_steps)
        return cache[rec["dir"]]

    res = {"what": "latent_e51/GOAL_train.md section 1.5 offline probe", "config": a.config, "step": a.step,
           "checkpoint": str(ckpt), "host": platform.node(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "code_cf": subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(__file__)), "describe", "--tags",
                                      "--always", "--dirty"], capture_output=True, text=True).stdout.strip(), **info}
    for part, its in items.items():
        off = (1 if part == "l1" else 2) * 1_000_000
        losses = {k: np.full(len(its), np.nan) for k in ("a", "b", "c")}
        cache.clear()
        for s in range(0, len(its), a.batch):
            chunk = its[s: s + a.batch]
            cur = [tr.current(x["top"], x["wrist"], x["state"], x["prompt"]) for x in chunk]
            acts = jnp.asarray(np.stack([tr.actions(x["chunk"]) for x in chunk]))
            keys = [jax.random.key(off + x["frame"]) for x in chunk]
            nz = jnp.stack([jax.random.normal(jax.random.split(k)[0], acts.shape[1:]) for k in keys])
            tm = jnp.stack([jax.random.beta(jax.random.split(k)[1], 1.5, 1, ()) * 0.999 + 0.001 for k in keys])
            for kind in ("a", "b", "c"):
                rows = [dict(c, **context(None if kind == "c" else x[kind])) for c, x in zip(cur, chunk)]
                batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(v) for v in xs])), *rows)
                loss = np.asarray(run(model, CFObservation.from_dict(batch), acts, nz, tm), np.float64).mean(axis=-1)
                losses[kind][s: s + len(chunk)] = loss
            if (s // a.batch) % 20 == 0:
                print(f"{part} {s + len(chunk)}/{len(its)} frames ({time.time() - t0:.0f}s)", flush=True)
        for kind in ("a", "b"):  # a missing context (no failure to draw from): dropped, not the empty context
            losses[kind][np.array([x[kind] is None for x in its], dtype=bool)] = np.nan
        scenes = [x["scene"] for x in its]
        out = {"frames": len(its), "scenes": len(set(scenes)), "mean_loss": {k: float(np.nanmean(v)) for k, v in losses.items()}}
        for name, (x, y) in {"b_minus_a": ("b", "a"), "c_minus_a": ("c", "a")}.items():
            m = ~np.isnan(losses[x]) & ~np.isnan(losses[y])
            diff = (losses[x] - losses[y])[m]
            sc = [q for q, keep in zip(scenes, m) if keep]
            out[name] = {"mean": float(diff.mean()), "ci95_scene_bootstrap": scene_bootstrap(diff, sc),
                         "frames": int(m.sum()), "scenes": len(set(sc)),
                         "per_scene_mean": {q: float(diff[[j for j, t in enumerate(sc) if t == q]].mean())
                                            for q in sorted(set(sc))}}
        if part == "l1":  # (b) by whether the other scene's attempt completed this target's hidden goal
            m = ~np.isnan(losses["b"]) & ~np.isnan(losses["a"])
            same = np.array([x["b_completed"] == x["hidden"] for x in its], dtype=bool)
            out["b_minus_a_by_b_completed_hidden"] = {
                str(flag): {"frames": int((m & (same == flag)).sum()),
                            "mean": float((losses["b"] - losses["a"])[m & (same == flag)].mean())
                            if (m & (same == flag)).any() else None} for flag in (True, False)}
        res[part] = out
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:4000], flush=True)


def _model_params(path: str):
    from openpi.models import model as _model

    return _model.restore_params(path, dtype=jnp.bfloat16)


if __name__ == "__main__":
    main()
