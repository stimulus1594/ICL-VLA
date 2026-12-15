"""Inference latency of the evaluation policy (M3), batch 1, one GPU.

Measures, after compilation:
  demo_cache   the demo block's KV cache (SigLIP on 16 demo frames + compressors + context expert); once per task
  infer        one action chunk with the cached demo KV (current prefix + 10 Euler steps), incl. host transfer
  no_cache     the same chunk recomputing the demo block every call (what the cache saves)
The current observation is the first frame of the S1 demonstration.

  python -m contextflow.latency --config cf_a --checkpoint outputs/checkpoints/cf_a/smoke/299 --out outputs/report/m3_latency_cf_a.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np


def _stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "median_ms": round(float(np.median(a)), 1), "p90_ms": round(float(np.percentile(a, 90)), 1),
            "min_ms": round(float(a.min()), 1)}


def _timed(fn, n: int) -> tuple[float, list[float]]:
    t = time.perf_counter()
    jax.block_until_ready(fn())
    first = (time.perf_counter() - t) * 1e3
    out = []
    for _ in range(n):
        t = time.perf_counter()
        jax.block_until_ready(fn())
        out.append((time.perf_counter() - t) * 1e3)
    return round(first, 1), out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from contextflow import data as _data
    from contextflow.model import CFObservation
    from contextflow.policy import ContextFlowPolicy

    t = time.perf_counter()
    policy = ContextFlowPolicy(args.config, args.checkpoint, demo="task")
    load_s = time.perf_counter() - t
    s1 = policy.tasks.splits["held_out"]["S1"]
    ep = _data.find_episode(policy.tasks.data_dir, s1["demo_lerobot_episode_index"])
    image, wrist = ep.load("top_image")[0], ep.load("wrist_image")[0]
    state, prompt = ep.load("state")[0], ep.prompt
    res = {"config": args.config, "checkpoint": args.checkpoint, "device": str(jax.devices()[0].device_kind),
           "batch": 1, "num_steps": policy.num_steps, "load_s": round(load_s, 1)}

    if policy.mc.use_demo:
        t = time.perf_counter()
        policy.set_task(s1["suite"], s1["suite_task_id"])
        res["set_task_first_s"] = round(time.perf_counter() - t, 2)  # disk reads + compile + run
        d = _data.demo_arrays(ep, policy.norm_stats, frames=policy.mc.demo_frames, steps=policy.mc.demo_steps)
        demo = jax.tree.map(lambda x: jnp.asarray(x)[None], d)
        demo_obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None, **demo})
        first, ms = _timed(lambda: policy._demo_cache(demo_obs), args.n)
        res["demo_cache"] = {"first_ms": first, **_stats(ms)}

    first, ms = _timed(lambda: policy.infer(image, wrist, state, prompt)[0], args.n)
    res["infer"] = {"first_ms": first, **_stats(ms)}
    actions = policy.infer(image, wrist, state, prompt)[0]
    res["action_chunk_shape"] = list(actions.shape)
    res["actions_finite"] = bool(np.isfinite(actions).all())

    if policy.mc.use_demo:
        cur = policy.transform.current(image, wrist, state, prompt)
        full = CFObservation.from_dict({**jax.tree.map(lambda x: jnp.asarray(x)[None], cur), **demo})
        rng = jax.random.key(0)
        first, ms = _timed(lambda: policy._sample(rng, full, num_steps=policy.num_steps, cache=None), args.n)
        res["no_cache"] = {"first_ms": first, **_stats(ms)}

    print(json.dumps(res, indent=1))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
