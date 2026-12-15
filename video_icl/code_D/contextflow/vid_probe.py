"""Offline demo probe of a video_icl model (GOAL.md 8.6; same method as embodied_icl/outputs/cf_check/demo_probe_a2.py).

Query frames: robot demonstrations of the held-out tasks, used only as queries (never for training): converted episodes
1-3 of each task (episode 0 is the fixed robot demo of the evaluation), 8 frames each at linspace(5, length-10, 8),
with the recorded action chunk. For every query the model predicts an action chunk (10 Euler steps, the same noise in
every condition) under each demo, with and without the instruction:
  true             the task's evaluation demo (human: LIBERO-Ego demo_00; robot_video: top camera of the fixed robot demo)
  other_task       the paired held-out task's demo (splits.json mismatch: S1<->S2, O1<->O2)
  masked           no demo
  shuffled         the true demo's frames in a fixed random order
  same_task_other  another demo of the task (human: demo_01; robot_video: the task's second-smallest episode)
Recorded per (task, instruction, demo): MAE of the first 5 predicted actions (7 dims, unnormalised) against the recorded
actions, and their mean absolute change against the 'true' prediction with the same instruction setting.
Reading: if the error without the instruction grows clearly with other_task, the model reads the video.

  source $VID_ROOT/env.sh; cd $VID_ROOT/code
  CUDA_VISIBLE_DEVICES=0 python -m contextflow.vid_probe --config vid_a --checkpoint .../vid_a/s42/19999 \
      --out $VID_ROOT/outputs/eval/vid_a/s42/probe.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

VARIANTS = ("true", "other_task", "masked", "shuffled", "same_task_other")


def build_demos(pol, kind: str, suite: str, tid: int) -> tuple[dict, dict]:
    """name -> demo dict (numpy, unbatched), name -> description."""
    from contextflow import data as _data

    mc, tasks = pol.mc, pol.tasks
    ego = pol.cfg.ego_frames_dir
    ps, pt = tasks.paired_task(suite, tid)
    if kind == "human":
        src = {"true": f"{suite}/task{tid:02d}/demo_00", "other_task": f"{ps}/task{pt:02d}/demo_00",
               "same_task_other": f"{suite}/task{tid:02d}/demo_01"}
        demos = {k: _data.human_demo_arrays(f"{ego}/{v}.npz", mc.demo_frames) for k, v in src.items()}
    else:
        src = {"true": tasks.demo_episode(suite, tid, "task"), "other_task": tasks.demo_episode(suite, tid, "mismatch"),
               "same_task_other": tasks.demo_episode(suite, tid, "other")}
        demos = {k: _data.robot_video_demo_arrays(_data.find_episode(tasks.data_dir, v), mc.demo_frames) for k, v in src.items()}
    perm = np.random.default_rng(0).permutation(mc.demo_frames)
    assert (perm != np.arange(mc.demo_frames)).any()
    cam = next(iter(demos["true"]["demo_images"]))
    demos["shuffled"] = {**demos["true"], "demo_images": {cam: demos["true"]["demo_images"][cam][perm]}}
    src["shuffled"] = f"{src['true']} frames in order {perm.tolist()}"
    demos["masked"] = _data.empty_demo(mc.demo_frames, mc.demo_steps, cameras=tuple(mc.demo_cameras),
                                       modalities=tuple(mc.demo_modalities))
    src["masked"] = None
    return {k: demos[k] for k in VARIANTS}, {k: src[k] for k in VARIANTS}


def main() -> None:
    import jax
    import jax.numpy as jnp

    from contextflow import data as _data
    from contextflow.model import CFObservation
    from contextflow.policy import ContextFlowPolicy
    from libero_icl.episodes import action_chunk, list_episodes

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", default="S1,S2,O1,O2")
    p.add_argument("--episodes", default="1,2,3", help="converted episode positions of each held-out task")
    p.add_argument("--frames", type=int, default=8)
    args = p.parse_args()

    t0 = time.time()
    pol = ContextFlowPolicy(args.config, args.checkpoint, demo="none")
    kind = "human" if pol.cfg.demo_source == "human" else "robot_video"
    sp = json.load(open(f"{_data.CF_ROOT}/data/splits.json"))["held_out"]
    out = {"config": args.config, "checkpoint": args.checkpoint, "demo_kind": kind, "variants": list(VARIANTS),
           "queries": {}, "demos": {}, "results": {}}
    for name in args.tasks.split(","):
        h = sp[name]
        demos, src = build_demos(pol, kind, h["suite"], h["suite_task_id"])
        out["demos"][name] = src
        caches = {}
        for k, d in demos.items():
            obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                           **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
            caches[k] = pol._demo_cache(obs)
        eps = list_episodes(pol.tasks.data_dir, [h["cf_task_id"]])
        chosen = [eps[int(i)] for i in args.episodes.split(",")]
        out["queries"][name] = []
        res = {(pm, k): [] for pm in ("with", "without") for k in VARIANTS}
        for ep in chosen:
            st, ac = ep.load("state", mmap=False), ep.load("actions", mmap=False)
            top, wr = ep.load("top_image"), ep.load("wrist_image")
            for s in np.linspace(5, ep.length - 10, args.frames).astype(int):
                out["queries"][name].append({"episode_dir": str(ep.path), "frame": int(s)})
                gt = action_chunk(ac, int(s), 50)[:5, :7]
                for pm in ("with", "without"):
                    cur = pol.transform.current(top[s], wr[s], st[s], ep.prompt if pm == "with" else "")
                    obs = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
                    pred = {}
                    for k, c in caches.items():
                        a = np.asarray(pol._sample(jax.random.key(int(s) + 1000 * ep.ep), obs, num_steps=10, cache=c))[0]
                        pred[k] = _data.quantile_unnormalize(a[:5, :7], pol.norm_stats["actions"])
                    for k in VARIANTS:
                        res[(pm, k)].append((float(np.abs(pred[k] - gt).mean()), float(np.abs(pred[k] - pred["true"]).mean())))
        out["results"][name] = {pm: {k: {"mae": float(np.mean([r[0] for r in res[(pm, k)]])),
                                         "change": float(np.mean([r[1] for r in res[(pm, k)]])),
                                         "per_query_mae": [r[0] for r in res[(pm, k)]],
                                         "per_query_change": [r[1] for r in res[(pm, k)]]}
                                     for k in VARIANTS} for pm in ("with", "without")}
        for pm in ("with", "without"):
            line = " | ".join(f"{k}: MAE {out['results'][name][pm][k]['mae']:.4f} change {out['results'][name][pm][k]['change']:.4f}"
                              for k in VARIANTS)
            print(f"{args.config} {name} instruction {pm}: {line}", flush=True)
    names = args.tasks.split(",")
    out["mean_over_tasks"] = {pm: {k: {m: float(np.mean([out["results"][n][pm][k][m] for n in names])) for m in ("mae", "change")}
                                   for k in VARIANTS} for pm in ("with", "without")}
    for pm in ("with", "without"):
        line = " | ".join(f"{k}: MAE {v['mae']:.4f} change {v['change']:.4f}" for k, v in out["mean_over_tasks"][pm].items())
        print(f"{args.config} mean instruction {pm}: {line}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
