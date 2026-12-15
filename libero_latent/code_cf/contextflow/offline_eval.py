"""Offline action error on the held-out tasks (M5; reported, not a pass/fail criterion).

The policy is conditioned exactly as in the closed-loop evaluation (6.3 conditions, demo KV cached per task) and
predicts the action chunk at frames of the task's other demonstrations; the error is against the recorded actions
(environment units, 7 dims): MAE over the first 5 actions (the executed part, replan_steps=5) and over the 50-step chunk.
Query episodes: the first --eps episodes by LeRobot episode_index, skipping the A8 demo and the c6 demo; one frame
every --stride steps. The policy noise is reset for every condition, so all conditions see the same noise draws.
A model without demo input (B0) gets a single 'no_demo' row.

  python -m contextflow.offline_eval --config cf_a --checkpoint outputs/checkpoints/cf_a/run/19999 \
      --conditions c1,c2,c3 --out outputs/report/offline_cf_a.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import jax
import numpy as np

CONDITIONS = {"c1": ("task", 0), "c2": ("none", 0), "c3": ("mismatch", 0), "c4": ("task", 1), "c5": ("full", 0),
              "c6": ("other", 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--conditions", default="c1,c2,c3")
    p.add_argument("--eps", type=int, default=10)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from contextflow import data as _data
    from contextflow.policy import ContextFlowPolicy
    from libero_icl.episodes import action_chunk

    policy = ContextFlowPolicy(args.config, args.checkpoint, demo="task")
    info = policy.tasks
    conds = [c for c in args.conditions.split(",") if c in CONDITIONS] if policy.mc.use_demo else ["no_demo"]
    res = {"args": vars(args), "per_task": {}, "mean": {}}
    for name, h in info.splits["held_out"].items():
        eps = sorted(info.episodes[h["task_index"]])
        queries = [e for e in eps if e not in eps[:2]][: args.eps]  # eps[0]: A8 demo (c1), eps[1]: c6 demo
        frames = []
        for ei in queries:
            ep = _data.find_episode(info.data_dir, ei)
            top, wrist = ep.load("top_image"), ep.load("wrist_image")
            st, ac = ep.load("state", mmap=False), ep.load("actions", mmap=False)
            for s in range(0, ep.length, args.stride):
                frames.append((np.asarray(top[s]), np.asarray(wrist[s]), st[s], action_chunk(ac, s, 50)[:, :7]))
        res["per_task"][name] = {}
        for c in conds:
            if c != "no_demo":
                policy.demo_mode, policy.no_prompt = CONDITIONS[c][0], bool(CONDITIONS[c][1])
                policy.set_task(h["suite"], h["suite_task_id"])
            policy._rng = jax.random.key(0)
            e5, e50 = [], []
            for top, wrist, st, gt in frames:
                pred, _ = policy.infer(top, wrist, st, h["instruction"])
                e5.append(float(np.abs(pred[:5] - gt[:5]).mean()))
                e50.append(float(np.abs(pred - gt).mean()))
            res["per_task"][name][c] = {"mae_5": float(np.mean(e5)), "mae_50": float(np.mean(e50)), "frames": len(frames),
                                        "query_episodes": queries}
            print(f"{name} {c}: MAE(5) {np.mean(e5):.4f}  MAE(50) {np.mean(e50):.4f}  over {len(frames)} frames", flush=True)
    for c in conds:
        res["mean"][c] = {k: float(np.mean([res["per_task"][n][c][k] for n in res["per_task"]])) for k in ("mae_5", "mae_50")}
        print(f"mean {c}: MAE(5) {res['mean'][c]['mae_5']:.4f}  MAE(50) {res['mean'][c]['mae_50']:.4f}")
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
