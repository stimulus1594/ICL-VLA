"""Offline action-prediction error on demos of held-out tasks (leave-one-episode-out retrieval).

For every task, the queries are frames of one demo episode (`--query_ep`, every `--stride` steps). ICL policies
retrieve from the task's other demos (the query episode is excluded from the buffer); baselines predict without
retrieval. Reports the mean absolute error of the first `--steps` predicted actions against the demo actions.
This is a cheap proxy for whether in-context demonstrations help on unseen tasks; the closed-loop success rate is
the real metric.

--context probes how much an ICL policy depends on its context: `knn` (default) retrieves from the task's other
demos, `random` takes uniformly random frames of them, `other_task` retrieves (kNN) from the demos of a different task
(the next task in the list). A policy that ignores its context gets the same error under all three.

  source icl/env.sh ricl
  python -m libero_icl.offline_eval --policy ricl --checkpoint <ckpt> --task_ids 20-69 --exclude 51
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from libero_icl.episodes import action_chunk
from libero_icl.episodes import list_episodes
from libero_icl.regenerate import parse_ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["openpi", "ricl", "pi05_icl", "knn_copy"], required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--norm", default="config")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--task_ids", default="20-69")
    p.add_argument("--exclude", default="51")
    p.add_argument("--query_ep", type=int, default=0)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--interp", choices=["default", "on", "off"], default="default")
    p.add_argument("--context", choices=["knn", "random", "other_task"], default="knn")
    p.add_argument("--no_prompt", type=int, default=0, help="pi05_icl only: remove the task instruction from every block")
    p.add_argument("--out", default=None, help="optional json output")
    args = p.parse_args()

    import os

    from libero_icl import policies

    data_dir = args.data_dir or os.path.join(os.environ["ICL_ROOT"], "data", "libero90")
    excluded = set(parse_ids(args.exclude)) if args.exclude else set()
    tasks = [t for t in parse_ids(args.task_ids) if t not in excluded]
    interp = None if args.interp == "default" else args.interp == "on"
    retrieval = "random" if args.context == "random" else "knn"
    if args.policy == "openpi":
        policy = policies.OpenpiPolicy(args.config, args.checkpoint, norm=args.norm)
    elif args.policy == "ricl":
        policy = policies.RiclPolicy(args.checkpoint, [tasks[0]], 20, interp, retrieval=retrieval,
                                     config_name=args.config or "pi0_fast_libero_ricl")
    elif args.policy == "knn_copy":
        policy = policies.KnnCopyPolicy([tasks[0]], 20, retrieval=retrieval)
    else:
        policy = policies.Pi05IclPolicy(args.checkpoint, [tasks[0]], 20, interp, retrieval=retrieval,
                                        config_name=args.config or "pi05_libero_ricl", no_prompt=bool(args.no_prompt))

    per_task = {}
    for i, t in enumerate(tasks):
        if args.policy != "openpi":
            if args.context == "other_task":
                policy._policy.set_buffer([tasks[(i + 1) % len(tasks)]], 20)
            else:
                policy._policy.set_buffer([t], 20, exclude={(t, args.query_ep)})
        ep = next(e for e in list_episodes(data_dir, [t]) if e.ep == args.query_ep)
        top, wrist = ep.load("top_image"), ep.load("wrist_image")
        states, actions = ep.load("state", mmap=False), ep.load("actions", mmap=False)
        errs = []
        for s in range(0, ep.length - args.steps, args.stride):
            pred, _ = policy.infer(np.asarray(top[s]), np.asarray(wrist[s]), states[s], ep.prompt)
            errs.append(np.abs(np.asarray(pred)[: args.steps] - action_chunk(actions, s, args.steps)).mean())
        per_task[t] = float(np.mean(errs))
        print(f"task {t:02d}: MAE {per_task[t]:.4f} over {len(errs)} frames ({ep.prompt})", flush=True)
    mean = float(np.mean(list(per_task.values())))
    print(f"{args.policy} {args.checkpoint}: mean MAE {mean:.4f} over {len(per_task)} tasks")
    if args.out:
        json.dump({"args": vars(args), "per_task": per_task, "mean": mean}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
