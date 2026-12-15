"""Offline probe of the demo components (demo_swap GOAL.md section 6). Adapted from
embodied_icl/outputs/cf_check/demo_probe_a2.py (which is left unchanged).

On dataset frames of the four held-out tasks, condition the model on demo variants built by ContextFlowPolicy.set_task
(the same code path as the closed-loop evaluation): the task's own demo (all_task); only its images, only its states,
only its actions, or its states and actions replaced by those of the paired held-out task's demo (S1<->S2, O1<->O2);
every part replaced (all_mm, the closed-loop c3 condition); and no demo (masked). For each query frame every variant
uses the same noise; record the MAE of the first 5 predicted actions vs the recorded actions and their mean absolute
change relative to all_task (env units).

Query frames as in the original script: episodes 1-3 of the held-out task in the converted data (episode 0 is the demo),
8 frames each at np.linspace(5, length - 10, 8), noise jax.random.key(frame index), 10 flow steps.

  source $SW/env.sh
  python -m contextflow.demo_probe_swap --config cf_a2_demo_siglip --checkpoint .../cf_a2_demo_siglip/run/19999 \
      --out $SW_ROOT/outputs/probe/cf_a2_demo_siglip
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np

from contextflow import data as _data
from contextflow.model import CFObservation
from contextflow.policy import ContextFlowPolicy
from libero_icl.episodes import action_chunk, list_episodes

TASKS = ["O2", "S1", "O1", "S2"]  # the original script's order, S2 added
# name -> (demo mode, images, state, actions)
VARIANTS = {
    "all_task": ("task", "task", "task", "task"),
    "img_mm": ("task", "mismatch", "task", "task"),
    "state_mm": ("task", "task", "mismatch", "task"),
    "act_mm": ("task", "task", "task", "mismatch"),
    "state_act_mm": ("task", "task", "mismatch", "mismatch"),
    "all_mm": ("task", "mismatch", "mismatch", "mismatch"),
    "no_demo": ("none", "task", "task", "task"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True, help="output path without extension (.json and .txt are written)")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--episodes", default="1:4", help="slice of the held-out task's converted episodes")
    args = p.parse_args()
    from libero_icl.eval_libero import code_version

    pol = ContextFlowPolicy(args.config, args.checkpoint, demo="task")
    sp = pol.tasks.splits["held_out"]
    lo, hi = (int(x) for x in args.episodes.split(":"))
    out = {"config": args.config, "checkpoint": args.checkpoint, "host": socket.gethostname(),
           "time_utc": time.strftime("%F %T", time.gmtime()), "code_version": code_version(),
           "metric": "first 5 predicted actions (7 dims, env units): mae = mean |pred - recorded|, "
                     "change = mean |pred - pred(all_task)|, same noise for every variant",
           "variants": {k: dict(zip(("mode", "images", "state", "actions"), v)) for k, v in VARIANTS.items()},
           "tasks": {}}
    lines = []
    for key in args.tasks.split(","):
        suite, tid = sp[key]["suite"], sp[key]["suite_task_id"]
        caches, infos = {}, {}
        for name, (mode, im, st, ac) in VARIANTS.items():
            pol.demo_mode, pol.demo_parts = mode, {"images": im, "state": st, "actions": ac}
            pol.set_task(suite, tid)
            caches[name], infos[name] = pol.cache, pol.demo_info
        res = {k: {"mae": [], "change": []} for k in VARIANTS}
        frames = []
        for ep in list_episodes(pol.tasks.data_dir, [sp[key]["cf_task_id"]])[lo:hi]:
            st, ac = ep.load("state", mmap=False), ep.load("actions", mmap=False)
            top, wr = ep.load("top_image"), ep.load("wrist_image")
            meta = json.loads((ep.path / "meta.json").read_text())
            src = int(meta["src"].rsplit("episode_", 1)[1].split(".")[0])  # LeRobot episode index
            for s in np.linspace(5, ep.length - 10, 8).astype(int):
                frames.append({"lerobot_episode": src, "frame": int(s), "length": ep.length})
                gt = action_chunk(ac, s, 50)[:5, :7]
                cur = pol.transform.current(top[s], wr[s], st[s], ep.prompt)
                obs = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
                pred = {}
                for k, c in caches.items():
                    a = np.asarray(pol._sample(jax.random.key(int(s)), obs, num_steps=10, cache=c))[0]
                    pred[k] = _data.quantile_unnormalize(a[:5, :7], pol.norm_stats["actions"])
                for k in VARIANTS:
                    res[k]["mae"].append(float(np.abs(pred[k] - gt).mean()))
                    res[k]["change"].append(float(np.abs(pred[k] - pred["all_task"]).mean()))
        out["tasks"][key] = {
            "suite": suite, "suite_task_id": tid, "query_frames": frames,
            "demo": {k: infos[k] for k in VARIANTS},
            "mean": {k: {"mae": float(np.mean(v["mae"])), "change": float(np.mean(v["change"]))} for k, v in res.items()},
            "per_frame": res,
        }
        m = out["tasks"][key]["mean"]
        line = f"{args.config} {key}: " + " | ".join(f"{k}: MAE {m[k]['mae']:.4f}, change {m[k]['change']:.4f}" for k in VARIANTS)
        lines.append(line)
        print(line, flush=True)
    keys = list(out["tasks"])
    table = ["", f"mean change of the first 5 predicted actions vs all_task ({args.config}, {len(frames)} query frames per task)",
             "| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    table += [f"| {k} | " + " | ".join(f"{out['tasks'][t]['mean'][k]['change']:.4f}" for t in keys) + " |" for k in VARIANTS]
    table += ["", f"MAE of the first 5 predicted actions vs the recorded actions ({args.config})",
              "| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    table += [f"| {k} | " + " | ".join(f"{out['tasks'][t]['mean'][k]['mae']:.4f}" for t in keys) + " |" for k in VARIANTS]
    with open(f"{args.out}.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(f"{args.out}.txt", "w") as f:
        f.write("\n".join(lines + table) + "\n")
    print("\n".join(table), flush=True)


if __name__ == "__main__":
    main()
