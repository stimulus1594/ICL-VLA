"""Model-free checks of the alignment (ctx_index GOAL.md section 8, M1), CPU only:

  1. every A8 demonstration fed to itself (its own gripper commands and grid states as the rollout): j should follow t;
  2. the training alignment (contextflow.ctx_index.train_alignment, what CFDataset / LayoutPairDataset call) and the
     test-time tracker (PhaseTracker, what CtxIndexPolicy and the phase replay call) on the same trajectory: every
     training episode as the rollout against one other episode of its task as the demonstration, at every grid point;
  3. every training episode fed to itself.

  python -m contextflow.ctx_check --out $CI/outputs/m1/align_check.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

import numpy as np

from contextflow import config as _config
from contextflow import ctx_index as _ci
from contextflow import data as _data

A8 = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821, "TO1": 807, "TO2": 808}


def tracker_js(seg, actions, state, ts):
    tr = _ci.PhaseTracker(_ci.GRID)
    out = []
    for t in ts:
        assert tr.observe(state[t]) == t
        ph = tr.phase()
        out.append(_ci.phase_position(seg, ph.q, ph.tau, t))
        tr.returned(actions[t:t + _ci.GRID])
    return out


def self_follow(actions, state) -> dict:
    seg = _ci.segment_demo(actions, state)
    L = len(actions)
    ts = list(range(0, L - _ci.GRID, _ci.GRID))
    js = [_ci.train_alignment(seg, actions, state, t)[1] for t in ts]
    d = [t - j for t, j in zip(ts, js)]
    return {"length": L, "bounds": list(seg.bounds), "grid_points": len(ts), "equal": sum(x == 0 for x in d),
            "max_abs": max(abs(x) for x in d), "off": [[t, j] for t, j in zip(ts, js) if t != j]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data_dir = f"{_config.CF_ROOT}/data/libero4"
    res = {"a8_self": {}}
    for k, e in A8.items():
        ep = _data.find_episode(data_dir, e)
        res["a8_self"][k] = {"lerobot_episode": e, **self_follow(ep.load("actions", mmap=False), ep.load("state", mmap=False))}
    from libero_icl.episodes import list_episodes

    sp = json.load(open(f"{_config.CF_ROOT}/data/splits.json"))
    eps = list_episodes(data_dir, [100 + i for i in sp["text_train_task_indices"]])
    by_task = collections.defaultdict(list)
    for e in eps:
        by_task[e.task_id].append(e)
    rng = np.random.default_rng(0)
    n_points = n_diff = 0
    self_eq = self_n = 0
    self_max = 0
    self_far = collections.Counter()  # episodes whose self-alignment is off by more than 8 steps somewhere
    for e in eps:
        acts, st = e.load("actions", mmap=False), e.load("state", mmap=False)
        others = [x for x in by_task[e.task_id] if x.ep != e.ep]
        d = others[int(rng.integers(len(others)))]
        seg = _ci.segment_demo(d.load("actions", mmap=False), d.load("state", mmap=False))
        ts = list(range(0, e.length - _ci.GRID, _ci.GRID))
        a = [_ci.train_alignment(seg, acts, st, t)[1] for t in ts]
        b = tracker_js(seg, acts, st, ts)
        n_points += len(ts)
        n_diff += sum(x != y for x, y in zip(a, b))
        sf = self_follow(acts, st)
        self_eq += sf["equal"]
        self_n += sf["grid_points"]
        self_max = max(self_max, sf["max_abs"])
        if sf["max_abs"] > 8:
            from contextflow.ctx_stats import episode_counts

            c = episode_counts(acts, st)
            self_far["step_count_differs_from_grid" if c["transports_step"] != c["transports_grid"] else "same_counts"] += 1
    res["dataset_vs_tracker"] = {"episodes": len(eps), "grid_points": n_points, "different": n_diff}
    res["training_self"] = {"episodes": len(eps), "grid_points": self_n, "equal": self_eq,
                            "equal_share": self_eq / self_n, "max_abs": self_max,
                            "episodes_off_by_more_than_8": dict(self_far)}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"a8_self": {k: {kk: v[kk] for kk in ("length", "grid_points", "equal", "max_abs", "off")}
                                  for k, v in res["a8_self"].items()},
                      "dataset_vs_tracker": res["dataset_vs_tracker"], "training_self": res["training_self"]}, indent=1))


if __name__ == "__main__":
    main()
