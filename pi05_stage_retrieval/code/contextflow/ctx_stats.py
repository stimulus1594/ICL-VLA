"""Gripper-event statistics of the training data (ctx_index GOAL.md section 1.4, recomputed in M1 with the alignment
code of contextflow.ctx_index; CPU only, nothing of the held-out tasks S1 S2 O1 O2 is read).

Per episode: the number of debounced gripper switches (rule 1: a new sign held 3 steps), and the number of transports
(rule 2: close -> next open with a horizontal EE displacement >= 6 cm) in two versions:
  step  the states of steps c and o (how the demonstration side is segmented);
  grid  the states at the first inference-grid point (multiple of 5) >= c + 3 and >= o + 3 (the rollout side); a last
        open whose grid point lies past the end of the episode is judged with the last frame (statistics only).
For each count: the share of episodes whose count equals the mode of its task, and the share of ordered pairs of
different episodes of the same task with equal counts. Also (LIBERO-Goal / Object / Spatial training tasks) the
displacement of the first of two close-open pairs and of the single close-open pair of the episodes that end with that
open (no later close), and the tasks without a transport.

  python -m contextflow.ctx_stats --out $CI/outputs/m1/gripper_stats.json [--v9]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

import numpy as np

from contextflow import config as _config
from contextflow import ctx_index as _ci

REFERENCE = {  # GOAL.md section 1.4
    "switch_episode_mode": 0.917, "switch_pair_equal": 0.854,
    "transport_step_episode_mode": 0.974, "transport_step_pair_equal": 0.957,
    "transport_grid_episode_mode": 0.975, "transport_grid_pair_equal": 0.958,
    "late_open_last_frame": 86,
    "two_grasps_first_disp_median_cm": 2.5, "two_grasps_n": 56,
    "one_grasp_disp_median_cm": 28.8, "one_grasp_disp_p1_cm": 7.8, "one_grasp_n": 944,
    "no_transport_task_indices": [9, 15, 16, 19],
}


def episode_counts(actions, state, grid: int = _ci.GRID) -> dict:
    """Counts of one episode (see the module docstring)."""
    actions, state = np.asarray(actions), np.asarray(state)
    L = len(actions)
    sw = _ci.switches(_ci.gripper_signs(actions[:, 6]))
    pairs, close = [], None
    for x, s in sw:
        if s > 0:
            close = x
        elif close is not None:
            pairs.append((close, x))
            close = None
    seg = _ci.segment_demo(actions, state)
    n_step = len(seg.transports)
    n_grid, late = 0, 0
    disp = []
    for c, o in pairs:
        gc, go = _ci.grid_ceil(c + _ci.SWITCH_HOLD, grid), _ci.grid_ceil(o + _ci.SWITCH_HOLD, grid)
        if go > L - 1:
            late += 1
        d_grid = float(np.linalg.norm(state[min(go, L - 1), :2] - state[min(gc, L - 1), :2]))
        n_grid += d_grid >= _ci.TRANSPORT_MIN_XY
        disp.append(float(np.linalg.norm(state[o, :2] - state[c, :2])))
    return {"length": L, "switches": len(sw), "pairs": len(pairs), "transports_step": n_step, "transports_grid": int(n_grid),
            "late_open": late, "pair_disp": disp, "trailing_close": seg.trailing_close is not None}


def shares(counts: dict[int, list[int]]) -> dict:
    """counts: task -> per-episode counts. Share of episodes at their task's mode; share of equal same-task ordered pairs."""
    at_mode = n = eq = pairs = 0
    modes = {}
    for t, c in counts.items():
        cnt = collections.Counter(c)
        m = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))[0]  # most frequent; ties: the smaller count
        modes[t] = m
        at_mode += cnt[m]
        n += len(c)
        eq += sum(v * (v - 1) for v in cnt.values())
        pairs += len(c) * (len(c) - 1)
    return {"episodes": n, "episode_mode": at_mode / n if n else None, "pairs": pairs,
            "pair_equal": eq / pairs if pairs else None, "modes": modes}


def libero4_episodes(task_ids):
    from libero_icl.episodes import list_episodes

    return list_episodes(f"{_config.CF_ROOT}/data/libero4", task_ids)


def training_stats() -> dict:
    sp = json.load(open(f"{_config.CF_ROOT}/data/splits.json"))
    held = {v["task_index"] for v in sp["held_out"].values()}
    train = sp["text_train_task_indices"]
    assert not held & set(train)
    suite_of = {o["task_index"]: o["suite"] for o in json.load(open(f"{_config.CF_ROOT}/data/libero4/suite_map.json"))}
    per = collections.defaultdict(list)
    for e in libero4_episodes([100 + i for i in train]):
        ti = e.task_id - 100
        assert ti not in held
        per[ti].append(episode_counts(e.load("actions", mmap=False), e.load("state", mmap=False)))
    out = {"num_tasks": len(per), "num_episodes": sum(len(v) for v in per.values())}
    for key in ("switches", "transports_step", "transports_grid"):
        out[key] = shares({t: [r[key] for r in v] for t, v in per.items()})
    out["late_open_last_frame"] = sum(r["late_open"] for v in per.values() for r in v)
    gos = [t for t in per if suite_of[t] in ("libero_goal", "libero_object", "libero_spatial")]
    two = [r["pair_disp"][0] for t in gos for r in per[t] if r["pairs"] == 2]
    one = [r["pair_disp"][0] for t in gos for r in per[t] if r["pairs"] == 1 and not r["trailing_close"]]
    out["goal_object_spatial"] = {
        "tasks": sorted(gos),
        "two_grasps_first_disp_median_cm": round(100 * float(np.median(two)), 2) if two else None, "two_grasps_n": len(two),
        "one_grasp_disp_median_cm": round(100 * float(np.median(one)), 2) if one else None,
        "one_grasp_disp_p1_cm": round(100 * float(np.percentile(one, 1)), 2) if one else None, "one_grasp_n": len(one)}
    out["no_transport_task_indices"] = sorted(t for t in per if out["transports_step"]["modes"][t] == 0)
    out["trailing_close_episodes"] = {t: sum(r["trailing_close"] for r in v) for t, v in per.items()
                                      if any(r["trailing_close"] for r in v)}
    out["per_task"] = {t: {"suite": suite_of[t], "episodes": len(v),
                           "switches": dict(collections.Counter(r["switches"] for r in v)),
                           "transports_step": dict(collections.Counter(r["transports_step"] for r in v)),
                           "transports_grid": dict(collections.Counter(r["transports_grid"] for r in v))}
                       for t, v in sorted(per.items())}
    return out


def v9_stats() -> dict:
    """The three data directories of v9 (rl_mate_nat_shf), per directory and task (report only)."""
    from relayout.data import list_appearance, list_relayout

    sp = json.load(open(f"{_config.CF_ROOT}/data/splits.json"))
    tids = [100 + i for i in sp["text_train_task_indices"]]
    cfg = _config.get_config("rl_mate_nat_shf")
    dirs = {"relayout_v1": ("relayout", cfg.relayout_dir), "relayout_mate_nat_v1": ("groups", cfg.appearance_dir),
            "relayout_shuffle_v1": ("groups", cfg.shuffle_dir)}
    out = {}
    for name, (kind, d) in dirs.items():
        per = collections.defaultdict(list)
        if kind == "relayout":
            for t, modes in list_relayout(d, tids).items():
                for eps in modes.values():
                    per[t] += [episode_counts(e.load("actions", mmap=False), e.load("state", mmap=False)) for e in eps]
        else:
            for t, groups in list_appearance(d, tids).items():
                for lay in groups.values():
                    per[t] += [episode_counts(e.load("actions", mmap=False), e.load("state", mmap=False))
                               for e in lay.values()]
        r = {"dir": d, "num_tasks": len(per), "num_episodes": sum(len(v) for v in per.values())}
        for key in ("switches", "transports_step", "transports_grid"):
            s = shares({t: [x[key] for x in v] for t, v in per.items()})
            s.pop("modes")
            r[key] = s
        r["late_open_last_frame"] = sum(x["late_open"] for v in per.values() for x in v)
        out[name] = r
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--v9", action="store_true", help="also the three v9 data directories (report only)")
    args = p.parse_args()
    res = {"reference": REFERENCE, "rules": {"switch_hold": _ci.SWITCH_HOLD, "transport_min_xy_m": _ci.TRANSPORT_MIN_XY,
                                             "grid": _ci.GRID, "start_sign": _ci.START_SIGN},
           "training": training_stats()}
    tr = res["training"]
    res["comparison_pp"] = {
        "transport_step_episode_mode": 100 * (tr["transports_step"]["episode_mode"] - REFERENCE["transport_step_episode_mode"]),
        "transport_step_pair_equal": 100 * (tr["transports_step"]["pair_equal"] - REFERENCE["transport_step_pair_equal"]),
        "transport_grid_episode_mode": 100 * (tr["transports_grid"]["episode_mode"] - REFERENCE["transport_grid_episode_mode"]),
        "transport_grid_pair_equal": 100 * (tr["transports_grid"]["pair_equal"] - REFERENCE["transport_grid_pair_equal"]),
        "switch_episode_mode": 100 * (tr["switches"]["episode_mode"] - REFERENCE["switch_episode_mode"]),
        "switch_pair_equal": 100 * (tr["switches"]["pair_equal"] - REFERENCE["switch_pair_equal"]),
    }
    res["within_half_pp"] = all(abs(v) < 0.5 for k, v in res["comparison_pp"].items() if k.startswith("transport"))
    res["gate_section9_item5"] = {"episode_mode_ge_95": tr["transports_grid"]["episode_mode"] >= 0.95,
                                  "pair_equal_ge_93": tr["transports_grid"]["pair_equal"] >= 0.93}
    if args.v9:
        res["v9"] = v9_stats()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    short = {k: v for k, v in tr.items() if k != "per_task"}
    print(json.dumps({"training": short, "comparison_pp": res["comparison_pp"], "within_half_pp": res["within_half_pp"],
                      "gate": res["gate_section9_item5"]}, indent=1, default=str))
    if args.v9:
        print(json.dumps(res["v9"], indent=1))


if __name__ == "__main__":
    main()
