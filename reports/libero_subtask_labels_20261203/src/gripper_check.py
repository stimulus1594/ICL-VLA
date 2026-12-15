"""Compare every "grasp X" boundary of the 6,500 labelled LIBERO demos with the recorded gripper.

The CapPro M2 check (cappro/outputs/report/phases_check.json) did this for the first grasp subtask of the 1,516
LeRobot episodes of 36 tasks. This script uses the same definitions on the raw HDF5 of all 130 tasks and every
grasp subtask:
  * close command: action dim 7 goes from open (-1) to closed (+1);
  * fingers stop: first step >= 2 after the close command whose finger-width change is < 1 mm
    (width = |gripper qpos| summed, obs/gripper_states);
  * split hold: CapPro's merge rule (contextflow/cappro_phases.py merge_held_grasp_runs): if the gripper command
    stays closed from the end of an earlier grasp run (inside the same grasp subtask) to the start of the run the
    label uses, the runs are one hold and the boundary should be the earlier run's start.

Reads:  embodied_icl/outputs/subtasks/libero_raw/*/*.json, raw HDF5 actions and obs/gripper_states (read-only)
Writes: cache/gripper_check.json (this report directory only)

  /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/gripper_check.py
"""

from __future__ import annotations

import collections
import json
import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C  # noqa: E402

TOL = 0.05  # normalized progress, as in the CapPro check


def closings(closed: np.ndarray, start: int) -> list[int]:
    return [t for t in range(max(start, 0), len(closed)) if closed[t] and (t == 0 or not closed[t - 1])]


def fingers_stop(width: np.ndarray, c: int) -> int | None:
    d = np.abs(np.diff(width[c:]))
    return next((c + i for i in range(2, len(d)) if d[i] < 1e-3), None)


def merge_split(sub: dict, runs: list[list[int]], closed: np.ndarray) -> int:
    """CapPro's merge rule for one grasp subtask; returns the corrected end."""
    runs = [r for r in runs if r[0] <= sub["end"]]
    j = next((i for i, r in enumerate(runs) if r[0] == sub["end"]), None)
    if j is None:
        return sub["end"]
    while j > 0 and runs[j - 1][0] >= sub["start"] and closed[runs[j - 1][1]: runs[j][0] + 1].all():
        j -= 1
    return int(runs[j][0])


def check_task(st: tuple[str, str]) -> list[dict]:
    import h5py

    suite, task = st
    lab = C.label(suite, task)
    rows = []
    with h5py.File(C.h5_path(suite, task), "r") as f:
        for key in C.demo_keys(lab["demos"]):
            d = lab["demos"][key]
            g = f["data"][key]
            closed = np.asarray(g["actions"][:, 6]) > 0
            width = np.abs(np.asarray(g["obs/gripper_states"][()])).sum(1)
            T = d["T"]
            assert len(closed) == T, (task, key, len(closed), T)
            subs = d["subtasks"]
            for k, s in enumerate(subs):
                if s["source"] != "grasp":
                    continue
                obj = s["name"].split()[1]
                e = s["end"]
                cl = closings(closed, s["start"])
                c_first = cl[0] if cl else None
                c_last = max((t for t in closings(closed, 0) if t <= e), default=None)
                stop = None if c_first is None else fingers_stop(width, c_first)
                n_close = sum(t <= e for t in cl)
                fixed = merge_split(s, d["grasps"].get(obj, []), closed)
                # what the gripper is doing at the (corrected) boundary: closed on something, closed on nothing,
                # or open (then the grasp flag came from the "lifted and near the end effector" rule)
                c_hold = max((t for t in closings(closed, 0) if t <= fixed), default=None)
                stop_hold = None if c_hold is None else fingers_stop(width, c_hold)
                w_hold = None if stop_hold is None else float(width[stop_hold])
                if not closed[fixed]:
                    hold = "open"
                elif w_hold is not None and w_hold < 0.01:
                    hold = "closed_empty"
                else:
                    hold = "closed_on_object"
                # CapPro's categories, computed on the corrected boundary
                end = fixed
                diff = None if stop is None else (end - stop) / T
                if diff is not None and abs(diff) < TOL:
                    cat = "within"
                elif n_close > 1:
                    cat = "regrasp"
                elif stop is not None and end > stop and width[stop] >= 0.01:
                    cat = "late_contact"
                elif stop is not None and width[stop] < 0.01:
                    cat = "closed_empty"
                else:
                    cat = "other"
                rows.append({
                    "suite": suite, "task": task, "demo": key, "T": T, "obj": obj, "k": k, "first": k == 0,
                    "start": s["start"], "end": e, "end_fixed": fixed, "close_first": c_first, "close_last": c_last,
                    "stop": stop, "n_close": n_close, "width_at_stop": None if stop is None else float(width[stop]),
                    "cat": cat, "hold": hold, "width_hold": w_hold})
    return rows


def qstats(x) -> dict:
    a = np.asarray([v for v in x if v is not None], float)
    return {"n": int(len(a)), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def main():
    t0 = time.time()
    with mp.get_context("spawn").Pool(32) as pool:
        rows = [r for rs in pool.map(check_task, C.tasks()) for r in rs]

    def norm_abs(rs, a, b="end_fixed"):
        v = np.array([abs(r[b] - r[a]) / r["T"] for r in rs if r[a] is not None])
        return {"n": int(len(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                "share_below_tol": float(np.mean(v < TOL))}

    first = [r for r in rows if r["first"]]
    split = [r for r in rows if r["end_fixed"] != r["end"]]
    # the 36 CapPro training tasks' episodes, to compare with phases_check.json
    phases = json.loads((C.ZW / "cappro/data/phases/phases.json").read_text())["episodes"]
    cap_keys = {(v["hdf5_file"].removesuffix("_demo.hdf5"), v["demo_key"]) for v in phases.values()}
    cap_fixed = {(phases[c["episode"]]["hdf5_file"].removesuffix("_demo.hdf5"), phases[c["episode"]]["demo_key"])
                 for c in json.loads(C.CAPPRO_PHASES_CHECK.read_text())["grasp_check"]["corrections"]}
    mine_in_cap = {(r["task"], r["demo"]) for r in split if (r["task"], r["demo"]) in cap_keys}
    out = {
        "rule": __doc__.split("Reads:")[0].strip(),
        "tolerance": TOL,
        "grasp_subtasks": len(rows), "demos_with_grasp": len({(r["task"], r["demo"]) for r in rows}),
        "first_grasp_subtasks": len(first),
        "steps_close_first_to_label": qstats([r["end_fixed"] - r["close_first"] for r in rows if r["close_first"] is not None]),
        "steps_close_last_to_label": qstats([r["end_fixed"] - r["close_last"] for r in rows if r["close_last"] is not None]),
        "steps_stop_to_label": qstats([r["end_fixed"] - r["stop"] for r in rows if r["stop"] is not None]),
        "no_close_after_start": sum(r["close_first"] is None for r in rows),
        "label_before_close_first": sum(r["close_first"] is not None and r["end_fixed"] < r["close_first"] for r in rows),
        "norm_vs_close_first": norm_abs(rows, "close_first"),
        "norm_vs_stop": norm_abs(rows, "stop"),
        "first_only_norm_vs_close_first": norm_abs(first, "close_first"),
        "first_only_norm_vs_stop": norm_abs(first, "stop"),
        "categories_all": dict(collections.Counter(r["cat"] for r in rows)),
        "categories_first": dict(collections.Counter(r["cat"] for r in rows if r["first"])),
        "hold_at_boundary": dict(collections.Counter(r["hold"] for r in rows)),
        "hold_by_category": {c: dict(collections.Counter(r["hold"] for r in rows if r["cat"] == c))
                             for c in sorted({r["cat"] for r in rows})},
        "hold_problem_examples": [r for r in rows if r["hold"] != "closed_on_object"][:40],
        "regrasp_subtasks": sum(r["n_close"] > 1 for r in rows),
        "split_hold": {"subtasks": len(split), "demos": len({(r["task"], r["demo"]) for r in split}),
                       "tasks": len({r["task"] for r in split}),
                       "shift_steps": qstats([r["end"] - r["end_fixed"] for r in split]) if split else None,
                       "by_suite": dict(collections.Counter(r["suite"] for r in split)),
                       "in_cappro_episodes": len(mine_in_cap), "cappro_corrections": len(cap_fixed),
                       "cappro_corrections_found_here": len(cap_fixed & mine_in_cap),
                       "examples": sorted(split, key=lambda r: r["end_fixed"] - r["end"])[:12]},
        "by_suite": {s: {"grasp_subtasks": sum(r["suite"] == s for r in rows),
                         "within_vs_stop": float(np.mean([r["cat"] == "within" for r in rows if r["suite"] == s]))}
                     for s in C.SUITES},
        "rows": [[r["suite"], r["task"], r["demo"], r["T"], r["k"], r["start"], r["end"], r["end_fixed"], r["close_first"],
                  r["close_last"], r["stop"], r["n_close"], r["cat"], r["hold"], r["width_hold"]] for r in rows],
        "row_fields": ["suite", "task", "demo", "T", "k", "start", "end", "end_fixed", "close_first", "close_last", "stop",
                       "n_close", "cat", "hold", "width_hold"],
        "seconds": round(time.time() - t0, 1),
    }
    (C.CACHE / "gripper_check.json").write_text(json.dumps(out))
    show = {k: v for k, v in out.items() if k not in ("rows", "row_fields", "rule")}
    show["split_hold"] = {k: v for k, v in out["split_hold"].items() if k != "examples"}
    print(json.dumps(show, indent=1))
    for r in out["split_hold"]["examples"][:6]:
        print(r)


if __name__ == "__main__":
    main()
