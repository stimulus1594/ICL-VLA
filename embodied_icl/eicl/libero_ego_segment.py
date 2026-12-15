"""Subtask boundaries for LIBERO-Ego human demos from the tracked hand.

The acting hand's thumb-tip to index-tip distance (WebXR joints 4 and 9) is median-filtered, and closures are
found as prominent dips of it (see `pinch_cycles`), giving pinch cycles (close -> open).

The cycles are then matched to the canonical subtask sequence of the same task from the robot demos
(`eicl.libero_subtasks`, most common sequence among goal-reaching demos):
  * "grasp X" uses one cycle and ends at its close; the following On/In(X, ...) ends at that cycle's open;
  * an articulated subtask (open/close/turnon/turnoff) uses 0-2 cycles (a drawer can be pushed shut or hooked
    open; a knob can take two pinches) and ends at the open of its last cycle;
  * anything else (e.g. pushing the plate) uses no cycle.
The per-subtask cycle counts must add up to the detected cycles; articulated steps prefer one cycle. A subtask
without a cycle ends at the last frame if it is last, else halfway to the next anchor, and is marked approx.
Single-subtask tasks end at the last frame. Unmatched demos keep their cycles but get no subtasks, for a later
VLM or critic-based pass.

Usage:
  source embodied_icl/env.sh
  $PY -m eicl.libero_ego_segment --ego $EICL_ROOT/data/LIBERO-Ego \
      --robot_labels $EICL_ROOT/outputs/subtasks/libero_raw --out $EICL_ROOT/outputs/subtasks/libero_ego
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pathlib

import numpy as np

THUMB_TIP, INDEX_TIP = 4, 9
ARTICULATED = ("open", "close", "turnon", "turnoff")
MIN_OPEN = 8      # frames at 62.5 Hz; dips closer than this are one closure
SMOOTH = 7
DIP_WIDTH = 25    # a closure lasts at least 0.4 s
DIP_MIN_PROM = 0.025
DIP_REL_PROM = 0.3


def pinch_distance(hand_pos: np.ndarray, valid: np.ndarray, hand: int) -> np.ndarray:
    d = np.linalg.norm(hand_pos[:, hand, THUMB_TIP] - hand_pos[:, hand, INDEX_TIP], axis=-1).astype(np.float64)
    v = valid[:, hand]
    if v.any() and not v.all():  # interpolate frames where the hand was not tracked
        idx = np.arange(len(d))
        d[~v] = np.interp(idx[~v], idx[v], d[v])
    if len(d) >= SMOOTH:
        from scipy.ndimage import median_filter

        d = median_filter(d, size=SMOOTH, mode="nearest")
    return d


def pinch_cycles(d: np.ndarray) -> tuple[list[list[int]], dict]:
    """Closures are dips of the pinch distance, found as peaks of -d. A wrap grasp of a can keeps the fingers
    about 7 cm apart while a box is pinched to about 4 cm, so no absolute threshold works; dips are judged by
    prominence relative to the demo's open level and must last at least DIP_WIDTH frames. A closure still held
    when the recording ends counts too."""
    from scipy.signal import find_peaks

    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    prom = max(DIP_MIN_PROM, DIP_REL_PROM * (hi - lo))
    # Pad the end with the open level only if the hand is still closed there; padding an open or relaxed
    # hand (people often start and end with the fingers half closed) would create false dips.
    pad = DIP_WIDTH if d[-1] < lo + 0.5 * (hi - lo) else 0
    dp = np.concatenate([d, np.full(pad, hi)])
    peaks, props = find_peaks(-dp, prominence=prom, width=DIP_WIDTH, rel_height=0.5)
    n = len(d)
    cycles = []
    for l, r in zip(props["left_ips"], props["right_ips"]):
        c = [int(np.clip(np.floor(l), 0, n - 1)), int(np.clip(np.ceil(r), 0, n - 1))]
        if cycles and c[0] <= cycles[-1][1] + MIN_OPEN:
            cycles[-1][1] = max(cycles[-1][1], c[1])
        else:
            cycles.append(c)
    return cycles, {"prominence": round(float(prom), 4)}


def cycle_range(name: str) -> tuple[int, int]:
    """How many pinch cycles a subtask can use. A grasp uses one cycle, whose release also ends the following
    placement. Articulated steps may use none (a drawer pushed shut, a handle hooked open) or up to two (a knob
    turned in two pinches)."""
    head = name.split()[0]
    if head == "grasp":
        return (1, 1)
    if head in ARTICULATED:
        return (0, 2)
    return (0, 0)


def match_cycles(sequence: list[str], n_cycles: int) -> list[int] | None:
    """Cycles used per subtask, summing to n_cycles; prefers one cycle per articulated step. None if impossible."""
    import itertools

    ranges = [range(a, b + 1) for a, b in map(cycle_range, sequence)]
    best = None
    for use in itertools.product(*ranges):
        if sum(use) != n_cycles:
            continue
        cost = sum(abs(u - 1) for u, name in zip(use, sequence) if name.split()[0] in ARTICULATED)
        if best is None or cost < best[0]:
            best = (cost, list(use))
    return None if best is None else best[1]


def assign(sequence: list[str], cycles: list[list[int]], use: list[int], n_frames: int) -> list[dict]:
    """Subtask boundaries from matched cycles. A subtask without a cycle of its own ends at the last frame if
    it is last, else halfway to the next boundary anchor (marked approx)."""
    ends, k, held = [], 0, None
    for name, u in zip(sequence, use):
        parts = name.split()
        if parts[0] == "grasp":
            ends.append(cycles[k][0])
            held = (parts[1], k)
            k += 1
        elif held is not None and len(parts) > 1 and parts[1] == held[0]:
            ends.append(cycles[held[1]][1])
            held = None
        elif u > 0:
            ends.append(cycles[k + u - 1][1])
            k += u
        else:
            ends.append(None)
    subtasks, start = [], 0
    for i, name in enumerate(sequence):
        approx = ends[i] is None
        if approx:
            later = [e for e in ends[i + 1:] if e is not None]
            end = n_frames - 1 if not later else start + (later[0] - start) // 2
        else:
            end = ends[i]
        end = max(end, start)
        subtasks.append({"name": name, "start": start, "end": end, **({"approx": True} if approx else {})})
        start = end
    return subtasks


def robot_sequences(robot_dir: str) -> dict:
    seqs = {}
    for f in glob.glob(os.path.join(robot_dir, "*", "*.json")):
        d = json.load(open(f))
        c = collections.Counter(tuple(s["name"] for s in v["subtasks"]) for v in d["demos"].values() if v["success_any"])
        if c:
            seqs[(d["suite"], d["task"])] = list(c.most_common(1)[0][0])
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ego", required=True)
    ap.add_argument("--robot_labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import h5py

    seqs = robot_sequences(args.robot_labels)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_task = collections.defaultdict(lambda: {"demos": {}})
    for fn in sorted(glob.glob(os.path.join(args.ego, "demos", "*", "*", "demo_*.hdf5"))):
        f = h5py.File(fn, "r")
        suite = f.attrs["suite"]
        task = pathlib.Path(f.attrs["bddl"]).stem
        key = (suite, task)
        seq = seqs.get(key)
        hand = 1 if f.attrs["acting_hand"] == "right" else 0
        d = pinch_distance(f["frames/hand_pos"][()], f["frames/hand_valid"][()], hand)
        cycles, th = pinch_cycles(d)
        if seq and len(seq) == 1:  # a single subtask ends at the last frame whatever the hand did
            use, subtasks = [len(cycles)], [{"name": seq[0], "start": 0, "end": len(d) - 1}]
        else:
            use = match_cycles(seq, len(cycles)) if seq else None
            subtasks = assign(seq, cycles, use, len(d)) if use is not None else []
        rec = {"file": str(pathlib.Path(fn).relative_to(args.ego)), "n_frames": int(len(d)), "fps": float(f.attrs["fps"]),
               "cycles": cycles, "cycles_used": use, "matched": use is not None, **th, "subtasks": subtasks}
        t = per_task[key]
        t.update(suite=suite, task=task, task_id=int(f.attrs["task_id"]), language=f.attrs["language"], sequence=seq)
        t["demos"][pathlib.Path(fn).stem] = rec
    summary = []
    for (suite, task), t in sorted(per_task.items()):
        (out / suite).mkdir(exist_ok=True)
        (out / suite / f"{task}.json").write_text(json.dumps(t))
        demos = t["demos"].values()
        counts = collections.Counter(len(r["cycles"]) for r in demos)
        summary.append({"suite": suite, "task_id": t["task_id"], "task": task, "demos": len(t["demos"]),
                        "matched": sum(r["matched"] for r in demos), "sequence": t["sequence"],
                        "approx": sum(any(s.get("approx") for s in r["subtasks"]) for r in demos),
                        "cycle_counts": dict(sorted(counts.items()))})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    tot = sum(s["demos"] for s in summary)
    print(f"{len(summary)} tasks, {tot} demos, matched {sum(s['matched'] for s in summary)}")
    for s in summary:
        print(f"  {s['suite']:14s} task{s['task_id']:02d} demos={s['demos']:2d} matched={s['matched']:2d} "
              f"approx={s['approx']:2d} subtasks={len(s['sequence'] or [])} cycles={s['cycle_counts']}  {s['task'][:55]}")


if __name__ == "__main__":
    main()
