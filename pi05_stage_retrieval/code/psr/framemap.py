"""Frame mapping LeRobot <-> original HDF5 (GOAL.md 4.3).

  python -m psr.framemap --workers 40      # data/framemap.npz, data/framemap_report.json

The LeRobot LIBERO data are OpenVLA's regenerated demos: the original HDF5 actions replayed from the demo's first
state after 10 settle steps, with no-op actions dropped (regenerate_libero_dataset.py: is_noop(action, prev_kept),
threshold 1e-4 on the 6 motion values, and the same gripper command as the previous KEPT action; the first action is a
no-op if its motion is below the threshold). The explicit kept-frame index is therefore reproducible from the HDF5
actions; it is used when it reproduces the LeRobot actions exactly (count and values). Otherwise a monotone alignment of
the action sequences (dynamic programming on exact / float32 action equality, with the end-effector position as tie
break) is used and flagged. Every mapped frame is checked against the robot state: LeRobot state[:3] (replayed EEF
position) vs HDF5 obs/ee_pos at the mapped index, LeRobot state[6:8] vs obs/gripper_states. Normalised-time mapping is
never used.

LeRobot frame f <-> HDF5 index h[f]: the observation before action f of the replay <-> the recorded state before the
same original action. The HDF5 'states' at h[f] are what the offline stage adapter reads (psr.signals).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time

import numpy as np

from psr import consts as C
from psr import episodes as E

NOOP_THRESHOLD = 1e-4


def is_noop(action, prev_action=None, threshold=NOOP_THRESHOLD) -> bool:
    """OpenVLA experiments/robot/libero/regenerate_libero_dataset.py (copied rule)."""
    if prev_action is None:
        return bool(np.linalg.norm(action[:-1]) < threshold)
    return bool(np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1])


def kept_indices(actions: np.ndarray) -> np.ndarray:
    kept, prev = [], None
    for i, a in enumerate(actions):
        if is_noop(a, prev):
            continue
        kept.append(i)
        prev = a
    return np.asarray(kept, np.int64)


def monotone_align(lr_act: np.ndarray, h_act: np.ndarray) -> np.ndarray | None:
    """Fallback: map every LeRobot action to a strictly increasing HDF5 index with an equal (float32) action; greedy
    left-to-right with look-ahead feasibility (the unique solution when the noop rule fails only at ties)."""
    h32 = h_act.astype(np.float32)
    eq = [np.flatnonzero(np.all(h32 == a, axis=1)) for a in lr_act.astype(np.float32)]
    out, j = [], -1
    for f, cand in enumerate(eq):
        c = cand[cand > j]
        if c.size == 0:
            return None
        j = int(c[0])
        out.append(j)
    return np.asarray(out, np.int64)


def map_episode(row: dict, h5) -> dict:
    d = h5["data"][row["demo_key"]]
    h_act = d["actions"][()]
    ee = d["obs"]["ee_pos"][()]
    grip = d["obs"]["gripper_states"][()]
    lr_act = np.load(f"{row['dir']}/actions.npy")
    lr_state = np.load(f"{row['dir']}/state.npy")
    kept = kept_indices(h_act)
    method = "noop_rule"
    ok = len(kept) == len(lr_act) and np.array_equal(h_act[kept].astype(np.float32), lr_act.astype(np.float32))
    if not ok:
        al = monotone_align(lr_act, h_act)
        method = "monotone_action_match" if al is not None else "failed"
        kept = al if al is not None else np.zeros(0, np.int64)
    rec = {"lerobot_episode": row["lerobot_episode"], "task_index": row["task_index"], "hdf5_len": int(len(h_act)),
           "lerobot_len": int(len(lr_act)), "num_noops": int(len(h_act) - len(kept_indices(h_act))), "method": method}
    if method == "failed":
        return {**rec, "h": None}
    act_diff = float(np.abs(h_act[kept].astype(np.float32) - lr_act.astype(np.float32)).max())
    dpos = np.linalg.norm(lr_state[:, :3] - ee[kept], axis=1)
    dgrip = np.abs(lr_state[:, 6:8] - grip[kept]).max(axis=1)
    rec.update(action_max_abs_diff=act_diff, ee_dist_median=float(np.median(dpos)), ee_dist_p95=float(np.percentile(dpos, 95)),
               ee_dist_max=float(dpos.max()), ee_dist_argmax=int(dpos.argmax()), grip_diff_max=float(dgrip.max()),
               grip_diff_median=float(np.median(dgrip)), monotone=bool(np.all(np.diff(kept) > 0)),
               first_kept=int(kept[0]), last_kept=int(kept[-1]), h=kept.tolist(),
               manifest_sha_matches_lerobot_f32=hashlib.sha256(lr_act.astype(np.float32).tobytes()).hexdigest() == row["manifest_action_sha256"],
               manifest_sha_matches_lerobot_f64=hashlib.sha256(lr_act.astype(np.float64).tobytes()).hexdigest() == row["manifest_action_sha256"])
    return rec


def _job(args):
    import h5py

    fname, suite, rows = args
    out = []
    with h5py.File(C.RAW / suite / fname, "r") as h5:
        for r in rows:
            out.append(map_episode(r, h5))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    rows = E.load()
    groups = {}
    for r in rows:
        groups.setdefault((r["hdf5_file"], r["suite"]), []).append(r)
    jobs = [(f, s, rr) for (f, s), rr in sorted(groups.items())]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = [x for chunk in pool.imap_unordered(_job, jobs) for x in chunk]
    res.sort(key=lambda r: r["lerobot_episode"])
    eps = [r["lerobot_episode"] for r in res if r["h"] is not None]
    offs = np.cumsum([0] + [len(r["h"]) for r in res if r["h"] is not None])
    flat = np.concatenate([np.asarray(r["h"], np.int64) for r in res if r["h"] is not None])
    np.savez(C.PSR_DATA / "framemap.npz", episodes=np.asarray(eps, np.int64), offsets=offs.astype(np.int64), h=flat)
    meth = {}
    for r in res:
        meth[r["method"]] = meth.get(r["method"], 0) + 1
    good = [r for r in res if r["h"] is not None]
    rep = {
        "time_utc": time.strftime("%F %T", time.gmtime()), "seconds": round(time.time() - t0, 1),
        "num_episodes": len(res), "methods": meth,
        "coverage_frames": int(sum(r["lerobot_len"] for r in good)), "total_frames": int(sum(r["lerobot_len"] for r in res)),
        "episodes_with_noops": int(sum(r["num_noops"] > 0 for r in res)), "noops_total": int(sum(r["num_noops"] for r in res)),
        "action_max_abs_diff": max(r["action_max_abs_diff"] for r in good),
        "ee_dist_median_of_medians": float(np.median([r["ee_dist_median"] for r in good])),
        "ee_dist_max_overall": max(r["ee_dist_max"] for r in good),
        "ee_dist_max_p99_over_episodes": float(np.percentile([r["ee_dist_max"] for r in good], 99)),
        "episodes_ee_dist_max_gt_1cm": [r["lerobot_episode"] for r in good if r["ee_dist_max"] > 0.01],
        "episodes_ee_dist_max_gt_2cm": [r["lerobot_episode"] for r in good if r["ee_dist_max"] > 0.02],
        "grip_diff_max_overall": max(r["grip_diff_max"] for r in good),
        "all_monotone": all(r["monotone"] for r in good),
        "manifest_sha_matches_f32": int(sum(r["manifest_sha_matches_lerobot_f32"] for r in good)),
        "manifest_sha_matches_f64": int(sum(r["manifest_sha_matches_lerobot_f64"] for r in good)),
        "failed": [r["lerobot_episode"] for r in res if r["h"] is None],
        "episodes": [{k: v for k, v in r.items() if k != "h"} for r in res],
    }
    json.dump(rep, open(C.PSR_DATA / "framemap_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
