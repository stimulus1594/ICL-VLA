"""Phase boundaries of the libero4 training demos (cappro GOAL.md 5.3).

For each of the 1,516 training episodes: libero4 meta.json "src" -> LeRobot episode_index -> manifest (hdf5_file,
demo_key) -> the raw demo's subtask labels (contextflow.cappro_labels). The demo's phases are its own subtasks, in its
own order, each captioned by subtask name from data/captions (so the few demos that do the subtasks in another order,
or skip one, still get the caption of what the robot does). Boundaries are normalised by the raw length:
b_k = start_k / T_orig (b_0 = 0). The three single-subtask tasks are split at the first gripper contact with the goal
object (data/phases/first_contact.json): b_1 = first_contact / T_orig. A demo without labels gets K_T equal phases.

Training use (cappro_data): frame t of a libero4 episode of length T has progress p = t / (T - 1); its phase is the
last k with b_k <= p (so p = 1 falls in the last phase).

Check (written to outputs/report/phases_check.json): for every demo's first `grasp` subtask, compare its end
(end / T_orig, the step the grasp is detected) with the first gripper-close command of the libero4 actions (dim 7 > 0)
as progress t / (T - 1), (a) the first close of the episode and (b) the first close at or after the grasp subtask's
start; median and 95th percentile of |difference|, the share below 0.05 (requirement: 95%), per task.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_phases write     # data/phases/phases.json + outputs/report/phases_check.json
  python -m contextflow.cappro_phases write --held_out   # data/phases/phases_heldout.json (offline T2 caption loss only)
"""

from __future__ import annotations

import collections
import functools
import json
import os
import pathlib
import time

import numpy as np

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
PHASES = pathlib.Path(CP_ROOT) / "data" / "phases" / "phases.json"
# held-out demos: only for the offline caption loss of T2, never used in training
PHASES_HELDOUT = pathlib.Path(CP_ROOT) / "data" / "phases" / "phases_heldout.json"
CONTACT = pathlib.Path(CP_ROOT) / "data" / "phases" / "first_contact.json"
CHECK = pathlib.Path(CP_ROOT) / "outputs" / "report" / "phases_check.json"
RAW_HDF5 = pathlib.Path(os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")) / "datasets" / "libero_original_hdf5"
TOL = 0.05


@functools.lru_cache(maxsize=64)
def _raw_file(suite: str, hdf5_file: str):
    import h5py

    return h5py.File(RAW_HDF5 / suite / hdf5_file, "r")


def raw_gripper_closed(suite: str, hdf5_file: str, demo_key: str) -> np.ndarray:
    """Gripper command (action dim 7 > 0) of the raw LIBERO demo (read-only)."""
    return np.asarray(_raw_file(suite, hdf5_file)["data"][demo_key]["actions"][:, 6]) > 0


def phase_of(progress: float | np.ndarray, boundaries) -> np.ndarray:
    """Index of the phase that contains progress p: the last k with b_k <= p (b_0 = 0, the last phase includes 1)."""
    b = np.asarray(boundaries, np.float64)
    assert b[0] == 0.0 and np.all(np.diff(b) >= 0), b
    return np.clip(np.searchsorted(b, np.asarray(progress, np.float64), side="right") - 1, 0, len(b) - 1)


def _first_close(closed: np.ndarray, start: int = 0) -> int | None:
    """First frame t >= start at which the gripper command goes from open to closed (t = 0 counts if it starts
    closed); a gripper still closed at `start` from an earlier subtask waits for its next closing. None if none."""
    for t in range(max(start, 0), len(closed)):
        if closed[t] and (t == 0 or not closed[t - 1]):
            return t
    return None


def write(held_out: bool = False) -> None:
    from contextflow import cappro_captions
    from contextflow import cappro_labels as L
    from libero_icl.episodes import list_episodes

    t0 = time.time()
    tasks = {t["cf_task_id"]: t for t in cappro_captions.training_tasks(held_out)}
    cap_dir = cappro_captions.HELDOUT_CAPTION_DIR if held_out else cappro_captions.CAPTION_DIR
    captions = {tid: json.loads((cap_dir / f"{t['ego_task']}.json").read_text()) for tid, t in tasks.items()}
    phases_path = PHASES_HELDOUT if held_out else PHASES
    check_path = CHECK.with_name("phases_check_heldout.json") if held_out else CHECK
    contact = json.loads(CONTACT.read_text())["tasks"]
    eps = list_episodes(f"{CF_ROOT}/data/libero4", sorted(tasks))
    out, missing, rows, corrections = {}, [], [], []
    for e in eps:
        cap = captions[e.task_id]
        names = [p["subtask"] for p in cap["phases"]]
        meta = json.loads((e.path / "meta.json").read_text())
        li = L.lerobot_episode_index(meta["src"])
        rec, demo = L.demo_labels(li)
        acts = np.asarray(e.load("actions"))
        assert len(acts) == e.length
        closed = acts[:, 6] > 0
        rec_out = {"task_id": e.task_id, "ep": e.ep, "lerobot_episode": li, "hdf5_file": rec["hdf5_file"],
                   "demo_key": rec["demo_key"], "T_l4": e.length, "T_lerobot": rec["length"]}
        if demo is None or not demo["subtasks"]:
            missing.append(f"{e.task_id}/{e.ep}")
            k = len(names)
            phases = [{"subtask": n, "start": None, "b": i / k} for i, n in enumerate(names)]
            rec_out.update(T_orig=None, source="uniform (no labels)", phases=phases)
            out[f"{e.task_id}/{e.ep}"] = rec_out
            continue
        T = int(demo["T"])
        subs = demo["subtasks"]
        if cap["split_single_subtask"]:
            assert len(subs) == 1, (e.task_id, e.ep, subs)
            fc = contact[_contact_task(cap)]["demos"][rec["demo_key"]]
            assert fc["T"] == T and fc["first_contact"] is not None, (e.task_id, rec["demo_key"], fc)
            phases = [{"subtask": "approach", "start": 0, "b": 0.0},
                      {"subtask": "complete", "start": int(fc["first_contact"]), "b": fc["first_contact"] / T}]
            source = "labels + first contact"
        else:
            assert {s["name"] for s in subs} <= set(names), (e.task_id, e.ep, [s["name"] for s in subs], names)
            assert subs[0]["start"] == 0, subs
            subs, fixes = merge_held_grasp_runs(subs, demo["grasps"],
                                                raw_gripper_closed(rec["suite"], rec["hdf5_file"], rec["demo_key"]))
            if fixes:
                corrections.append({"episode": f"{e.task_id}/{e.ep}", "fixes": fixes, "T_orig": T})
            phases = [{"subtask": s["name"], "start": int(s["start"]), "b": s["start"] / T,
                       **({"label_start": int(s["label_start"])} if "label_start" in s else {})} for s in subs]
            source = "labels"
        rec_out.update(T_orig=T, source=source, phases=phases,
                       order_as_canonical=[p["subtask"] for p in phases] == names)
        out[f"{e.task_id}/{e.ep}"] = rec_out
        # gripper check: the first grasp subtask's end vs the first closing of the libero4 gripper command
        g = next((s for s in subs if s["source"] == "grasp"), None)
        if g is not None:
            b_end = g["end"] / T
            b_end_label = g.get("label_end", g["end"]) / T
            fa = _first_close(closed, 0)
            start_l4 = int(np.ceil(g["start"] / T * (e.length - 1) - 1e-9))
            fb = _first_close(closed, start_l4)
            raw_closed = raw_gripper_closed(rec["suite"], rec["hdf5_file"], rec["demo_key"])
            fr = _first_close(raw_closed, int(g["start"]))
            # finger width (libero4 state dims 7-8, gripper qpos) after the libero4 close command: the first frame
            # at which the fingers stop closing (width changes < 1 mm per step)
            width = np.abs(np.asarray(e.load("state"))[:, 6:8]).sum(1)
            fs = None
            if fb is not None:
                d = np.abs(np.diff(width[fb:]))
                stop = np.nonzero(d < 1e-3)[0]
                stop = stop[stop >= 2]
                fs = None if len(stop) == 0 else fb + int(stop[0])
            rows.append({"episode": f"{e.task_id}/{e.ep}", "task_id": e.task_id, "grasp": g["name"], "grasp_end": b_end,
                         "grasp_end_label": b_end_label,
                         "grasp_end_step": int(g["end"]), "T_orig": T, "T_l4": e.length,
                         "first_close_a": None if fa is None else fa / (e.length - 1),
                         "first_close_b": None if fb is None else fb / (e.length - 1),
                         "first_close_raw": None if fr is None else fr / T, "first_close_raw_step": fr,
                         "fingers_closed_l4": None if fs is None else fs / (e.length - 1),
                         "grasp_first_subtask": subs[0]["source"] == "grasp",
                         "regrasp": len(demo["grasps"].get(g["name"].split()[1], [])) > 1})
    phases_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(eps)
    phases_path.write_text(json.dumps({
        "rule": "phases = the raw demo's subtasks (embodied_icl labels), b_k = start_k / T_orig; single-subtask tasks "
                "split at the first gripper contact; captions by subtask name (data/captions)",
        "num_episodes": n, "missing_labels": missing, "episodes": out,
        "time_utc": time.strftime("%F %T", time.gmtime())}, indent=0))

    def stats(key, sel, end="grasp_end"):
        d = np.array([abs(r[end] - r[key]) if r[key] is not None else np.inf for r in sel])
        fin = d[np.isfinite(d)]
        return {"n": len(d), "no_close": int(np.sum(~np.isfinite(d))), "median": float(np.median(fin)),
                "p95": float(np.percentile(d, 95)) if np.all(np.isfinite(d)) else float("inf"),
                "share_below_tol": float(np.mean(d < TOL)), "max": float(d.max())}

    per_task = {}
    for tid in sorted({r["task_id"] for r in rows}):
        sel = [r for r in rows if r["task_id"] == tid]
        per_task[tid] = {"a": stats("first_close_a", sel), "b": stats("first_close_b", sel),
                         "first_subtask_is_grasp": all(r["grasp_first_subtask"] for r in sel)}
    signed = np.array([r["grasp_end"] - r["first_close_b"] for r in rows if r["first_close_b"] is not None])
    worst = sorted(rows, key=lambda r: -abs(r["grasp_end"] - (r["first_close_b"] if r["first_close_b"] is not None else 9)))[:15]
    check = {
        "num_episodes": n, "num_missing_labels": len(missing), "missing_share": len(missing) / n,
        "sources": dict(collections.Counter(v["source"] for v in out.values())),
        "phases_per_episode": dict(collections.Counter(len(v["phases"]) for v in out.values())),
        "not_in_canonical_order": [k for k, v in out.items() if v.get("order_as_canonical") is False],
        "length_diff_T_orig_minus_T_l4": dict(sorted(collections.Counter(
            (v["T_orig"] - v["T_l4"]) for v in out.values() if v["T_orig"] is not None).items())),
        "grasp_check": {
            "episodes_with_a_grasp_subtask": len(rows), "tolerance": TOL,
            "label_end_vs_first_close_of_episode": stats("first_close_a", rows, "grasp_end_label"),
            "label_end_vs_first_close_after_grasp_start": stats("first_close_b", rows, "grasp_end_label"),
            "corrected_episodes": len(corrections), "corrections": corrections,
            "a_first_close_of_episode": stats("first_close_a", rows),
            "b_first_close_after_grasp_start": stats("first_close_b", rows),
            "b_signed_grasp_end_minus_close": {"median": float(np.median(signed)), "p5": float(np.percentile(signed, 5)),
                                               "p95": float(np.percentile(signed, 95))},
            "b_grasp_first_tasks_only": stats("first_close_b", [r for r in rows if r["grasp_first_subtask"]]),
            "raw_hdf5_close_command_after_grasp_start": stats("first_close_raw", rows),
            "libero4_fingers_closed_after_close_command": stats("fingers_closed_l4", rows),
            "raw_steps_from_close_command_to_grasp": _step_stats([r["grasp_end_step"] - r["first_close_raw_step"]
                                                                  for r in rows if r["first_close_raw_step"] is not None]),
            "regrasp_share": float(np.mean([r["regrasp"] for r in rows])),
            "why_not_within_tolerance": mismatch_categories(out),
            "per_task": per_task, "largest_b": worst},
        "time_utc": time.strftime("%F %T", time.gmtime()), "seconds": round(time.time() - t0, 1),
    }
    check_path.parent.mkdir(parents=True, exist_ok=True)
    check_path.write_text(json.dumps(check, indent=1))
    gc = check["grasp_check"]
    print(f"{n} episodes, {len(missing)} without labels; sources {check['sources']}; phases {check['phases_per_episode']}; "
          f"not canonical order {check['not_in_canonical_order']}")
    for key in ("label_end_vs_first_close_of_episode", "label_end_vs_first_close_after_grasp_start",
                "a_first_close_of_episode", "b_first_close_after_grasp_start", "b_grasp_first_tasks_only",
                "raw_hdf5_close_command_after_grasp_start", "libero4_fingers_closed_after_close_command"):
        s = gc[key]
        print(f"grasp check {key}: n {s['n']}, no close {s['no_close']}, median {s['median']:.4f}, p95 {s['p95']:.4f}, "
              f"share < {TOL}: {s['share_below_tol']:.3f}, max {s['max']:.3f}")
    print("raw steps from the close command to the detected grasp:", gc["raw_steps_from_close_command_to_grasp"],
          "; demos with a regrasp:", round(gc["regrasp_share"], 3), f"; corrected (held grasp runs merged): {len(corrections)}")
    print("signed (grasp end - close), b:", gc["b_signed_grasp_end_minus_close"])
    print("why not within tolerance (vs the fingers stopping, raw steps):", gc["why_not_within_tolerance"]["counts"])
    for tid, s in per_task.items():
        print(f"  task {tid}: b median {s['b']['median']:.3f} p95 {s['b']['p95']:.3f} share {s['b']['share_below_tol']:.2f}"
              f" | a share {s['a']['share_below_tol']:.2f}  grasp first {s['first_subtask_is_grasp']}")


def _step_stats(x: list[int]) -> dict:
    a = np.asarray(x, np.float64)
    return {"n": int(len(a)), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def mismatch_categories(episodes: dict) -> dict:
    """Why a demo's grasp boundary is not within TOL of the gripper closing (raw hdf5, raw steps): compare the
    (corrected) end of the first grasp subtask with the step at which the fingers stop closing after the first close
    command of that subtask (finger width = |gripper qpos| summed; stop = first step >= 2 after the command whose width
    change is < 1 mm)."""
    from contextflow import cappro_labels as L

    cats, examples = collections.Counter(), collections.defaultdict(list)
    lag = []
    for key, v in episodes.items():
        if v["source"] != "labels":
            continue
        gi = next((i for i, p in enumerate(v["phases"]) if p["subtask"].startswith("grasp ")), None)
        if gi is None:
            continue
        rec, demo = L.demo_labels(v["lerobot_episode"])
        T, start, end = v["T_orig"], v["phases"][gi]["start"], v["phases"][gi + 1]["start"]
        f = _raw_file(rec["suite"], rec["hdf5_file"])["data"][rec["demo_key"]]
        closed = np.asarray(f["actions"][:, 6]) > 0
        width = np.abs(np.asarray(f["obs/gripper_states"][()])).sum(1)
        closings = [t for t in range(start, len(closed)) if closed[t] and (t == 0 or not closed[t - 1])]
        c = closings[0]
        d = np.abs(np.diff(width[c:]))
        stop = next((c + i for i in range(2, len(d)) if d[i] < 1e-3), None)
        diff = None if stop is None else (end - stop) / T
        if diff is not None and abs(diff) < TOL:
            cat = "within tolerance"
            lag.append(end - stop)
        elif sum(t <= end for t in closings) > 1:
            cat = "regrasp: the gripper reopens and closes again before the labelled grasp (first attempt missed)"
        elif stop is not None and end > stop and width[stop] >= 0.01:
            cat = "fingers stop on the object, the label (both pads touching or object lifted) comes later"
        elif stop is not None and end > stop:
            cat = "fingers fully closed (< 1 cm) before the label"
        else:
            cat = "label before the fingers stop"
        cats[cat] += 1
        if len(examples[cat]) < 5:
            examples[cat].append({"episode": key, "T": T, "close": c, "fingers_stop": stop, "grasp_end": end})
    n = sum(cats.values())
    return {"rule": mismatch_categories.__doc__.split("\n\n")[0].replace("\n    ", " "), "n": n,
            "counts": dict(cats), "shares": {k: v / n for k, v in cats.items()}, "examples": dict(examples)}


def merge_held_grasp_runs(subtasks: list[dict], grasps: dict, raw_closed: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Correct one labelling artefact. The labeler ends "grasp X" at the start of the last grasp run of X before the
    placement; when the finger contact flickers for more than 10 steps while the object is held, the hold is split into
    runs and the grasp end jumps to a later run (seen up to 100 steps after the real grasp). If the raw gripper command
    stays closed from the end of an earlier run (inside the same grasp subtask) to the start of the chosen run, the runs
    are one hold and the grasp end moves back to the earlier run's start. A genuine regrasp (the command opens between
    the runs) is left as labelled. Returns (subtasks, fixes); the original boundary is kept as label_end/label_start."""
    subs = [dict(s) for s in subtasks]
    fixes = []
    for k, s in enumerate(subs[:-1]):
        if s["source"] != "grasp":
            continue
        runs = [r for r in grasps.get(s["name"].split()[1], []) if r[0] <= s["end"]]
        j = next((i for i, r in enumerate(runs) if r[0] == s["end"]), None)
        if j is None:
            continue
        while j > 0 and runs[j - 1][0] >= s["start"] and raw_closed[runs[j - 1][1]: runs[j][0] + 1].all():
            j -= 1
        new_end = int(runs[j][0])
        if new_end != s["end"]:
            fixes.append({"subtask": s["name"], "label_end": int(s["end"]), "end": new_end, "runs": runs})
            s["label_end"], s["end"] = s["end"], new_end
            subs[k + 1]["label_start"], subs[k + 1]["start"] = subs[k + 1]["start"], new_end
    return subs, fixes


def _contact_task(cap: dict) -> str:
    """first_contact.json task key (raw task name) of a single-subtask caption file."""
    from contextflow import cappro_contact

    want = {"open wooden_cabinet_1_middle_region": "open_the_middle_drawer_of_the_cabinet",
            "on plate_1 main_table_stove_front_region": "push_the_plate_to_the_front_of_the_stove",
            "turnon flat_stove_1": "turn_on_the_stove"}[cap["label_subtasks"][0]]
    assert want in cappro_contact.CONTACT_OBJECT
    return want


if __name__ == "__main__":
    import sys

    assert sys.argv[1:] in (["write"], ["write", "--held_out"]), "usage: python -m contextflow.cappro_phases write [--held_out]"
    write(held_out="--held_out" in sys.argv)
