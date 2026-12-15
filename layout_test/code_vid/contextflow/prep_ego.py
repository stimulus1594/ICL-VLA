"""Pre-extracted LIBERO-Ego frames (video_icl GOAL.md 5.2 / 5.4).

extract: for every one of the 2,000 first-person videos, decode the video, take N=16 and N=32 frames at
  round(linspace(0, n-1, N)) (both ends included, data.uniform_indices), resize them with
  openpi_client.image_tools.resize_with_pad to 224x224 (aspect ratio kept, black padding) and save
  $VID_ROOT/data/ego_frames/<suite>/task<NN>/demo_<KK>.npz with
    frames16 [16, 224, 224, 3] uint8, idx16 [16], frames32 [32, 224, 224, 3] uint8, idx32 [32],
    n_frames (frames decoded from the video), n_frames_manifest (manifest.jsonl).
  Only the video pixels are used; the hdf5 files (hands, head pose) and the calibration files are not read.
check: verifies every file (keys, shapes, dtypes, indices, frame count = manifest), writes the task correspondence
  (LIBERO-Ego (suite, task_id) <-> libero4 suite_map (suite, suite_task_id)), the counts of training / held-out videos,
  outputs/report/ego_frames_summary.json and the picture outputs/report/ego_frames_check.png.

  source $VID/env.sh
  python -m contextflow.prep_ego extract --workers 48
  python -m contextflow.prep_ego check
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import time

import numpy as np

VID_ROOT = os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
EGO_ROOT = os.environ.get("EGO_ROOT", "/high_perf_store3/users/fuhu/zero-wam/embodied_icl/data/LIBERO-Ego")
FRAMES_DIR = f"{VID_ROOT}/data/ego_frames"
NS = (16, 32)
SIZE = 224


def uniform_indices(length: int, n: int) -> np.ndarray:
    return np.round(np.linspace(0, length - 1, n)).astype(np.int64)


def manifest() -> list[dict]:
    return [json.loads(line) for line in open(f"{EGO_ROOT}/manifest.jsonl")]


def out_path(rec: dict) -> pathlib.Path:
    # rec["file"] = demos/<suite>/task<NN>/demo_<KK>.hdf5
    rel = pathlib.Path(rec["file"]).relative_to("demos").with_suffix(".npz")
    return pathlib.Path(FRAMES_DIR) / rel


def extract_one(rec: dict) -> dict:
    import av
    from openpi_client import image_tools

    dst = out_path(rec)
    if dst.exists():
        return {"file": rec["file"], "skipped": True}
    t0 = time.time()
    n_stream = None
    frames = []
    with av.open(f"{EGO_ROOT}/{rec['video']}") as c:
        n_stream = c.streams.video[0].frames
        decoded = list(c.decode(video=0))  # av.VideoFrame (still yuv); converted to rgb only where needed
    n = len(decoded)
    idx = {k: uniform_indices(n, k) for k in NS}
    need = sorted(set(np.concatenate(list(idx.values())).tolist()))
    rgb = {i: decoded[i].to_ndarray(format="rgb24") for i in need}
    del decoded, frames
    out = {}
    for k in NS:
        imgs = np.stack([rgb[int(i)] for i in idx[k]])
        out[f"frames{k}"] = image_tools.resize_with_pad(imgs, SIZE, SIZE).astype(np.uint8)
        out[f"idx{k}"] = idx[k]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out, n_frames=np.int64(n), n_frames_manifest=np.int64(rec["n_frames"]))
    tmp.rename(dst)
    return {"file": rec["file"], "n_frames": n, "n_stream": n_stream, "n_manifest": rec["n_frames"],
            "seconds": round(time.time() - t0, 2)}


def extract(args) -> None:
    import multiprocessing as mp

    recs = manifest()
    todo = [r for r in recs if not out_path(r).exists()]
    print(f"{len(recs)} videos, {len(todo)} to extract, {args.workers} workers", flush=True)
    t0 = time.time()
    bad = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(extract_one, todo, chunksize=1)):
            if not r.get("skipped") and not (r["n_frames"] == r["n_manifest"] == r["n_stream"]):
                bad.append(r)
                print("frame count mismatch", r, flush=True)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    print(f"extracted {len(todo)} videos in {time.time() - t0:.0f}s; {len(bad)} frame-count mismatches", flush=True)


def task_table() -> list[dict]:
    """The 40 tasks: LIBERO-Ego (suite, task_id) <-> libero4 (suite, suite_task_id), with their role."""
    ego_tasks = json.load(open(f"{EGO_ROOT}/tasks.json"))
    suite_map = json.load(open(f"{CF_ROOT}/data/libero4/suite_map.json"))
    splits = json.load(open(f"{CF_ROOT}/data/splits.json"))
    held = {v["task_index"]: k for k, v in splits["held_out"].items()}
    gate = {v["task_index"]: k for k, v in splits["train_eval_tasks"].items()}
    train = set(splits["text_train_task_indices"])
    rows = []
    for e in ego_tasks:
        m = [o for o in suite_map if o["suite"] == e["suite"] and o["suite_task_id"] == e["task_id"]]
        assert len(m) == 1, e
        o = m[0]
        ti = o["task_index"]
        role = held.get(ti) or ("train" + (f" ({gate[ti]})" if ti in gate else "") if ti in train else None)
        assert role is not None, (e, "neither training nor held-out")
        rows.append({"suite": e["suite"], "ego_task_id": e["task_id"], "ego_dir": f"{e['suite']}/task{e['task_id']:02d}",
                     "suite_task_id": o["suite_task_id"], "task_index": ti, "cf_task_id": o["cf_task_id"],
                     "role": role, "instruction": o["instruction"], "ego_language": e["language"],
                     "same_instruction": e["language"] == o["instruction"], "ego_demos": e["demos"]})
    assert len(rows) == 40 and len({r["task_index"] for r in rows}) == 40
    return rows


def check(args) -> None:
    from PIL import Image, ImageDraw

    recs = manifest()
    rows = task_table()
    by_dir = {r["ego_dir"]: r for r in rows}
    problems, stats = [], []
    per_task = collections.Counter()
    t0 = time.time()
    for rec in recs:
        p = out_path(rec)
        if not p.exists():
            problems.append(f"missing {p}")
            continue
        z = np.load(p)
        n = int(z["n_frames"])
        if n != rec["n_frames"] or int(z["n_frames_manifest"]) != rec["n_frames"]:
            problems.append(f"{p}: n_frames {n} vs manifest {rec['n_frames']}")
        for k in NS:
            f, i = z[f"frames{k}"], z[f"idx{k}"]
            if f.shape != (k, SIZE, SIZE, 3) or f.dtype != np.uint8:
                problems.append(f"{p}: frames{k} {f.shape} {f.dtype}")
            if not np.array_equal(i, uniform_indices(n, k)) or i[0] != 0 or i[-1] != n - 1:
                problems.append(f"{p}: idx{k} wrong")
        f16 = z["frames16"]
        # content inside the padding (rows 28..195 hold the 640x480 picture resized to 224x168)
        inner = f16[:, 28:196].reshape(16, -1).astype(np.float32)
        stats.append({"file": rec["file"], "min_frame_mean": float(inner.mean(1).min()), "min_frame_std": float(inner.std(1).min()),
                      "pad_max": int(max(f16[:, :27].max(), f16[:, 197:].max()))})
        per_task[str(pathlib.Path(rec["file"]).parent.relative_to("demos"))] += 1
    print(f"checked {len(recs)} files in {time.time() - t0:.0f}s, {len(problems)} problems", flush=True)
    for x in problems[:20]:
        print("  ", x)
    dark = [s for s in stats if s["min_frame_mean"] < 10 or s["min_frame_std"] < 5]

    held_dirs = [r["ego_dir"] for r in rows if r["role"] in ("S1", "S2", "O1", "O2")]
    train_dirs = [r["ego_dir"] for r in rows if r["role"].startswith("train")]
    dur = collections.defaultdict(list)
    for rec in recs:
        dur[str(pathlib.Path(rec["file"]).parent.relative_to("demos"))].append(rec["duration_s"])
    summary = {
        "frames_dir": FRAMES_DIR,
        "num_videos": len(recs),
        "num_files_ok": len(recs) - len({x.split(":")[0].replace("missing ", "") for x in problems}),
        "problems": problems,
        "frames_per_video": list(NS),
        "image_size": [SIZE, SIZE, 3],
        "index_rule": "round(linspace(0, n-1, N)), n = frames decoded from the mp4 (equal to manifest n_frames)",
        "resize": "openpi_client.image_tools.resize_with_pad (PIL bilinear, aspect kept, black padding)",
        "dark_or_flat_videos": dark,
        "min_frame_mean_over_all": min(s["min_frame_mean"] for s in stats),
        "min_frame_std_over_all": min(s["min_frame_std"] for s in stats),
        "max_padding_pixel": max(s["pad_max"] for s in stats),
        "videos_per_task": dict(sorted(per_task.items())),
        "training_tasks": len(train_dirs),
        "training_videos": sum(per_task[d] for d in train_dirs),
        "held_out_tasks": {r["role"]: r["ego_dir"] for r in rows if r["role"] in ("S1", "S2", "O1", "O2")},
        "held_out_videos_excluded_from_training": sum(per_task[d] for d in held_dirs),
        "held_out_median_duration_s": {r["role"]: float(np.median(dur[r["ego_dir"]])) for r in rows
                                       if r["role"] in ("S1", "S2", "O1", "O2")},
        "task_table": rows,
        "all_instructions_identical": all(r["same_instruction"] for r in rows),
        "disk_bytes": sum(out_path(r).stat().st_size for r in recs if out_path(r).exists()),
    }
    rep = pathlib.Path(VID_ROOT) / "outputs" / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "ego_frames_summary.json").write_text(json.dumps(summary, indent=1))

    # picture: per suite 2 demos (task 0 demo 0 and the first held-out / last task's demo 25), first, middle, last frame
    picks = []
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        dirs = sorted({r["ego_dir"] for r in rows if r["suite"] == suite})
        held = [r["ego_dir"] for r in rows if r["suite"] == suite and r["role"] in ("S1", "S2", "O1", "O2")]
        picks += [(dirs[0], 0), ((held[0] if held else dirs[-1]), 25)]
    tiles = []
    for d, k in picks:
        z = np.load(f"{FRAMES_DIR}/{d}/demo_{k:02d}.npz")
        f = z["frames16"]
        row = np.concatenate([f[0], f[len(f) // 2], f[-1]], axis=1)
        im = Image.fromarray(row)
        ImageDraw.Draw(im).text((4, 4), f"{d}/demo_{k:02d}  frames {z['idx16'][0]},{z['idx16'][len(f) // 2]},{z['idx16'][-1]}"
                                f" of {int(z['n_frames'])}  ({by_dir[d]['role']})", fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    Image.fromarray(np.concatenate(tiles, axis=0)).save(rep / "ego_frames_check.png")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("task_table", "videos_per_task", "problems",
                                                                     "dark_or_flat_videos")}, indent=1))
    print(f"dark/flat videos: {len(dark)}; picture: {rep / 'ego_frames_check.png'}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--workers", type=int, default=48)
    sub.add_parser("check")
    args = p.parse_args()
    {"extract": extract, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
