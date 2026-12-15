"""CapPro support-video bank from LIBERO-Ego (cappro GOAL.md 5.1).

extract: for each of the 2,000 first-person videos ($EGO/manifest.jsonl), decode the mp4 with PyAV, take 8 frames at
  j_i = round(linspace(0, n-1, 8)) (n = decoded frames; paper eq. 3: progress p_i = j_i / (n-1)), resize them with
  openpi_client.image_tools.resize_with_pad to 224x224 (640x480 -> 224x168 plus 28 black rows above and below, as
  contextflow.prep_ego / video_icl) and write, in the layout of the released SupportVideoBank,
    $CP/data/support_bank/human/<suite>_task<NN>/libero/demo_<KK>/ego/frames.npy   (8, 224, 224, 3) uint8
    $CP/data/support_bank/human/<suite>_task<NN>/libero/demo_<KK>/ego/meta.json    progress, frame indices, n_frames, ...
  Only the video pixels go into frames.npy; from the hdf5 only the attribute acting_hand is read (for the captions).
check: every file loads with the released openpi.policies.support_video.SupportVideoBank.load (shape, dtype,
  progress); decoded frame count = manifest n_frames; frame indices and progress follow the rule; no black or flat
  frame (picture rows 28..195: mean >= 10 and std >= 5); padding rows are black; first and last frame identical to
  video_icl's 16-frame extraction (same decoder and resize; read-only); per suite two videos as 8-frame strips
  (outputs/report/support_bank_check_<suite>.png); summary outputs/report/support_bank_summary.json.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_bank extract --workers 64
  python -m contextflow.cappro_bank check
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import time

import numpy as np

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
VID_ROOT = os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")
EGO_ROOT = os.environ.get("EGO_ROOT", "/high_perf_store3/users/fuhu/zero-wam/embodied_icl/data/LIBERO-Ego")
BANK_ROOT = f"{CP_ROOT}/data/support_bank"
VIDEO_ICL_FRAMES = f"{VID_ROOT}/data/ego_frames"
TASK_CONFIG = "libero"
VIEW = "ego"
NUM_FRAMES = 8
SIZE = 224
PAD_ROWS = 28  # (224 - 168) / 2


def uniform_indices(length: int, n: int) -> np.ndarray:
    return np.round(np.linspace(0, length - 1, n)).astype(np.int64)


def manifest() -> list[dict]:
    return [json.loads(line) for line in open(f"{EGO_ROOT}/manifest.jsonl")]


def task_name(suite: str, task_id: int) -> str:
    """SupportVideoBank task name of a LIBERO-Ego task, e.g. libero_spatial_task03 (= LIBERO-Ego's 'task' field)."""
    return f"{suite}_task{task_id:02d}"


def support_id(demo: int) -> str:
    return f"demo_{demo:02d}"


def _rec_ids(rec: dict) -> tuple[str, str]:
    """(task name, support id) of a manifest record; rec['file'] = demos/<suite>/task<NN>/demo_<KK>.hdf5."""
    demo = int(pathlib.Path(rec["file"]).stem.split("_")[1])
    assert rec["task"] == task_name(rec["suite"], rec["task_id"]), rec
    return rec["task"], support_id(demo)


def view_dir(task: str, sid: str, root: str = BANK_ROOT) -> pathlib.Path:
    return pathlib.Path(root) / "human" / task / TASK_CONFIG / sid / VIEW


def extract_one(rec: dict) -> dict:
    import av
    import h5py
    from openpi_client import image_tools

    task, sid = _rec_ids(rec)
    dst = view_dir(task, sid)
    if (dst / "meta.json").exists():
        return {"file": rec["file"], "skipped": True}
    t0 = time.time()
    with av.open(f"{EGO_ROOT}/{rec['video']}") as c:
        n_stream = c.streams.video[0].frames
        decoded = list(c.decode(video=0))
    n = len(decoded)
    idx = uniform_indices(n, NUM_FRAMES)
    rgb = np.stack([decoded[int(i)].to_ndarray(format="rgb24") for i in idx])
    del decoded
    frames = image_tools.resize_with_pad(rgb, SIZE, SIZE).astype(np.uint8)
    with h5py.File(f"{EGO_ROOT}/{rec['file']}", "r") as h:
        hand = str(h.attrs["acting_hand"])
    progress = (idx / (n - 1)).astype(np.float64)
    meta = {
        "support_type": "human", "task_name": task, "task_config": TASK_CONFIG, "support_id": sid, "view": VIEW,
        "progress": [float(p) for p in progress], "frame_indices": [int(i) for i in idx], "n_frames": int(n),
        "n_frames_manifest": int(rec["n_frames"]), "n_frames_stream": int(n_stream), "source_shape": list(rgb.shape[1:]),
        "suite": rec["suite"], "task_id": int(rec["task_id"]), "language": rec["language"], "acting_hand": hand,
        "fps": rec["fps"], "video": rec["video"],
        "rule": "j_i = round(linspace(0, n-1, 8)), progress = j_i / (n-1); openpi_client resize_with_pad to 224x224",
    }
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / f"frames.tmp{os.getpid()}.npy"
    np.save(tmp, frames)
    tmp.rename(dst / "frames.npy")
    (dst / "meta.json.tmp").write_text(json.dumps(meta, indent=1))
    (dst / "meta.json.tmp").rename(dst / "meta.json")  # written last: its presence marks a finished video
    return {"file": rec["file"], "n_frames": n, "n_stream": n_stream, "n_manifest": rec["n_frames"],
            "seconds": round(time.time() - t0, 2)}


def extract(args) -> None:
    import multiprocessing as mp

    recs = manifest()
    todo = [r for r in recs if not (view_dir(*_rec_ids(r)) / "meta.json").exists()]
    print(f"{time.strftime('%F %T', time.gmtime())} {len(recs)} videos, {len(todo)} to extract, {args.workers} workers", flush=True)
    t0 = time.time()
    bad = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(extract_one, todo, chunksize=1)):
            if not r.get("skipped") and not (r["n_frames"] == r["n_manifest"] == r["n_stream"]):
                bad.append(r)
                print("frame count mismatch", r, flush=True)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    print(f"{time.strftime('%F %T', time.gmtime())} extracted {len(todo)} videos in {time.time() - t0:.0f}s; "
          f"{len(bad)} frame-count mismatches", flush=True)


def check(args) -> None:
    from PIL import Image, ImageDraw

    from openpi.policies.support_video import SupportVideoBank

    bank = SupportVideoBank(BANK_ROOT, num_frames=NUM_FRAMES)
    recs = manifest()
    problems, stats = [], []
    per_task = collections.Counter()
    hands = collections.defaultdict(set)
    vicl_same = 0
    t0 = time.time()
    for rec in recs:
        task, sid = _rec_ids(rec)
        try:
            d = bank.load(task, TASK_CONFIG, sid, VIEW)  # the released loader: shape, dtype, progress in [0, 1]
        except Exception as e:
            problems.append(f"{task}/{sid}: SupportVideoBank.load failed: {e}")
            continue
        meta = json.loads((view_dir(task, sid) / "meta.json").read_text())
        f, p, n = d["support_images"], d["support_frame_progress"], meta["n_frames"]
        idx = uniform_indices(n, NUM_FRAMES)
        if not (n == rec["n_frames"] == meta["n_frames_manifest"] == meta["n_frames_stream"]):
            problems.append(f"{task}/{sid}: n_frames {n} stream {meta['n_frames_stream']} manifest {rec['n_frames']}")
        if meta["frame_indices"] != idx.tolist() or idx[0] != 0 or idx[-1] != n - 1:
            problems.append(f"{task}/{sid}: frame indices {meta['frame_indices']}")
        if not np.allclose(p, idx / (n - 1), atol=1e-7) or p[0] != 0.0 or p[-1] != 1.0:
            problems.append(f"{task}/{sid}: progress {p.tolist()}")
        if not d["support_image_mask"].all():
            problems.append(f"{task}/{sid}: mask")
        inner = f[:, PAD_ROWS:SIZE - PAD_ROWS].reshape(NUM_FRAMES, -1).astype(np.float32)
        pad_max = int(max(f[:, : PAD_ROWS - 1].max(), f[:, SIZE - PAD_ROWS + 1:].max()))
        st = {"video": f"{task}/{sid}", "min_frame_mean": float(inner.mean(1).min()), "min_frame_std": float(inner.std(1).min()),
              "pad_max": pad_max}
        stats.append(st)
        if st["min_frame_mean"] < 10 or st["min_frame_std"] < 5:
            problems.append(f"{task}/{sid}: dark or flat frame {st}")
        # video_icl's extraction of the same video (16 frames, same decoder and resize): first and last frame agree
        vz = pathlib.Path(VIDEO_ICL_FRAMES) / rec["suite"] / f"task{rec['task_id']:02d}" / f"{sid}.npz"
        if vz.exists():
            with np.load(vz) as z:
                same = np.array_equal(z["frames16"][0], f[0]) and np.array_equal(z["frames16"][-1], f[-1]) \
                    and int(z["n_frames"]) == n
            vicl_same += same
            if not same:
                problems.append(f"{task}/{sid}: first/last frame differ from video_icl {vz}")
        per_task[task] += 1
        hands[task].add(meta["acting_hand"])
    print(f"checked {len(recs)} videos in {time.time() - t0:.0f}s, {len(problems)} problems", flush=True)
    for x in problems[:20]:
        print("  ", x)
    rep = pathlib.Path(CP_ROOT) / "outputs" / "report"
    rep.mkdir(parents=True, exist_ok=True)
    # 8-frame strips: two videos per suite (demo_00 of the first task, demo_25 of the last task), checked by eye
    pictures = {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        tasks = sorted(t for t in per_task if t.startswith(suite + "_task"))
        rows = []
        for t, k in ((tasks[0], 0), (tasks[-1], 25)):
            d = bank.load(t, TASK_CONFIG, support_id(k), VIEW)
            meta = json.loads((view_dir(t, support_id(k)) / "meta.json").read_text())
            im = Image.fromarray(np.concatenate(list(d["support_images"]), axis=1))
            ImageDraw.Draw(im).text((4, 4), f"{t}/{support_id(k)} ({meta['acting_hand']} hand) frames {meta['frame_indices']} "
                                    f"of {meta['n_frames']}: {meta['language']}", fill=(255, 255, 0))
            rows.append(np.asarray(im))
        path = rep / f"support_bank_check_{suite}.png"
        Image.fromarray(np.concatenate(rows, axis=0)).save(path)
        pictures[suite] = str(path)
    hand_by_task = {t: sorted(h) for t, h in sorted(hands.items())}
    summary = {
        "bank_root": BANK_ROOT, "time_utc": time.strftime("%F %T", time.gmtime()), "num_videos": len(recs),
        "num_loaded": len(stats), "problems": problems, "frames_per_video": NUM_FRAMES, "image_size": [SIZE, SIZE, 3],
        "rule": "j_i = round(linspace(0, n-1, 8)), progress j_i/(n-1); resize_with_pad (openpi_client) to 224x224",
        "min_frame_mean_over_all": min(s["min_frame_mean"] for s in stats),
        "min_frame_std_over_all": min(s["min_frame_std"] for s in stats),
        "max_padding_pixel": max(s["pad_max"] for s in stats),
        "videos_per_task": dict(sorted(per_task.items())),
        "first_last_frame_identical_to_video_icl": vicl_same,
        "acting_hand_by_task": hand_by_task,
        "tasks_with_mixed_hands": [t for t, h in hand_by_task.items() if len(h) > 1],
        "left_hand_tasks": [t for t, h in hand_by_task.items() if h == ["left"]],
        "pictures": pictures,
        "disk_bytes": sum(p.stat().st_size for p in pathlib.Path(BANK_ROOT).rglob("*") if p.is_file()),
    }
    (rep / "support_bank_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("videos_per_task", "acting_hand_by_task", "problems")},
                     indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--workers", type=int, default=64)
    sub.add_parser("check")
    args = p.parse_args()
    {"extract": extract, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
