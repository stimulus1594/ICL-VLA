"""Index of the LeRobot LIBERO data ($LR, read only) and the 224x224 frames (GOAL.md 1.3, 3.2).

  python -m iv.build_index index                 # data/index/{episodes.json, frames.npz}
  python -m iv.build_index frames --workers 48   # data/frames/{top,wrist}.u8 (memmap [N, 224, 224, 3] uint8)

frames.npz: state [N, 8] float32, actions [N, 7] float32, episode_index, frame_index, task_index, index (N = 273,465),
in the order of episodes.json (episode_index ascending); episodes.json gives each episode's task, length and the
offset of its first frame. The frames are the LeRobot 256x256 PNGs (already rotated 180 degrees) through
openpi_client.image_tools.resize_with_pad(., 224, 224) -- the function the evaluation client applies to the simulator's
frames (libero_icl.common.obs_to_images) -- so training and test images go through the same resize. Run in the client
environment (env_client.sh): same PIL as the evaluation client.
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import time

import numpy as np

from iv.consts import DATA, IMG, LR

COLS = ["state", "actions", "frame_index", "episode_index", "task_index", "index"]


def episode_path(ep: int) -> str:
    info = json.load(open(LR / "meta" / "info.json"))
    return str(LR / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep))


def build_index() -> None:
    import pyarrow.parquet as pq

    info = json.load(open(LR / "meta" / "info.json"))
    tasks = {}
    for line in open(LR / "meta" / "tasks.jsonl"):
        d = json.loads(line)
        tasks[d["task_index"]] = d["task"]
    meta = [json.loads(line) for line in open(LR / "meta" / "episodes.jsonl")]
    meta.sort(key=lambda d: d["episode_index"])
    cols = {k: [] for k in COLS}
    episodes, offset = [], 0
    for m in meta:
        ep = m["episode_index"]
        t = pq.read_table(episode_path(ep), columns=COLS).to_pydict()
        n = len(t["frame_index"])
        assert n == m["length"], (ep, n, m["length"])
        assert t["frame_index"] == list(range(n)), ep
        assert set(t["episode_index"]) == {ep}, ep
        ti = set(t["task_index"])
        assert len(ti) == 1, ep
        ti = ti.pop()
        assert m["tasks"] == [tasks[ti]], (ep, m["tasks"], tasks[ti])
        for k in COLS:
            cols[k].extend(t[k])
        episodes.append({"episode_index": ep, "task_index": ti, "task": tasks[ti], "length": n, "offset": offset})
        offset += n
    arr = {"state": np.asarray(cols["state"], np.float32), "actions": np.asarray(cols["actions"], np.float32)}
    for k in ("frame_index", "episode_index", "task_index", "index"):
        arr[k] = np.asarray(cols[k], np.int64)
    assert len(episodes) == info["total_episodes"] and offset == info["total_frames"], (len(episodes), offset)
    assert len(tasks) == info["total_tasks"]
    out = DATA / "index"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "frames.npz", **arr)
    json.dump({"source": str(LR), "codebase_version": info["codebase_version"], "num_episodes": len(episodes),
               "num_frames": offset, "tasks": {str(k): v for k, v in sorted(tasks.items())}, "episodes": episodes},
              open(out / "episodes.json", "w"), indent=1)
    print(f"{len(episodes)} episodes, {offset} frames, {len(tasks)} tasks; index == offsets: "
          f"{bool((arr['index'] == np.arange(offset)).all())}")


def load_index() -> tuple[dict, dict]:
    ix = json.load(open(DATA / "index" / "episodes.json"))
    fr = dict(np.load(DATA / "index" / "frames.npz"))
    return ix, fr


def _frames_job(job) -> int:
    import pyarrow.parquet as pq
    from PIL import Image
    from openpi_client import image_tools

    eps, n_total = job
    top = np.memmap(DATA / "frames" / "top.u8", np.uint8, "r+", shape=(n_total, IMG, IMG, 3))
    wrist = np.memmap(DATA / "frames" / "wrist.u8", np.uint8, "r+", shape=(n_total, IMG, IMG, 3))
    done = 0
    for ep, offset, n in eps:
        t = pq.read_table(episode_path(ep), columns=["image", "wrist_image"]).to_pydict()
        for col, mm in (("image", top), ("wrist_image", wrist)):
            ims = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t[col]])
            assert ims.shape == (n, 256, 256, 3), ims.shape
            mm[offset:offset + n] = image_tools.resize_with_pad(ims, IMG, IMG)
        done += n
    top.flush()
    wrist.flush()
    return done


def build_frames(workers: int) -> None:
    ix, _ = load_index()
    n_total = ix["num_frames"]
    out = DATA / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("top", "wrist"):
        np.memmap(out / f"{name}.u8", np.uint8, "w+", shape=(n_total, IMG, IMG, 3)).flush()
    eps = [(e["episode_index"], e["offset"], e["length"]) for e in ix["episodes"]]
    jobs = [(eps[i::workers * 4], n_total) for i in range(workers * 4)]
    t0, done = time.time(), 0
    with mp.Pool(workers) as pool:
        for n in pool.imap_unordered(_frames_job, jobs):
            done += n
            print(f"  {done}/{n_total} frames ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"num_frames": n_total, "shape": [n_total, IMG, IMG, 3], "dtype": "uint8",
               "files": ["top.u8", "wrist.u8"], "resize": "openpi_client.image_tools.resize_with_pad(256 -> 224)",
               "seconds": round(time.time() - t0, 1)}, open(out / "frames.json", "w"), indent=1)


def open_frames(mode: str = "r") -> tuple[np.ndarray, np.ndarray]:
    meta = json.load(open(DATA / "frames" / "frames.json"))
    shape = tuple(meta["shape"])
    return (np.memmap(DATA / "frames" / "top.u8", np.uint8, mode, shape=shape),
            np.memmap(DATA / "frames" / "wrist.u8", np.uint8, mode, shape=shape))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["index", "frames"])
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args()
    if a.what == "index":
        build_index()
    else:
        build_frames(a.workers)


if __name__ == "__main__":
    main()
