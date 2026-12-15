"""data/ against the LeRobot data at its new path (GOAL.md path notation, changed 12-08 07:15). data/index and
data/frames were built at 08:2x-09:24 through the old ~/.cache symlink, which points into the old shared directory;
this reads only the new $LR (iv.consts.LR) and checks, without rebuilding anything:
  1. meta/info.json (episodes, frames, tasks, codebase version), meta/tasks.jsonl and meta/episodes.jsonl against
     data/index/episodes.json (every episode's task and length);
  2. every episode's parquet (all 1,693): the non-image columns (state, actions, frame_index, episode_index,
     task_index, index) against data/index/frames.npz, exactly;
  3. 36 episodes drawn with seed 0, 3 frames each (first, middle, last): the 256 images through
     openpi_client.image_tools.resize_with_pad(., 224, 224) against data/frames/{top,wrist}.u8, exactly;
  4. md5 of the meta files against both columns of $ZW/reports/shared_migration_check_20261208/hash/md5.tsv.
Client environment (the PIL and openpi_client of build_index):
  python scripts/check_lr_new_path.py --out outputs/m1/lr_new_path_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import time

import numpy as np

from iv.build_index import COLS, load_index, open_frames
from iv.consts import IMG, LR, ZW

MD5 = ZW / "reports" / "shared_migration_check_20261208" / "hash" / "md5.tsv"  # read only


def episode_file(info: dict, ep: int) -> pathlib.Path:
    return LR / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)


def main() -> None:
    import pyarrow.parquet as pq
    from openpi_client import image_tools
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t0 = time.time()
    assert str(LR) == "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot", LR
    assert not LR.is_symlink(), LR
    rep: dict = {"lr": str(LR), "lr_resolved": str(LR.resolve()), "errors": []}
    err = rep["errors"]
    ix, fr = load_index()
    info = json.load(open(LR / "meta" / "info.json"))
    rep["info"] = {k: info[k] for k in ("codebase_version", "total_episodes", "total_frames", "total_tasks")}
    if (info["total_episodes"], info["total_frames"], info["total_tasks"]) != (ix["num_episodes"], ix["num_frames"],
                                                                                 len(ix["tasks"])):
        err.append("info.json totals")
    if info["codebase_version"] != ix["codebase_version"]:
        err.append("codebase_version")
    tasks = {}
    for line in open(LR / "meta" / "tasks.jsonl"):
        d = json.loads(line)
        tasks[str(d["task_index"])] = d["task"]
    if tasks != ix["tasks"]:
        err.append("tasks.jsonl")
    meta = {d["episode_index"]: d for d in (json.loads(x) for x in open(LR / "meta" / "episodes.jsonl"))}
    bad = [e["episode_index"] for e in ix["episodes"]
           if meta[e["episode_index"]]["length"] != e["length"] or meta[e["episode_index"]]["tasks"] != [e["task"]]]
    if bad or len(meta) != len(ix["episodes"]):
        err.append(f"episodes.jsonl: {bad[:5]}")
    # 2. non-image columns of every episode
    n_cols_bad = []
    for e in ix["episodes"]:
        ep, o, n = e["episode_index"], e["offset"], e["length"]
        t = pq.read_table(episode_file(info, ep), columns=COLS).to_pydict()
        for k in COLS:
            want = fr[k][o:o + n]
            got = np.asarray(t[k], want.dtype)
            if got.shape != want.shape or not np.array_equal(got, want):
                n_cols_bad.append((ep, k))
    rep["episodes_checked_columns"] = len(ix["episodes"])
    rep["column_mismatches"] = n_cols_bad[:20]
    if n_cols_bad:
        err.append(f"{len(n_cols_bad)} column mismatches")
    # 3. images of 36 episodes x 3 frames
    top, wrist = open_frames()
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(ix["episodes"]), 36, replace=False).tolist())
    img_bad, n_img = [], 0
    for j in pick:
        e = ix["episodes"][j]
        ep, o, n = e["episode_index"], e["offset"], e["length"]
        t = pq.read_table(episode_file(info, ep), columns=["image", "wrist_image"]).to_pydict()
        for f in (0, n // 2, n - 1):
            for col, mm in (("image", top), ("wrist_image", wrist)):
                im = np.asarray(Image.open(io.BytesIO(t[col][f]["bytes"])).convert("RGB"))
                got = image_tools.resize_with_pad(im[None], IMG, IMG)[0]
                n_img += 1
                if not np.array_equal(got, np.asarray(mm[o + f])):
                    img_bad.append((ep, f, col))
    rep["image_episodes"] = [ix["episodes"][j]["episode_index"] for j in pick]
    rep["images_checked"] = n_img
    rep["image_mismatches"] = img_bad
    if img_bad:
        err.append(f"{len(img_bad)} image mismatches")
    # 4. md5 of the meta files against the migration check (old and new copies)
    ref = {}
    for line in open(MD5):
        k, m1, m2 = line.rstrip("\n").split("\t")
        if k.startswith("datasets/libero_lerobot/"):
            ref[k[len("datasets/libero_lerobot/"):]] = (m1, m2)
    rep["migration_check_rows"] = len(ref)
    rep["migration_check_equal_rows"] = sum(m1 == m2 for m1, m2 in ref.values())
    md5 = {}
    for rel in ("meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl", "meta/stats.json"):
        h = hashlib.md5(open(LR / rel, "rb").read()).hexdigest()
        md5[rel] = {"new_path": h, "migration_check": list(ref.get(rel, ("?", "?")))}
        if ref.get(rel) != (h, h):
            err.append(f"md5 {rel}")
    rep["meta_md5"] = md5
    rep["seconds"] = round(time.time() - t0, 1)
    rep["ok"] = not err
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("image_episodes",)}, indent=1))


if __name__ == "__main__":
    main()
