"""Convert the openpi LIBERO LeRobot dataset (physical-intelligence/libero: LIBERO spatial/object/goal/10, 1693 episodes,
the data pi0_fast_libero and pi05_libero were trained on) into the episode layout of regenerate.py.

The LeRobot images are 256x256 and already rotated like the openpi client does, so they only get resized with pad to
224 (the same function the client uses). Tasks are numbered from --task_offset (default 100) in the order of
meta/tasks.jsonl so they never collide with LIBERO-90 ids; up to --max_eps episodes are kept per task.

  python -m libero_icl.convert_lerobot --out_dir $ICL_ROOT/data/libero90 --max_eps 20 --workers 32
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import io
import json
import pathlib

import numpy as np


def convert_episode(parquet: str, ep_dir: str, prompt: str, task_id: int) -> int:
    import pyarrow.parquet as pq
    from PIL import Image

    from openpi_client import image_tools

    rows = pq.read_table(parquet).to_pylist()
    ep_dir = pathlib.Path(ep_dir)
    tmp = ep_dir.with_name(ep_dir.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)

    def img(key):
        frames = np.stack([np.asarray(Image.open(io.BytesIO(r[key]["bytes"]))) for r in rows])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(frames, 224, 224))

    np.save(tmp / "top_image.npy", img("image"))
    np.save(tmp / "wrist_image.npy", img("wrist_image"))
    np.save(tmp / "state.npy", np.array([r["state"] for r in rows], dtype=np.float32))
    np.save(tmp / "actions.npy", np.array([r["actions"] for r in rows], dtype=np.float32))
    meta = {"suite": "libero_4suites_lerobot", "task_id": task_id, "prompt": prompt, "src": parquet, "length": len(rows)}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp.rename(ep_dir)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default="/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--task_offset", type=int, default=100)
    p.add_argument("--max_eps", type=int, default=20)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    root = pathlib.Path(args.dataset_dir)
    tasks = {}
    for line in (root / "meta" / "tasks.jsonl").read_text().splitlines():
        row = json.loads(line)
        tasks[row["task_index"]] = row["task"]
    by_task = collections.defaultdict(list)
    for line in (root / "meta" / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        e = row["episode_index"]
        task_index = next(t for t, name in tasks.items() if name == row["tasks"][0])
        by_task[task_index].append(e)

    jobs = []
    out = pathlib.Path(args.out_dir)
    for task_index, eps in sorted(by_task.items()):
        tid = args.task_offset + task_index
        task_dir = out / f"task_{tid:03d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        for k, e in enumerate(sorted(eps)[: args.max_eps]):
            ep_dir = task_dir / f"ep_{k:02d}"
            if ep_dir.exists():
                continue
            parquet = root / "data" / f"chunk-{e // 1000:03d}" / f"episode_{e:06d}.parquet"
            jobs.append((str(parquet), str(ep_dir), tasks[task_index], tid))
        (task_dir / "summary.json").write_text(json.dumps(
            {"task_id": tid, "prompt": tasks[task_index], "num_kept": min(len(eps), args.max_eps),
             "src_episodes": sorted(eps)[: args.max_eps]}, indent=1))
    print(f"{len(by_task)} tasks, {len(jobs)} episodes to convert", flush=True)
    with cf.ProcessPoolExecutor(args.workers) as ex:
        for n, _ in enumerate(cf.as_completed([ex.submit(convert_episode, *j) for j in jobs])):
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
