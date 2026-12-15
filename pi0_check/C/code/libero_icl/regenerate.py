"""Regenerate LIBERO demonstrations at 256x256 and store them per episode.

Follows OpenVLA's experiments/robot/libero/regenerate_libero_dataset.py, which produced the data that
openpi's LIBERO checkpoints were trained on:
  env.seed(0); env.reset(); env.set_init_state(raw_states[0]); 10 dummy steps;
  replay the raw actions, skipping no-ops (|a[:6]| < 1e-4 and same gripper command as the last kept action);
  keep the demo only if the environment reports success at the end.
Observations are converted with the openpi LIBERO client conventions (see common.py).

Output layout (one directory per kept demo, numbered in raw-demo order):
  <out>/task_XX/ep_YY/{top_image,wrist_image}.npy  uint8 [T, 224, 224, 3]
  <out>/task_XX/ep_YY/state.npy                    float32 [T, 8]
  <out>/task_XX/ep_YY/actions.npy                  float32 [T, 7]
  <out>/task_XX/ep_YY/meta.json
  <out>/task_XX/summary.json

Usage:
  python -m libero_icl.regenerate --suite libero_90 --task_ids 0-69 --num_demos 20 \
      --raw_dir $SHARED_ROOT/datasets/libero_original_hdf5/libero_90 --out_dir $ICL_ROOT/data/libero90 --workers 35
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import pathlib
import shutil
import time

import numpy as np


def parse_ids(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return ids


def is_noop(action: np.ndarray, prev_action: np.ndarray | None, threshold: float = 1e-4) -> bool:
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1]


def regenerate_task(task_id: int, suite_name: str, raw_dir: str, out_dir: str, num_demos: int, gpu: int) -> dict:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    import h5py

    from libero_icl import common

    suite = common.get_suite(suite_name)
    task = suite.get_task(task_id)
    task_dir = pathlib.Path(out_dir) / f"task_{task_id:02d}"
    summary_path = task_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    if task_dir.exists():
        shutil.rmtree(task_dir)  # partial output from an interrupted run
    task_dir.mkdir(parents=True)

    env = common.make_env(task, resolution=common.LIBERO_ENV_RESOLUTION, seed=0)
    raw = h5py.File(pathlib.Path(raw_dir) / f"{task.name}_demo.hdf5", "r")["data"]
    raw_keys = sorted(raw.keys(), key=lambda k: int(k.split("_")[1]))

    t0 = time.time()
    kept, failed = [], []
    for key in raw_keys:
        if len(kept) >= num_demos:
            break
        demo = raw[key]
        raw_actions = demo["actions"][()]
        raw_states = demo["states"][()]

        env.reset()
        env.set_init_state(raw_states[0])
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)

        tops, wrists, states, actions = [], [], [], []
        num_noops = 0
        done = False
        for action in raw_actions:
            prev = actions[-1] if actions else None
            if is_noop(action, prev):
                num_noops += 1
                continue
            top, wrist = common.obs_to_images(obs)
            tops.append(top)
            wrists.append(wrist)
            states.append(common.obs_to_state(obs))
            actions.append(action)
            obs, _, done, _ = env.step(action.tolist())

        if not done:
            failed.append(key)
            continue
        ep_dir = task_dir / f"ep_{len(kept):02d}"
        ep_dir.mkdir()
        np.save(ep_dir / "top_image.npy", np.stack(tops))
        np.save(ep_dir / "wrist_image.npy", np.stack(wrists))
        np.save(ep_dir / "state.npy", np.stack(states).astype(np.float32))
        np.save(ep_dir / "actions.npy", np.stack(actions).astype(np.float32))
        meta = {
            "suite": suite_name,
            "task_id": task_id,
            "task_name": task.name,
            "prompt": task.language,
            "src_demo": key,
            "length": len(actions),
            "num_noops": num_noops,
        }
        (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        kept.append(meta)

    env.close()
    summary = {
        "suite": suite_name,
        "task_id": task_id,
        "task_name": task.name,
        "prompt": task.language,
        "num_kept": len(kept),
        "replay_failures": failed,
        "lengths": [m["length"] for m in kept],
        "src_demos": [m["src_demo"] for m in kept],
        "seconds": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task_ids", default="0-69")
    p.add_argument("--num_demos", type=int, default=20)
    p.add_argument("--raw_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--num_gpus", type=int, default=8)
    args = p.parse_args()

    ids = parse_ids(args.task_ids)
    pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    results = {}
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {
            ex.submit(regenerate_task, tid, args.suite, args.raw_dir, args.out_dir, args.num_demos, tid % args.num_gpus): tid
            for tid in ids
        }
        for fut in cf.as_completed(futs):
            tid = futs[fut]
            try:
                s = fut.result()
                results[tid] = s
                print(
                    f"task {tid:02d} kept {s['num_kept']} failed {len(s['replay_failures'])} "
                    f"mean_len {np.mean(s['lengths']) if s['lengths'] else 0:.0f} ({s['seconds']}s) {s['task_name']}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"task {tid:02d} ERROR {type(e).__name__}: {e}", flush=True)
    short = [tid for tid, s in results.items() if s["num_kept"] < args.num_demos]
    print(f"done: {len(results)}/{len(ids)} tasks, tasks with < {args.num_demos} demos: {short}")


if __name__ == "__main__":
    main()
