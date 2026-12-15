"""Offline sanity check of an openpi LIBERO policy on its own training data.

Runs the policy on frames of the physical-intelligence/libero LeRobot dataset and reports the mean absolute error
between the predicted and ground-truth action chunks (first `--steps` actions). A config whose transforms do not
match the checkpoint (normalization type, extra delta transform) gives errors several times larger.

Usage (upstream code base):
  source icl/env.sh openpi
  python -m libero_icl.check_openpi_policy --config pi0_fast_libero --checkpoint $ICL_ROOT/checkpoints/pi0_fast_libero
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


def load_frames(dataset_dir: pathlib.Path, episodes: list[int], stride: int, horizon: int):
    tasks = {}
    for line in (dataset_dir / "meta" / "tasks.jsonl").read_text().splitlines():
        row = json.loads(line)
        tasks[row["task_index"]] = row["task"]
    for e in episodes:
        path = dataset_dir / "data" / f"chunk-{e // 1000:03d}" / f"episode_{e:06d}.parquet"
        rows = pq.read_table(path).to_pylist()
        actions = np.array([r["actions"] for r in rows], dtype=np.float32)
        for i in range(0, len(rows) - horizon, stride):
            r = rows[i]
            yield {
                "observation/image": np.asarray(Image.open(io.BytesIO(r["image"]["bytes"]))),
                "observation/wrist_image": np.asarray(Image.open(io.BytesIO(r["wrist_image"]["bytes"]))),
                "observation/state": np.asarray(r["state"], dtype=np.float32),
                "prompt": tasks[r["task_index"]],
            }, actions[i : i + horizon]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset_dir", default="/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")
    p.add_argument("--episodes", default="0,400,800,1200,1600")
    p.add_argument("--stride", type=int, default=40)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--extra_delta", choices=["config", "on", "off"], default="config",
                   help="override LeRobotLiberoDataConfig.extra_delta_transform to test the alternative")
    args = p.parse_args()

    import dataclasses

    from openpi.policies import policy_config
    from openpi.training import config as _config

    config = _config.get_config(args.config)
    if args.extra_delta != "config":
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, extra_delta_transform=args.extra_delta == "on"))
    policy = policy_config.create_trained_policy(config, args.checkpoint)
    errs = []
    for obs, gt in load_frames(pathlib.Path(args.dataset_dir), [int(e) for e in args.episodes.split(",")], args.stride, args.steps):
        pred = np.asarray(policy.infer(obs)["actions"])[: args.steps]
        errs.append(np.abs(pred - gt).mean(axis=0))
    errs = np.array(errs)
    print(f"{args.config} (extra_delta={args.extra_delta}): {len(errs)} frames, "
          f"MAE per dim {np.round(errs.mean(0), 4).tolist()}, mean {errs.mean():.4f}")


if __name__ == "__main__":
    main()
