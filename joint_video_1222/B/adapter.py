"""B data adapter: RGB-only supports plus robot query targets.

The manifest's task IDs and strings are metadata only.  The arrays returned by
``video`` and ``target`` contain no instruction, task ID, filename or source
label.  Held-out tasks are represented in a separate evaluation map and are
never loaded into the training rows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

SCHEMA = "JV-1222-B-pairs-v1"
VIDEO_SHAPE = (16, 224, 224, 3)


def _idx(n, k=16):
    return np.round(np.linspace(0, n - 1, k)).astype(np.int64)


def _action_chunk(actions, step, horizon):
    out = np.zeros((horizon, actions.shape[1]), dtype=np.float32)
    n = max(0, min(horizon, len(actions) - step))
    if n:
        out[:n] = actions[step:step + n]
        mask = np.zeros(horizon, dtype=bool); mask[:n] = True
    else:
        mask = np.zeros(horizon, dtype=bool)
    return out[:, :7], mask


class Dataset:
    def __init__(self, zw_root, manifest_path):
        self.zw = Path(zw_root).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.all_rows = [json.loads(x) for x in self.manifest_path.read_text().splitlines() if x.strip()]
        self.rows = [x for x in self.all_rows if x.get("split") == "train"]
        self.by_pair = {x["pair_key"]: x for x in self.all_rows}
        self.by_target = {x["target_key"]: x for x in self.all_rows}
        self._video_cache = {}
        self._target_cache = {}

    def _human_path(self, key):
        _, suite, demo = key.split("/", 2)
        task, name = suite.rsplit("/", 1) if "/" in suite else (suite, demo)
        # key is human/<suite>/task number/demo; the builder uses
        # human/libero_object/00/demo_00, so recover the corresponding npz.
        parts = key.split("/")
        suite_name, tid, demo_name = parts[1], parts[2], parts[3]
        return self.zw / "video_icl/data/ego_frames" / suite_name / f"task{int(tid):02d}" / f"{demo_name}.npz"

    def _robot_path(self, key):
        parts = key.split("/")
        assert parts[0] == "robot" and len(parts) == 3
        cf_task, ep = int(parts[1]), parts[2]
        return self.zw / "contextflow_pi05/data/libero4" / f"task_{cf_task:03d}" / ep

    def video(self, key):
        """Return only RGB [16,224,224,3] uint8 pixels."""
        if key in self._video_cache:
            return self._video_cache[key].copy()
        if key.startswith("human/"):
            with np.load(self._human_path(key)) as z:
                x = np.asarray(z["frames16"], dtype=np.uint8)
        elif key.startswith("robot/"):
            x = np.load(self._robot_path(key) / "top_image.npy", mmap_mode="r")
            x = np.asarray(x[_idx(len(x))], dtype=np.uint8)
        else:
            raise KeyError(key)
        if x.shape != VIDEO_SHAPE:
            raise ValueError(f"{key}: {x.shape}, expected {VIDEO_SHAPE}")
        x = np.ascontiguousarray(x)
        self._video_cache[key] = x
        return x.copy()

    def target(self, key, step, horizon):
        """Return current robot observation and a finite, masked expert chunk."""
        if not key.startswith("robot/"):
            raise KeyError("targets are robot query trajectories")
        p = self._robot_path(key)
        top = np.load(p / "top_image.npy", mmap_mode="r")
        wrist = np.load(p / "wrist_image.npy", mmap_mode="r")
        state = np.load(p / "state.npy", mmap_mode="r")
        actions = np.load(p / "actions.npy", mmap_mode="r")
        step = int(step); horizon = int(horizon)
        if not (0 <= step < len(state)):
            raise IndexError((key, step, len(state)))
        chunk, mask = _action_chunk(np.asarray(actions), step, horizon)
        return {"top": np.asarray(top[step], dtype=np.uint8).copy(),
                "wrist": np.asarray(wrist[step], dtype=np.uint8).copy(),
                "state": np.asarray(state[step], dtype=np.float32).copy(),
                "actions": chunk, "step_mask": mask}

    def support(self, suite, task_id, rank, source):
        """Return RGB for isolated evaluation support, without exposing metadata."""
        # task_id accepts suite_task_id or converted 100+task_index.
        sm = json.loads((self.zw / "contextflow_pi05/data/libero4/suite_map.json").read_text())
        row = next(x for x in sm if x["suite"] == suite and (x["suite_task_id"] == int(task_id)
                                                               or x["cf_task_id"] == int(task_id)))
        if source == "human":
            key = f"human/{suite}/{row['suite_task_id']:02d}/demo_{int(rank):02d}"
        elif source == "robot":
            key = f"robot/{row['cf_task_id']}/ep_{int(rank):02d}"
        else:
            raise ValueError(source)
        return self.video(key)


def open_dataset(zw_root, manifest_path):
    return Dataset(zw_root, manifest_path)


def smoke(zw_root, manifest_path):
    d = open_dataset(zw_root, manifest_path)
    assert d.rows, "no train rows"
    row = d.rows[0]
    assert d.video(row["human_key"]).shape == VIDEO_SHAPE
    assert d.video(row["robot_key"]).shape == VIDEO_SHAPE
    x = d.target(row["target_key"], 0, 8)
    assert x["top"].shape == (224, 224, 3) and x["state"].shape == (8,)
    assert x["actions"].shape == (8, 7) and x["step_mask"].shape == (8,)
    return {"rows": len(d.rows), "all_rows": len(d.all_rows), "pair_key": row["pair_key"],
            "human_sha": row["human_sha256"], "rgb_shape": list(d.video(row["human_key"]).shape)}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("manifest", type=Path); p.add_argument("--zw-root", default=os.environ.get("ZW_ROOT", "."))
    a = p.parse_args(); print(json.dumps(smoke(a.zw_root, a.manifest), indent=2))
