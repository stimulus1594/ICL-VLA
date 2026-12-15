"""Read-only access to the embodied_icl subtask labels of the raw LIBERO demos and the LeRobot <-> raw-demo manifest
(cappro GOAL.md 3.3 / 5.3).

  $ZW/embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json   per raw demo: T, subtasks [{name,start,end,source}],
                                                                     events, grasps, success
  $SH/datasets/libero_official_episode_manifest.jsonl                LeRobot episode_index -> hdf5_file, demo_key
  libero4 episode meta.json "src"                                     .../episode_<NNNNNN>.parquet (LeRobot episode_index)
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import re

ZW_ROOT = os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")
LABEL_ROOT = pathlib.Path(ZW_ROOT) / "embodied_icl" / "outputs" / "subtasks"
MANIFEST = pathlib.Path(SHARED_ROOT) / "datasets" / "libero_official_episode_manifest.jsonl"


@functools.lru_cache(maxsize=None)
def manifest() -> dict[int, dict]:
    return {r["episode_index"]: r for r in (json.loads(line) for line in open(MANIFEST))}


@functools.lru_cache(maxsize=None)
def summary() -> dict[tuple[str, str], dict]:
    return {(r["suite"], r["task"]): r for r in json.load(open(LABEL_ROOT / "libero_raw_summary.json"))}


def lerobot_episode_index(src: str) -> int:
    m = re.search(r"episode_(\d+)\.parquet$", src)
    assert m, src
    return int(m.group(1))


def label_task_name(hdf5_file: str) -> str:
    assert hdf5_file.endswith("_demo.hdf5"), hdf5_file
    return hdf5_file[: -len("_demo.hdf5")]


@functools.lru_cache(maxsize=None)
def label_file(suite: str, task: str) -> dict | None:
    p = LABEL_ROOT / "libero_raw" / suite / f"{task}.json"
    return json.loads(p.read_text()) if p.exists() else None


def demo_labels(lerobot_episode: int) -> tuple[dict, dict | None]:
    """(manifest record, labels of its raw demo or None)."""
    rec = manifest()[lerobot_episode]
    labels = label_file(rec["suite"], label_task_name(rec["hdf5_file"]))
    demo = None if labels is None else labels["demos"].get(rec["demo_key"])
    return rec, demo
