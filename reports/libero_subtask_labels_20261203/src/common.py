"""Paths and loaders shared by the report scripts. Every number in the report is computed from these files."""

from __future__ import annotations

import collections
import functools
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent  # the report directory
FIG = HERE / "figures"
CACHE = HERE / "cache"
ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
EICL = ZW / "embodied_icl"
LABELS = EICL / "outputs/subtasks/libero_raw"
SUMMARY = EICL / "outputs/subtasks/libero_raw_summary.json"
EGO_SUMMARY = EICL / "outputs/subtasks/libero_ego/summary.json"
LABEL_LOG = EICL / "logs/libero_subtasks_full.log"
LABELER = EICL / "eicl/libero_subtasks.py"
RAW = pathlib.Path(os.environ.get("LIBERO_RAW_HDF5", "/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5"))
CAPPRO_PHASES_CHECK = ZW / "cappro/outputs/report/phases_check.json"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
SUITE_ZH = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10",
            "libero_90": "LIBERO-90"}
HZ = 20  # LIBERO demos are recorded at the 20 Hz control rate

# Colours per subtask source and per predicate family.
C_GRASP, C_PLACE, C_ART, C_IMPL = "#e0a030", "#3366aa", "#2e8b57", "#8e44ad"
C_REF, C_BAD, C_GOOD = "#bbbbbb", "#cc4444", "#2e8b57"


def h5_path(suite: str, task: str) -> pathlib.Path:
    return RAW / suite / f"{task}_demo.hdf5"


def demo_keys(demos: dict) -> list[str]:
    return sorted(demos, key=lambda k: int(k.split("_")[1]))


@functools.lru_cache(maxsize=None)
def label(suite: str, task: str) -> dict:
    return json.loads((LABELS / suite / f"{task}.json").read_text())


@functools.lru_cache(maxsize=None)
def summary() -> list[dict]:
    return json.loads(SUMMARY.read_text())


def tasks() -> list[tuple[str, str]]:
    """(suite, task) in the order of SUITES, then by task name."""
    rows = summary()
    return sorted(((r["suite"], r["task"]) for r in rows), key=lambda x: (SUITES.index(x[0]), x[1]))


def seq(demo: dict) -> tuple[str, ...]:
    return tuple(s["name"] for s in demo["subtasks"])


def kind(name: str) -> str:
    """Subtask family from its predicate-form name."""
    head = name.split()[0]
    return {"grasp": "grasp", "on": "place", "in": "place"}.get(head, "articulation")


def sequences(suite: str, task: str) -> collections.Counter:
    return collections.Counter(seq(d) for d in label(suite, task)["demos"].values())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)
