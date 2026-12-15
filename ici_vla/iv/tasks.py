"""LIBERO suite / task id <-> LeRobot task_index (data/task_map.json, built from the LIBERO benchmark under $SH by
matching the task language with the LeRobot tasks.jsonl; all 40 match one to one)."""

from __future__ import annotations

import functools
import json

from iv.consts import DATA


@functools.lru_cache(maxsize=1)
def task_map() -> list[dict]:
    return json.load(open(DATA / "task_map.json"))


def suite_of(task_index: int) -> str:
    return next(t["suite"] for t in task_map() if t["task_index"] == task_index)


def task_index_of(suite: str, task_id: int) -> int:
    return next(t["task_index"] for t in task_map() if t["suite"] == suite and t["task_id"] == task_id)


def libero_of(task_index: int) -> tuple[str, int]:
    t = next(t for t in task_map() if t["task_index"] == task_index)
    return t["suite"], t["task_id"]
