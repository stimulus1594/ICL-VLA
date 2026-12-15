"""Test-time demonstration libraries (GOAL.md 3.1, 5). numpy / json only.

  train : every training task's library episodes (36 tasks x positions 0-9 = 360 episodes); the library of the
          training-task cells and of the held-out L0 cells;
  L0    : the same as train (the held-out task has no demonstration in the library);
  L1    : train + the held-out task's first episode (position 0);
  L_all : train + all of the held-out task's episodes.
A library is the set of micro-demos (data/microdemos.json) of its episodes.
"""

from __future__ import annotations

import json

from iv.consts import DATA, HELD_OUT_TASKS

CONDITIONS = ("train", "L0", "L1", "L_all")


def _splits() -> dict:
    return json.load(open(DATA / "splits.json"))


def train_library_episodes(splits: dict | None = None) -> list[int]:
    sp = splits or _splits()
    return sorted(ep for t in sp["tasks"].values() if t["role"] == "train" for ep in t["library"])


def library_episodes(condition: str, task_index: int | None = None, splits: dict | None = None) -> list[int]:
    sp = splits or _splits()
    eps = train_library_episodes(sp)
    if condition in ("train", "L0"):
        return eps
    if condition not in ("L1", "L_all"):
        raise ValueError(condition)
    if task_index not in HELD_OUT_TASKS:
        raise ValueError(f"{condition} is only defined for the held-out tasks, not task {task_index}")
    return sorted(eps + list(sp["tasks"][str(task_index)][condition]))


def library_demo_ids(condition: str, task_index: int | None = None, demos: list[dict] | None = None,
                     splits: dict | None = None) -> list[int]:
    eps = set(library_episodes(condition, task_index, splits))
    demos = demos if demos is not None else json.load(open(DATA / "microdemos.json"))
    return [d["id"] for d in demos if d["episode_index"] in eps]
