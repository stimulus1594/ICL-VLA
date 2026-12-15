"""Task registry: LIBERO's benchmark order, the held-out tasks S1 S2 O1 O2, the 36 training tasks of the new rollouts and
the task instructions (GOAL.md 3.1, 3.4)."""

from __future__ import annotations

import functools
import importlib.util
import json

from vc import paths as P

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
LIBERO40 = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
HELD_IDX = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
            "O2": ("libero_object", 5)}
HELD_NAMES = tuple(HELD_IDX)


@functools.lru_cache(maxsize=1)
def task_map() -> dict[str, list[str]]:
    """LIBERO's own benchmark order (libero_suite_task_map.libero_task_map), loaded from the file without importing the
    libero package."""
    spec = importlib.util.spec_from_file_location("_libero_suite_task_map", P.LIBERO_TASK_MAP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {s: list(mod.libero_task_map[s]) for s in SUITES}


def task_name(suite: str, idx: int) -> str:
    return task_map()[suite][idx]


def task_index(suite: str, task: str) -> int:
    return task_map()[suite].index(task)


@functools.lru_cache(maxsize=1)
def held_tasks() -> dict[tuple[str, str], str]:
    """(suite, task) -> S1 / S2 / O1 / O2."""
    return {(s, task_name(s, i)): n for n, (s, i) in HELD_IDX.items()}


def held_name(suite: str, task: str) -> str | None:
    return held_tasks().get((suite, task))


def all_tasks() -> list[tuple[str, str]]:
    return [(s, t) for s in SUITES for t in task_map()[s]]


def training_tasks() -> list[tuple[str, str]]:
    """The 126 training tasks: the 130 tasks without S1 S2 O1 O2."""
    return [st for st in all_tasks() if st not in held_tasks()]


def rollout_tasks() -> list[tuple[str, str]]:
    """The 36 training tasks of LIBERO-40 (the new rollouts run on these and on the 4 held-out tasks)."""
    return [(s, t) for s in LIBERO40 for t in task_map()[s] if (s, t) not in held_tasks()]


def hdf5_path(suite: str, task: str) -> str:
    return f"{P.HDF5_ROOT}/{suite}/{task}_demo.hdf5"


@functools.lru_cache(maxsize=1)
def languages() -> dict[tuple[str, str], str]:
    """(suite, task) -> the task's own instruction: problem_info.language_instruction of its hdf5 file."""
    import h5py

    out = {}
    for suite, task in all_tasks():
        with h5py.File(hdf5_path(suite, task), "r") as h:
            out[(suite, task)] = json.loads(h["data"].attrs["problem_info"])["language_instruction"].strip()
    return out


def language(suite: str, task: str) -> str:
    return languages()[(suite, task)]


@functools.lru_cache(maxsize=1)
def language_to_task() -> dict[tuple[str, str], str]:
    """(suite, lower-cased instruction) -> task for the LIBERO-40 suites (the gxllll episodes name their task by its
    instruction; LIBERO-90 repeats instructions across scenes and has no gxllll episodes)."""
    out = {}
    for (suite, task), lang in languages().items():
        if suite not in LIBERO40:
            continue
        key = (suite, lang.lower())
        if key in out:
            raise ValueError(f"two tasks with the instruction {lang!r} in {suite}")
        out[key] = task
    return out
