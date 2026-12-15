"""Read-only access to the converted episodes' frames, states and actions (CF data/libero4), by LeRobot episode."""

from __future__ import annotations

import functools

import numpy as np

from psr import episodes as E


@functools.lru_cache(maxsize=None)
def _row(le: int) -> dict:
    return E.by_lerobot()[le]


@functools.lru_cache(maxsize=4096)
def arr(le: int, key: str) -> np.ndarray:
    """key: top_image / wrist_image (memory-mapped) or state / actions (loaded)."""
    mm = key in ("top_image", "wrist_image")
    return np.load(f"{_row(le)['dir']}/{key}.npy", mmap_mode="r" if mm else None)


def frame(le: int, f: int) -> dict:
    return {"top": np.asarray(arr(le, "top_image")[f]), "wrist": np.asarray(arr(le, "wrist_image")[f]),
            "state": np.asarray(arr(le, "state")[f])}
