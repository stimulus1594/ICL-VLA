"""Episode table for the regenerated LIBERO demos (see regenerate.py for the on-disk layout)."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib

import numpy as np


@dataclasses.dataclass(frozen=True)
class Episode:
    index: int  # global episode index (position in the table)
    task_id: int
    ep: int  # index within the task (0..num_demos-1)
    path: pathlib.Path
    prompt: str
    length: int

    def load(self, key: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.path / f"{key}.npy", mmap_mode="r" if mmap else None)


def list_episodes(data_dir: str | pathlib.Path, task_ids: list[int] | None = None, max_eps: int | None = None) -> list[Episode]:
    """All episodes under data_dir ordered by (task_id, ep); global indices follow that order."""
    data_dir = pathlib.Path(data_dir)
    episodes: list[Episode] = []
    for task_dir in sorted(data_dir.glob("task_*")):
        tid = int(task_dir.name.split("_")[1])
        if task_ids is not None and tid not in task_ids:
            continue
        ep_dirs = sorted(task_dir.glob("ep_*"))
        if max_eps is not None:
            ep_dirs = ep_dirs[:max_eps]
        for ep_dir in ep_dirs:
            meta = json.loads((ep_dir / "meta.json").read_text())
            episodes.append(
                Episode(
                    index=len(episodes),
                    task_id=tid,
                    ep=int(ep_dir.name.split("_")[1]),
                    path=ep_dir,
                    prompt=meta["prompt"],
                    length=int(meta["length"]),
                )
            )
    return episodes


@functools.lru_cache(maxsize=None)
def task_prompt(data_dir: str, task_id: int) -> str:
    return json.loads((pathlib.Path(data_dir) / f"task_{task_id:02d}" / "summary.json").read_text())["prompt"]


def action_chunk(actions: np.ndarray, step: int, horizon: int) -> np.ndarray:
    """Action chunk starting at `step`. RICL convention (get_action_chunk in RICL's data_loader.py): past the end of
    the episode, pad with zero motion and the last gripper command."""
    out = np.zeros((horizon, actions.shape[1]), dtype=np.float32)
    n = min(horizon, len(actions) - step)
    out[:n] = actions[step : step + n]
    out[n:, -1] = actions[-1, -1]
    return out
