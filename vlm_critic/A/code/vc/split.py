"""Roles of every episode (vlm_critic/GOAL.md 3.1). The hdf5 / minhao / gxllll rules are those of the critic
(critic/lib/crit/data.py split_of and is_val), so critic numbers can be compared directly.

  role          hdf5, minhao                gxllll                 new rollouts            use
  train         demos 0-39 of training      training tasks,        training tasks,         gradient steps
                tasks                       rank % 5 in {2, 3, 4}  init states 0-39
  val           demos 40-44                 rank % 5 == 1          init states 40-44       thresholds, model choice
  test_seen     demos 45-49                 rank % 5 == 0          init states 45-49       seen tasks
  test_unseen   S1 S2 O1 O2: everything     same                   same                    unseen tasks

gxllll failures have no demo or init-state number; rank = position among the task's episodes in episode_index order.
Nothing of S1 S2 O1 O2 is ever 'train' or 'val'.
"""

from __future__ import annotations

from vc import tasks as T

ROLES = ("train", "val", "test_seen", "test_unseen")
TEST_ROLES = ("test_seen", "test_unseen")


def role_of(source: str, suite: str, task: str, *, demo: int | None = None, gx_rank: int | None = None,
            init_state: int | None = None) -> str:
    if T.held_name(suite, task) is not None:
        return "test_unseen"
    if source in ("hdf5", "minhao"):
        n = demo
    elif source == "rollout":
        n = init_state
    elif source == "gxllll":
        if gx_rank is None:
            raise ValueError("gxllll episodes need gx_rank")
        return {0: "test_seen", 1: "val"}.get(gx_rank % 5, "train")
    else:
        raise ValueError(f"unknown source {source!r}")
    if n is None or not 0 <= n < 50:
        raise ValueError(f"{source} episode needs a demo / init-state number in 0-49, got {n}")
    return "train" if n < 40 else "val" if n < 45 else "test_seen"
