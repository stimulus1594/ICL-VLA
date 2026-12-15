"""Paths and fixed choices of ici_vla (GOAL.md sections 1.3, 3, 4). No heavy imports: used by client and server."""

from __future__ import annotations

import os
import pathlib

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
IV = pathlib.Path(os.environ.get("IV", str(ZW / "ici_vla")))
SH = pathlib.Path("/high_perf_store3/evad-autolabeling/fuhu/shared")  # read only; the old shared dir is never used
# LeRobot LIBERO data, read only (GOAL.md path notation, changed 12-08 07:15; the former
# ~/.cache/huggingface/lerobot/physical-intelligence/libero is a symlink into the old shared directory)
LR = pathlib.Path("/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")
CF_SPLITS = ZW / "contextflow_pi05" / "data" / "splits.json"  # read only: B0's text_train_task_indices

DATA = IV / "data"
MODELS = IV / "models"
OUTPUTS = IV / "outputs"

# held-out tasks (GOAL.md 1.3): LeRobot task_index -> key, LIBERO suite and task id
HELD_OUT = {25: ("O1", "libero_object", 7), 28: ("O2", "libero_object", 5),
            35: ("S1", "libero_spatial", 3), 36: ("S2", "libero_spatial", 8)}
HELD_OUT_TASKS = tuple(sorted(HELD_OUT))  # (25, 28, 35, 36)
# the 4 gate tasks of the VLA-0 pipeline check (GOAL.md 4.4); all are training tasks
GATE_TASKS = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9),
              "TO2": ("libero_object", 4)}
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# micro-demonstrations and action text (GOAL.md 3.2, 4.2)
K = 25            # actions per micro-demo / per query
ACT_DIM = 7
STATE_DIM = 8
NUM_BINS = 1000   # every value is an integer 0..1000 (VLA-0's num_bins_actions)
IMG = 224         # model image size (resize_with_pad of the 256 LeRobot / LIBERO frames)
NUM_DEMOS = 3     # retrieved micro-demos in the prompt (R2, R3)

# split of each training task's episodes by position after sorting by episode_index (GOAL.md 3.1)
SPLIT_POS = {"library": range(0, 10), "retriever": range(10, 15), "val": range(15, 17)}  # the rest: policy
SPLITS = ("library", "retriever", "val", "policy")
