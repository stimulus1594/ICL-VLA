"""Paths and fixed choices of pi05_stage_retrieval (GOAL.md sections 2, 3, 5). No heavy imports."""

from __future__ import annotations

import os
import pathlib

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
PSR = pathlib.Path(os.environ.get("PSR_ROOT", str(ZW / "pi05_stage_retrieval")))
CF = ZW / "contextflow_pi05"                       # read only
IV = ZW / "ici_vla"                                # read only
SH = pathlib.Path("/high_perf_store3/evad-autolabeling/fuhu/shared")   # read only; the old shared dir is never used
DATA = CF / "data" / "libero4"                     # converted LeRobot episodes (224x224 frames), read only
CF_SPLITS = CF / "data" / "splits.json"
SUITE_MAP = DATA / "suite_map.json"
LEROBOT = SH / "datasets" / "libero_lerobot"       # meta/ only (episode lengths, task names)
RAW = SH / "datasets" / "libero_original_hdf5"
MANIFEST = SH / "datasets" / "libero_official_episode_manifest.jsonl"
LABELS = ZW / "embodied_icl" / "outputs" / "subtasks" / "libero_raw"   # old offline labels: cross-check only
BASE = SH / "models" / "pi05_base" / "params"
ENC = IV / "outputs" / "retriever" / "round_1"     # frozen RD-Encoder
ENC_STATS = IV / "data" / "stats.json"

PSR_DATA = PSR / "data"
OUT = PSR / "outputs"

# held-out tasks (GOAL.md 3.1): LeRobot task_index -> key, suite, suite task id
HELD_OUT = {25: ("O1", "libero_object", 7), 28: ("O2", "libero_object", 5),
            35: ("S1", "libero_spatial", 3), 36: ("S2", "libero_spatial", 8)}
HELD_KEYS = {v[0]: k for k, v in HELD_OUT.items()}
L1_EPISODES = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821}   # GOAL.md 5.2 (checked against the splits)
# training-task spot checks (GOAL.md 9.1) and the closed-loop val tasks (8.3) are derived in episodes.py
TRAIN_CHECK = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9),
               "TO2": ("libero_object", 4)}
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# split of each training task's episodes by position after sorting by LeRobot episode_index (GOAL.md 3.1)
SPLIT_POS = {"library": range(0, 10), "retrieval_probe": range(10, 15), "val": range(15, 17)}  # the rest: policy
SPLITS = ("library", "retrieval_probe", "val", "policy")
REF_COUNTS = {"library": (360, 61645), "retrieval_probe": (180, None), "val": (72, None), "policy": (904, 146036),
              "held_out": (177, None)}

# micro-demonstrations (GOAL.md 5.1)
STRIDE = 5          # an entry every 5 frames inside each stage interval
SEG_LEN = 25        # actions per micro-demo
NUM_SEGS = 3        # retrieved micro-demos per query
ACT_DIM = 7
STATE_DIM = 8

STAGE_TYPES = ("GRASP", "PLACE", "OPEN", "CLOSE", "TURN_ON", "TURN_OFF", "DONE")
STAGE_ID = {s: i for i, s in enumerate(STAGE_TYPES)}
