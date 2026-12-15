"""Roots of the read-only sources and of vlm_critic/A (GOAL.md 2). Override the data root with VC_DATA."""

from __future__ import annotations

import os

ZW = "/high_perf_store3/users/fuhu/zero-wam"
VC = f"{ZW}/vlm_critic"
VA = f"{VC}/A"
SHARED = "/high_perf_store3/users/fuhu/shared"

# read-only sources
HDF5_ROOT = f"{SHARED}/datasets/libero_original_hdf5"
SUBTASK_ROOT = f"{ZW}/embodied_icl/outputs/subtasks/libero_raw"
JD = "/high_perf_store3/evad-autolabeling/junjie_data"
GX_ROOT = f"{JD}/gxllll/libero_failure"
MH_ROOT = f"{JD}/Minhao-VWM-metrics/libero-branch-rollouts/c2_branches"
LIBERO_TASK_MAP = f"{SHARED}/libero/LIBERO/libero/libero/benchmark/libero_suite_task_map.py"
PB_EVAL = f"{ZW}/pi0_check/B/outputs/eval"          # pi0_check B cells (GOAL.md 1.3)
RL_B0H = f"{ZW}/relayout/outputs/eval/b0h/none"      # b0 step 29999 true on the held-out tasks
CR = f"{ZW}/critic"                                  # critic v1 results (outputs/eval, outputs/features/bank)

# vlm_critic/A
DATA = os.environ.get("VC_DATA", f"{VA}/data")
ROLLOUTS = f"{DATA}/rollouts"
EPISODES = f"{DATA}/episodes.jsonl"
QUERIES = f"{DATA}/queries"
FRAMES = f"{DATA}/frames"
OUTPUTS = f"{VA}/outputs"
PREDICTIONS = f"{OUTPUTS}/predictions"
METRICS = f"{OUTPUTS}/metrics"
