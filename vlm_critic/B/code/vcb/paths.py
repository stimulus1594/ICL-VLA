"""Roots of vlm_critic/B and of the files of A that B reads (GOAL.md 2, 5)."""

from __future__ import annotations

ZW = "/high_perf_store3/users/fuhu/zero-wam"
VC = f"{ZW}/vlm_critic"
VA = f"{VC}/A"
VB = f"{VC}/B"
REPORT = f"{VC}/report"

VC_CODE = f"{VB}/vc_code"                      # clone of A's code (vc package), used unchanged
MODELS = f"{VB}/models"
BASE_MODEL = f"{MODELS}/Qwen3-VL-8B-Instruct"
DATA = f"{VB}/data"
TRAIN_QUERIES = f"{DATA}/train_queries"
OUTPUTS = f"{VB}/outputs"
CHECKPOINTS = f"{OUTPUTS}/checkpoints"
PREDICTIONS = f"{OUTPUTS}/predictions"
METRICS = f"{OUTPUTS}/metrics"
LOGS = f"{VB}/logs"

# A's files
VA_QUERIES = f"{VA}/data/queries"
VA_PREDICTIONS = f"{VA}/outputs/predictions"
VA_METRICS = f"{VA}/outputs/metrics"
DONE_STAGE1 = f"{VA}/DONE_STAGE1.json"
DONE_DATA = f"{VA}/DONE_DATA.json"
DONE_A = f"{VA}/DONE_A.json"
