#!/usr/bin/env bash
# Short RoboTwin-only post-training run from zero-wam-pretrain (README "Robotwin-only
# Post-training"), to check data loading, FSDP, forward/backward and checkpoint saving.
#
# Usage: NGPU=8 STEPS=10 SAVE_INTERVAL=10 bash scripts/smoke_train.sh [extra wan_va.train args]
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ZW_ROOT}/env.sh" zero-wam
cd "${PROJECT_ROOT}"

STEPS="${STEPS:-10}"
SAVE_INTERVAL="${SAVE_INTERVAL:-${STEPS}}"
TS="$(date +%Y%m%d_%H%M%S)"
export MODEL_PATH="${MODEL_PATH:-${ZW_PRETRAIN}}"
export ZERO_WAM_SAVE_ROOT="${ZERO_WAM_SAVE_ROOT:-${ZW_ROOT}/outputs/smoke_train/${TS}}"
export NGPU="${NGPU:-8}"
export DATASETS="${DATASETS:-robotwin:1.0}"
mkdir -p "${ZERO_WAM_SAVE_ROOT}" "${ZW_ROOT}/logs"

bash script/train.sh --init-worker 1 --num-steps "${STEPS}" \
  --save-interval "${SAVE_INTERVAL}" "$@" 2>&1 | tee "${ZW_ROOT}/logs/smoke_train_${TS}.log"
