#!/usr/bin/env bash
# Run every test in the Zero-WAM repository.
#   1. tests/ (68 unit tests, two of them need a GPU for flex attention) in the zero-wam env.
#   2. evaluation/robotwin/test_render.py (SAPIEN/Vulkan render check) in the robotwin env.
#      pytest also collects this file from the repo root, but it imports sapien, which
#      only exists in the robotwin env, so it is run there as a script.
# Usage: GPU=0 bash scripts/run_tests.sh [extra pytest args]
set -uo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU="${GPU:-0}"
status=0

echo "=== [1/2] pytest tests/ (zero-wam env, GPU ${GPU})"
(
  source "${ZW_ROOT}/env.sh" zero-wam
  unset MODEL_PATH  # test_training_alignment checks the default training model path
  cd "${PROJECT_ROOT}"
  CUDA_VISIBLE_DEVICES="${GPU}" python -m pytest -q tests "$@"
) || status=1

echo "=== [2/2] evaluation/robotwin/test_render.py (robotwin env, GPU ${GPU})"
(
  source "${ZW_ROOT}/env.sh" robotwin
  cd "${ROBOTWIN_ROOT}"
  out="$(CUDA_VISIBLE_DEVICES="${GPU}" python "${PROJECT_ROOT}/evaluation/robotwin/test_render.py" 2>&1)"
  echo "${out}" | tail -1
  grep -q "Render Well" <<<"${out}"
) || status=1

if (( status == 0 )); then echo "ALL TESTS PASSED"; else echo "SOME TESTS FAILED" >&2; fi
exit "${status}"
