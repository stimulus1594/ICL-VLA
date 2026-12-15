#!/usr/bin/env bash
# Eight-GPU RoboTwin unseen-task evaluation (same protocol as
# Zero-WAM/evaluation/robotwin/run_icl_eval.sh), with the policy servers in the
# zero-wam env and the simulator clients in the robotwin env. The upstream script
# starts both from one shell, so it needs a single env that has both stacks.
#
# Usage:
#   MODEL_PATH=$ZW_POSTTRAIN ICL_CFG=5 TARGET_TEXT_CFG=-1 SEED=0 TEST_NUM=100 \
#   SAVE_ROOT=/path/to/eval_results bash scripts/run_icl_eval.sh
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${ZW_ROOT}/Zero-WAM"

export MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/zero-wam-posttrain-robotwin}"
export START_PORT="${START_PORT:-29556}"
export TARGET_TEXT_CFG="${TARGET_TEXT_CFG:--1}" ICL_CFG="${ICL_CFG:-5}"
export SEED="${SEED:-0}" TEST_NUM="${TEST_NUM:-100}"
SAVE_ROOT="${SAVE_ROOT:-${ZW_ROOT}/outputs/robotwin_eval/$(date +%Y%m%d_%H%M%S)}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1200}"
export LOG_ROOT="${LOG_ROOT:-${SAVE_ROOT}/logs}"
mkdir -p "${SAVE_ROOT}" "${LOG_ROOT}"

(
  source "${ZW_ROOT}/env.sh" zero-wam
  cd "${PROJECT_ROOT}"
  export SAVE_ROOT="${SAVE_ROOT}/visualization"
  exec bash evaluation/robotwin/launch_server_multigpus.sh
) > "${LOG_ROOT}/server_launcher.log" 2>&1 &
SERVER_LAUNCHER_PID=$!
cleanup() {
  kill "${SERVER_LAUNCHER_PID}" 2>/dev/null || true
  wait "${SERVER_LAUNCHER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

deadline=$((SECONDS + SERVER_START_TIMEOUT))
for i in {0..7}; do
  until curl --noproxy '*' --fail --silent --max-time 2 \
      "http://127.0.0.1:$((START_PORT + i))/healthz" >/dev/null; do
    if ! kill -0 "${SERVER_LAUNCHER_PID}" 2>/dev/null; then
      echo "server launcher exited early; see ${LOG_ROOT}" >&2
      exit 1
    fi
    if (( SECONDS > deadline )); then
      echo "servers not healthy after ${SERVER_START_TIMEOUT}s; see ${LOG_ROOT}" >&2
      exit 1
    fi
    sleep 5
  done
done
echo "All eight policy servers are ready (ports ${START_PORT}-$((START_PORT + 7)))."

(
  source "${ZW_ROOT}/env.sh" robotwin
  cd "${PROJECT_ROOT}"
  bash evaluation/robotwin/launch_client_multigpus.sh "${SAVE_ROOT}"
)
echo "Per-task success rates: ${SAVE_ROOT}/stseed-*/metrics/<task>/res.json"
