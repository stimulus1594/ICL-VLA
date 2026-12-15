#!/usr/bin/env bash
# End-to-end RoboTwin evaluation on one GPU: Zero-WAM policy server (zero-wam env)
# + RoboTwin simulator client (robotwin env), using the released post-trained checkpoint.
#
# Usage: GPU=0 bash scripts/smoke_eval.sh [task=place_empty_cup] [test_num=1]
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${1:-place_empty_cup}"
TEST_NUM="${2:-1}"
GPU="${GPU:-0}"
PORT="${PORT:-29056}"
MASTER_PORT="${MASTER_PORT:-29061}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1200}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="${SAVE_ROOT:-${ZW_ROOT}/outputs/smoke_eval/${TASK}_${TS}}"
LOG_DIR="${ZW_ROOT}/logs"
mkdir -p "${OUT}" "${LOG_DIR}"
SERVER_LOG="${LOG_DIR}/smoke_eval_server_${TS}.log"
CLIENT_LOG="${LOG_DIR}/smoke_eval_client_${TS}.log"

(
  source "${ZW_ROOT}/env.sh" zero-wam
  cd "${PROJECT_ROOT}"
  export CUDA_VISIBLE_DEVICES="${GPU}" MODEL_PATH="${ZW_POSTTRAIN}" PORT MASTER_PORT
  export SAVE_ROOT="${OUT}/visualization"
  exec bash evaluation/robotwin/launch_server.sh
) > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "server log: ${SERVER_LOG}"
deadline=$((SECONDS + SERVER_START_TIMEOUT))
until curl --noproxy '*' --fail --silent --max-time 2 "http://127.0.0.1:${PORT}/healthz" >/dev/null; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "server exited before becoming healthy; see ${SERVER_LOG}" >&2
    exit 1
  fi
  if (( SECONDS > deadline )); then
    echo "server not healthy after ${SERVER_START_TIMEOUT}s; see ${SERVER_LOG}" >&2
    exit 1
  fi
  sleep 5
done
echo "server healthy on port ${PORT}; running ${TEST_NUM} episode(s) of ${TASK}"

status=0
(
  source "${ZW_ROOT}/env.sh" robotwin
  cd "${PROJECT_ROOT}"
  export CUDA_VISIBLE_DEVICES="${GPU}" PORT TEST_NUM SEED="${SEED:-0}"
  export ICL_CFG="${ICL_CFG:-5}" TARGET_TEXT_CFG="${TARGET_TEXT_CFG:--1}"
  bash evaluation/robotwin/launch_client.sh "${OUT}" "${TASK}"
) 2>&1 | tee "${CLIENT_LOG}" || status=$?
echo "client exit status: ${status}; client log: ${CLIENT_LOG}; outputs: ${OUT}"
exit "${status}"
