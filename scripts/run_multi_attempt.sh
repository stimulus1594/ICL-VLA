#!/usr/bin/env bash
# Repeated attempts on the same RoboTwin scenes with the Zero-WAM policy
# (probe / data generation for the DPT-style study). One policy server and one
# client per GPU; tasks are spread over the GPUs round-robin and run in sequence
# on each GPU. Finished attempts are skipped, so rerunning resumes.
#
#   GPUS=0,1,2,3,4 TASKS="place_a2b_left stack_blocks_two place_shoe move_can_pot blocks_ranking_rgb" \
#   ATTEMPTS=4 NUM_SCENES=10 MODEL_PATH=$ZW_POSTTRAIN SAVE_ROOT=outputs/dpt_probe/run1 \
#   bash scripts/run_multi_attempt.sh
#
#   MOCK=1 ...   CPU mock policy instead of the model (pipeline test; the simulator still uses the GPU)
#
# Other knobs: START_SEED (50000), RECORD_EXPERT (1), STOP_ON_SUCCESS (0), ICL_CFG (5),
# TARGET_TEXT_CFG (-1), START_PORT (29700), POLICY_LABEL, TASK_CONFIG (demo_clean).
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${ZW_ROOT}/Zero-WAM"
ROBOTWIN_ROOT="${ZW_ROOT}/RoboTwin"

: "${TASKS:?set TASKS to a space-separated list of RoboTwin task names}"
IFS=',' read -r -a GPU_LIST <<< "${GPUS:-0}"
read -r -a TASK_LIST <<< "${TASKS}"
ATTEMPTS="${ATTEMPTS:-4}"
NUM_SCENES="${NUM_SCENES:-10}"
START_SEED="${START_SEED:-50000}"
RECORD_EXPERT="${RECORD_EXPERT:-1}"
STOP_ON_SUCCESS="${STOP_ON_SUCCESS:-0}"
ICL_CFG="${ICL_CFG:-5}"
TARGET_TEXT_CFG="${TARGET_TEXT_CFG:--1}"
START_PORT="${START_PORT:-29700}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
MOCK="${MOCK:-0}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/zero-wam-posttrain-robotwin}"
POLICY_LABEL="${POLICY_LABEL:-$([[ "${MOCK}" == 1 ]] && echo mock || echo "${MODEL_PATH}")}"
SAVE_ROOT="${SAVE_ROOT:-${ZW_ROOT}/outputs/multi_attempt/$(date +%Y%m%d_%H%M%S)}"
[[ "${SAVE_ROOT}" = /* ]] || SAVE_ROOT="${ZW_ROOT}/${SAVE_ROOT}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1200}"
LOG_DIR="${SAVE_ROOT}/logs"
mkdir -p "${LOG_DIR}"

SERVER_PID_DIR="${LOG_DIR}/server_pids"
mkdir -p "${SERVER_PID_DIR}"
cleanup() {
  local f
  for f in "${SERVER_PID_DIR}"/*; do
    [[ -e "${f}" ]] && kill "$(cat "${f}")" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

wait_healthy() {  # port pid log
  local deadline=$((SECONDS + SERVER_START_TIMEOUT))
  until curl --noproxy '*' --fail --silent --max-time 2 "http://127.0.0.1:$1/healthz" >/dev/null; do
    kill -0 "$2" 2>/dev/null || { echo "policy server on port $1 exited; see $3" >&2; return 1; }
    (( SECONDS < deadline )) || { echo "policy server on port $1 not healthy; see $3" >&2; return 1; }
    sleep 5
  done
}

run_gpu() {  # slot gpu task...
  local slot=$1 gpu=$2; shift 2
  local port=$((START_PORT + slot)) master_port=$((START_PORT + 100 + slot))
  local server_log="${LOG_DIR}/server_gpu${gpu}.log"
  if [[ "${MOCK}" == 1 ]]; then
    ( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null; cd "${PROJECT_ROOT}"
      exec python -m evaluation.robotwin.mock_policy_server --port "${port}" ) > "${server_log}" 2>&1 &
  else
    ( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null; cd "${PROJECT_ROOT}"
      export CUDA_VISIBLE_DEVICES="${gpu}" MODEL_PATH PORT="${port}" MASTER_PORT="${master_port}"
      export SAVE_ROOT="${SAVE_ROOT}/visualization"
      exec bash evaluation/robotwin/launch_server.sh ) > "${server_log}" 2>&1 &
  fi
  local pid=$!
  echo "${pid}" > "${SERVER_PID_DIR}/${slot}"
  trap 'kill '"${pid}"' 2>/dev/null || true' EXIT
  wait_healthy "${port}" "${pid}" "${server_log}" || return 1
  local status=0 task
  for task in "$@"; do
    echo "[gpu ${gpu}] ${task}: ${ATTEMPTS} attempts x ${NUM_SCENES} scenes from seed ${START_SEED}"
    ( source "${ZW_ROOT}/env.sh" robotwin >/dev/null
      export CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${PROJECT_ROOT}:${ROBOTWIN_ROOT}:${PYTHONPATH:-}"
      export LD_LIBRARY_PATH="/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}" PYTHONWARNINGS=ignore::UserWarning
      cd "${ROBOTWIN_ROOT}"
      args=(--config "${ROBOTWIN_ROOT}/policy/ACT/deploy_policy.yml" --task_name "${task}"
            --task_config "${TASK_CONFIG}" --port "${port}" --save_root "${SAVE_ROOT}"
            --attempts "${ATTEMPTS}" --num_scenes "${NUM_SCENES}" --start_seed "${START_SEED}"
            --record_expert "${RECORD_EXPERT}" --policy_label "${POLICY_LABEL}"
            --icl_guidance_scale "${ICL_CFG}" --video_guidance_scale "${TARGET_TEXT_CFG}")
      [[ "${STOP_ON_SUCCESS}" == 1 ]] && args+=(--stop_on_success)
      exec python -m evaluation.robotwin.eval_multi_attempt "${args[@]}"
    ) > "${LOG_DIR}/client_${task}.log" 2>&1 || { status=$?; echo "[gpu ${gpu}] ${task} failed; see ${LOG_DIR}/client_${task}.log" >&2; }
  done
  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  rm -f "${SERVER_PID_DIR}/${slot}"
  return "${status}"
}

declare -A ASSIGNED
for i in "${!TASK_LIST[@]}"; do
  slot=$((i % ${#GPU_LIST[@]}))
  ASSIGNED[$slot]="${ASSIGNED[$slot]:-} ${TASK_LIST[$i]}"
done
WORKERS=()
for slot in "${!ASSIGNED[@]}"; do
  # shellcheck disable=SC2086
  ( run_gpu "${slot}" "${GPU_LIST[$slot]}" ${ASSIGNED[$slot]} ) &
  WORKERS+=("$!")
done
status=0
for pid in "${WORKERS[@]}"; do wait "${pid}" || status=1; done

( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null; cd "${PROJECT_ROOT}"
  python -m evaluation.robotwin.attempt_record "${SAVE_ROOT}" --json "${SAVE_ROOT}/summary.json" ) || status=1
echo "outputs: ${SAVE_ROOT} (logs in ${LOG_DIR})"
exit "${status}"
