#!/usr/bin/env bash
# DPT probe jobs for a second 8-GPU machine that mounts the same vePFS
# (written for task t-20261118145657-2fbdd). On that machine:
#
#   bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh          # start in the background
#   bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh status   # progress (works on any machine)
#   bash /high_perf_store3/users/fuhu/zero-wam/scripts/dpt_probe_jobs.sh stop     # stop everything (on the machine running it)
#
# Stages run in order. Each logs to logs/jobs/$JOB/<stage>.log; finished stages are
# skipped when the script is started again, and the probe resumes per attempt.
#   preflight      GPUs free, files present, both conda envs see CUDA, SAPIEN renders
#   mock           multi-attempt pipeline with the CPU mock policy (adjust_bottle, 1 scene x 2 attempts)
#   mock_convert   the expert episode recorded by `mock` -> Zero-WAM training format
#   probe          Zero-WAM posttrain on PROBE_TASKS, 10 scenes x 4 attempts each, one task per GPU
#   probe_convert  the probe's expert episodes -> training format, one task per GPU
# preflight and mock must pass before the probe starts; the convert stages only report.
set -uo pipefail

ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${ZW_ROOT}/scripts/$(basename "${BASH_SOURCE[0]}")"
JOB="${JOB:-dpt_probe_run1}"
JOB_DIR="${ZW_ROOT}/logs/jobs/${JOB}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
FIRST_GPU="${GPUS%%,*}"
# Training tasks only (the 7 unseen evaluation tasks stay untouched). Slowest first:
# blocks_ranking_rgb has a 1200-step limit, the 800-step tasks next, then 500/400.
PROBE_TASKS="${PROBE_TASKS:-blocks_ranking_rgb stack_blocks_two handover_block place_shoe place_a2b_left move_can_pot beat_block_hammer place_phone_stand}"
ATTEMPTS="${ATTEMPTS:-4}"
NUM_SCENES="${NUM_SCENES:-10}"
START_SEED="${START_SEED:-50000}"  # evaluation seeds start at 100000
MODEL_PATH="${MODEL_PATH:-${ZW_ROOT}/Zero-WAM/checkpoints/zero-wam-posttrain-robotwin}"
PROBE_ROOT="${PROBE_ROOT:-${ZW_ROOT}/outputs/dpt_probe/run1}"
EXPERT_ROOT="${EXPERT_ROOT:-${PROBE_ROOT}_expert_lerobot}"
MOCK_ROOT="${MOCK_ROOT:-${ZW_ROOT}/outputs/dpt_mock_test/${JOB}}"
MIN_FREE_MIB="${MIN_FREE_MIB:-80000}"  # per GPU; the policy server needs about 40-50 GB
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

now() { date -u +%FT%TZ; }
mark() { echo "$(now) $*" | tee -a "${JOB_DIR}/status"; }

stage() {  # name function
  local name=$1 fn=$2 rc
  if [[ -f "${JOB_DIR}/${name}.ok" ]]; then
    mark "${name} SKIP (finished earlier)"
    return 0
  fi
  mark "${name} START"
  echo "===== $(now) ${name} on $(hostname)" >> "${JOB_DIR}/${name}.log"
  "${fn}" >> "${JOB_DIR}/${name}.log" 2>&1
  rc=$?
  if (( rc == 0 )); then
    touch "${JOB_DIR}/${name}.ok"
    mark "${name} OK"
  else
    mark "${name} FAIL rc=${rc}, see ${JOB_DIR}/${name}.log"
  fi
  return "${rc}"
}

do_preflight() {
  echo "host $(hostname), task ${MLP_TASK_ID:-?}"
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.free,utilization.gpu --format=csv || return 1
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
  local idx free bad=0 path
  for idx in ${GPUS//,/ }; do
    free=$(nvidia-smi -i "${idx}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc '0-9')
    if [[ -z "${free}" ]] || (( free < MIN_FREE_MIB )); then
      echo "GPU ${idx}: ${free:-?} MiB free, need ${MIN_FREE_MIB}. Is another job using it?"
      bad=1
    fi
  done
  (( bad == 0 )) || return 1
  for path in "${ZW_ROOT}/conda_envs/zero-wam/bin/python" "${ZW_ROOT}/conda_envs/robotwin/bin/python" \
              "${MODEL_PATH}/transformer" "${MODEL_PATH}/vae" "${MODEL_PATH}/text_encoder" "${MODEL_PATH}/tokenizer" \
              "${ZW_ROOT}/Zero-WAM/data/HumanGen/icl_configs/ICL_config_robotwin.json" \
              "${ZW_ROOT}/Zero-WAM/data/HumanGen/human_latents/robotwin" \
              "${ZW_ROOT}/RoboTwin/assets/embodiments" "${ZW_ROOT}/RoboTwin/assets/objects"; do
    [[ -e "${path}" ]] || { echo "missing: ${path}"; return 1; }
  done
  ( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null
    cd "${ZW_ROOT}/Zero-WAM"
    CUDA_VISIBLE_DEVICES="${FIRST_GPU}" python -c "
import torch, flash_attn
x = torch.ones(1024, 1024, device='cuda', dtype=torch.bfloat16)
print('zero-wam env: torch', torch.__version__, 'flash_attn', flash_attn.__version__,
      torch.cuda.get_device_name(0), float((x @ x).mean()))
" ) || return 1
  ( source "${ZW_ROOT}/env.sh" robotwin >/dev/null
    cd "${ZW_ROOT}/RoboTwin"
    export LD_LIBRARY_PATH="/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}"
    CUDA_VISIBLE_DEVICES="${FIRST_GPU}" python -c "
import torch, sapien, mplib, curobo
assert torch.cuda.is_available()
print('robotwin env: torch', torch.__version__, 'sapien', sapien.__version__)
" || exit 1
    out="$(CUDA_VISIBLE_DEVICES="${FIRST_GPU}" python "${ZW_ROOT}/Zero-WAM/evaluation/robotwin/test_render.py" 2>&1)"
    echo "${out}" | tail -n 3
    grep -q "Render Well" <<< "${out}" ) || return 1
  echo "preflight OK"
}

do_mock() {
  MOCK=1 GPUS="${FIRST_GPU}" TASKS=adjust_bottle ATTEMPTS=2 NUM_SCENES=1 START_SEED="${START_SEED}" \
    START_PORT=29600 RECORD_EXPERT=1 SAVE_ROOT="${MOCK_ROOT}" \
    bash "${ZW_ROOT}/scripts/run_multi_attempt.sh" || return 1
  ( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null
    python - "${MOCK_ROOT}/adjust_bottle" <<'EOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
metas = sorted(root.glob("seed_*/attempt_*/meta.json"))
experts = sorted(root.glob("seed_*/expert/data/episode*.hdf5"))
for path in metas:
    meta = json.loads(path.read_text())
    print(path.parent.relative_to(root), "success", meta.get("success"), "steps", meta.get("env_steps"),
          "files", sorted(p.name for p in path.parent.iterdir()))
print("expert episodes:", [str(p.relative_to(root)) for p in experts])
assert len(metas) == 2, f"expected 2 attempts, found {len(metas)}"
assert len(experts) == 1, f"expected 1 expert episode, found {len(experts)}"
EOF
  )
}

convert_on_gpu() {  # gpu out_dir episodes...
  local gpu=$1 out=$2
  shift 2
  ( source "${ZW_ROOT}/env.sh" zero-wam >/dev/null
    cd "${ZW_ROOT}/Zero-WAM"
    CUDA_VISIBLE_DEVICES="${gpu}" python script/convert_robotwin_expert.py convert \
      --episodes "$@" --out-dir "${out}" --device cuda )
}

do_mock_convert() {
  local eps=()
  mapfile -t eps < <(ls "${MOCK_ROOT}"/adjust_bottle/seed_*/expert/data/episode*.hdf5 2>/dev/null | sort)
  (( ${#eps[@]} )) || { echo "no expert episode from the mock stage"; return 1; }
  convert_on_gpu "${FIRST_GPU}" "${MOCK_ROOT}/lerobot/adjust_bottle-dpt_mock" "${eps[@]}"
}

do_probe() {
  echo "probe: ${PROBE_TASKS}; ${NUM_SCENES} scenes x ${ATTEMPTS} attempts from seed ${START_SEED}; model ${MODEL_PATH}"
  MOCK=0 GPUS="${GPUS}" TASKS="${PROBE_TASKS}" ATTEMPTS="${ATTEMPTS}" NUM_SCENES="${NUM_SCENES}" \
    START_SEED="${START_SEED}" MODEL_PATH="${MODEL_PATH}" SAVE_ROOT="${PROBE_ROOT}" \
    START_PORT=29700 RECORD_EXPERT=1 STOP_ON_SUCCESS=0 \
    bash "${ZW_ROOT}/scripts/run_multi_attempt.sh"
}

do_probe_convert() {
  local gpus=() eps=() pids=() names=() task i=0 status=0
  IFS=',' read -r -a gpus <<< "${GPUS}"
  for task in ${PROBE_TASKS}; do
    mapfile -t eps < <(ls "${PROBE_ROOT}/${task}"/seed_*/expert/data/episode*.hdf5 2>/dev/null | sort)
    if (( ${#eps[@]} == 0 )); then
      echo "${task}: no expert episodes"
      status=1
      continue
    fi
    echo "${task}: ${#eps[@]} expert episodes -> ${EXPERT_ROOT}/${task}-dpt_probe_expert"
    convert_on_gpu "${gpus[$((i % ${#gpus[@]}))]}" "${EXPERT_ROOT}/${task}-dpt_probe_expert" "${eps[@]}" \
      > "${JOB_DIR}/probe_convert_${task}.log" 2>&1 &
    pids+=("$!")
    names+=("${task}")
    i=$((i + 1))
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "${names[$i]}: failed, see ${JOB_DIR}/probe_convert_${names[$i]}.log"; status=1; }
  done
  return "${status}"
}

JOB_FINAL=failed  # written to the runner file when the job exits
run_all() {
  echo "$(hostname) $$ running $(now)" > "${JOB_DIR}/runner"
  trap 'echo "$(hostname) $$ ${JOB_FINAL} $(now)" > "${JOB_DIR}/runner"' EXIT
  trap 'JOB_FINAL=stopped; mark "job STOPPED"; exit 143' TERM INT
  mark "job START on $(hostname) (${MLP_TASK_ID:-no task id}), GPUs ${GPUS}"
  stage preflight do_preflight || exit 1
  stage mock do_mock || exit 1
  stage mock_convert do_mock_convert
  stage probe do_probe
  stage probe_convert do_probe_convert
  JOB_FINAL=finished
  mark "job DONE. probe outputs: ${PROBE_ROOT} (summary.json), experts: ${EXPERT_ROOT}"
}

start_job() {
  local host="" pid="" state=""
  mkdir -p "${JOB_DIR}"
  if [[ -f "${JOB_DIR}/runner" ]]; then
    read -r host pid state _ < "${JOB_DIR}/runner"
    if [[ "${state}" == running ]]; then
      if [[ "${host}" == "$(hostname)" ]] && kill -0 "${pid}" 2>/dev/null; then
        echo "already running here (pid ${pid}). Progress: bash ${SELF} status"
        exit 1
      elif [[ "${host}" != "$(hostname)" && "${FORCE:-0}" != 1 ]]; then
        echo "the runner file says the job is running on ${host} (pid ${pid}); stop it there or set FORCE=1"
        exit 1
      fi
    fi
  fi
  setsid nohup bash "${SELF}" run >> "${JOB_DIR}/job.log" 2>&1 < /dev/null &
  sleep 2
  echo "started in the background on $(hostname); you can close this terminal."
  echo "log:      ${JOB_DIR}/job.log"
  echo "progress: bash ${SELF} status"
}

show_status() {
  local task done_n succ_n
  echo "job ${JOB} (${JOB_DIR})"
  [[ -f "${JOB_DIR}/runner" ]] && echo "runner: $(cat "${JOB_DIR}/runner")"
  [[ -f "${JOB_DIR}/status" ]] && tail -n 12 "${JOB_DIR}/status"
  echo "probe attempts (${PROBE_ROOT}):"
  for task in ${PROBE_TASKS}; do
    done_n=$(find "${PROBE_ROOT}/${task}" -path '*/attempt_*/meta.json' 2>/dev/null | wc -l)
    succ_n=$(grep -l '"success": true' "${PROBE_ROOT}/${task}"/seed_*/attempt_*/meta.json 2>/dev/null | wc -l)
    printf "  %-22s %3d/%d done, %d succeeded\n" "${task}" "${done_n}" $((ATTEMPTS * NUM_SCENES)) "${succ_n}"
  done
}

stop_job() {
  local host="" pid="" state=""
  read -r host pid state _ < "${JOB_DIR}/runner" 2>/dev/null || { echo "no runner file in ${JOB_DIR}"; return 1; }
  if [[ "${host}" != "$(hostname)" ]]; then
    echo "the job runs on ${host}; run stop there"
    return 1
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}"
    echo "sent SIGTERM to the job (process group ${pid})"
  else
    echo "runner pid ${pid} is not running (state: ${state})"
  fi
  sleep 10
  pkill -TERM -f -- "${PROBE_ROOT}|${MOCK_ROOT}" 2>/dev/null || true
  echo "processes left: $(pgrep -fc -- "${PROBE_ROOT}|${MOCK_ROOT}" || true)"
}

case "${1:-start}" in
  start) start_job ;;
  run) mkdir -p "${JOB_DIR}"; run_all ;;
  status) show_status ;;
  stop) stop_job ;;
  *) echo "usage: bash ${SELF} [start|status|stop]" >&2; exit 2 ;;
esac
