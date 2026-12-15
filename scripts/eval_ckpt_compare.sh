#!/usr/bin/env bash
# Screening comparison of Zero-WAM checkpoints on the seven unseen RoboTwin tasks.
# Same client and settings as scripts/run_icl_eval.sh (ICL_CFG=5, TARGET_TEXT_CFG=-1, SEED=0, so
# every model starts from the same seed; the expert check that skips unsolvable seeds is not fully
# reproducible, and policy sampling is not seeded, so compare models on the seeds they share).
# The GPUs take jobs from one queue; a GPU keeps its policy
# server between consecutive jobs of the same model and restarts it when the model changes.
#
#   bash scripts/eval_ckpt_compare.sh          # start in the background
#   bash scripts/eval_ckpt_compare.sh status   # success counts so far (works on any machine)
#   bash scripts/eval_ckpt_compare.sh stop     # stop (on the machine running it)
#
# MODELS: whitespace-separated label=path entries. path is either a model root (transformer/,
# vae/, text_encoder/, tokenizer/) or a training checkpoint's transformer/ directory, in which
# case vae, text encoder and tokenizer are linked from zero-wam-pretrain.
# Jobs: by default one (model, task) job of TEST_NUM episodes from seed 100000*(1+SEED).
# SEEDS_FROM=<earlier job>:<label> instead takes the seeds that label used in that job and splits
# each task into jobs of SHARD consecutive episodes (default 2). One model's episodes then spread
# over all GPUs. A job only knows its first seed and episode count: if one of its seeds fails the
# expert check this time, it rolls on into the next job's seed, so dedupe by seed when comparing.
# Results: $OUT_ROOT/<label>/stseed-<first seed of the job>/metrics/<task>/res.json. Finished
# jobs are skipped when the script is started again; an interrupted job reruns from its start.
set -uo pipefail

ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${ZW_ROOT}/scripts/$(basename "${BASH_SOURCE[0]}")"
JOB="${JOB:-ckpt_compare_run1}"
JOBS_ROOT="${ZW_ROOT}/logs/jobs"
JOB_DIR="${JOBS_ROOT}/${JOB}"
OUT_ROOT="${OUT_ROOT:-${ZW_ROOT}/outputs/ckpt_compare/${JOB}}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
TEST_NUM="${TEST_NUM:-20}"
SEED="${SEED:-0}"
SEEDS_FROM="${SEEDS_FROM:-}"
SHARD="${SHARD:-2}"
ICL_CFG="${ICL_CFG:-5}"
TARGET_TEXT_CFG="${TARGET_TEXT_CFG:--1}"
START_PORT="${START_PORT:-29556}"
MASTER_PORT="${MASTER_PORT:-29661}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1200}"
MIN_FREE_MIB="${MIN_FREE_MIB:-60000}"  # per GPU: policy server (~55 GB) + simulator (~6 GB)
PRETRAIN="${ZW_ROOT}/Zero-WAM/checkpoints/zero-wam-pretrain"
SN8="${ZW_ROOT}/outputs/train_singlenode/sn8_robotwin_20261119_0933/checkpoints"
MN3="${ZW_ROOT}/outputs/train_multinode/mn3_robotwin_t-20261119231713-z6vmp/checkpoints"
MODELS="${MODELS:-official=${ZW_ROOT}/Zero-WAM/checkpoints/zero-wam-posttrain-robotwin
  sn8_30k=${SN8}/checkpoint_step_30000/transformer sn8_40k=${SN8}/checkpoint_step_40000/transformer
  mn3_17k=${MN3}/checkpoint_step_17000/transformer mn3_28k=${MN3}/checkpoint_step_28000/transformer}"
# Longest first (hours per 20 episodes measured in ckpt_compare_run1), so long jobs do not run last.
TASKS="${TASKS:-open_microwave stack_blocks_three place_bread_basket place_empty_cup place_object_scale stamp_seal move_stapler_pad}"
ST_SEED=$((100000 * (1 + SEED)))
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

now() { date -u +%FT%TZ; }
mark() { echo "$(now) $*" | tee -a "${JOB_DIR}/status"; }
labels() { local e; for e in ${MODELS}; do echo "${e%%=*}"; done; }

model_root() {  # label -> MODEL_PATH for the policy server
  local label=$1 path="" e c root
  for e in ${MODELS}; do [[ "${e%%=*}" == "${label}" ]] && path="${e#*=}"; done
  [[ -n "${path}" ]] || return 1
  if [[ -d "${path}/transformer" ]]; then
    echo "${path}"
    return 0
  fi
  [[ -f "${path}/config.json" ]] || return 1
  root="${OUT_ROOT}/models/${label}"
  mkdir -p "${root}"
  ln -sfn "${path}" "${root}/transformer"
  for c in vae text_encoder tokenizer; do ln -sfn "${PRETRAIN}/${c}" "${root}/${c}"; done
  echo "${root}"
}

res_file() { echo "${OUT_ROOT}/$1/stseed-$3/metrics/$2/res.json"; }  # label task start
res_str() {  # label task start -> "succ/total"
  python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
print("%d/%d" % (d["succ_num"], d["total_num"]))' "$(res_file "$1" "$2" "$3")"
}
job_done() {  # label task start episodes
  local f
  f=$(res_file "$1" "$2" "$3")
  [[ -f "${f}" ]] && python3 -c 'import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["total_num"] >= int(sys.argv[2]) else 1)' "${f}" "$4"
}

write_jobs() {  # every job, longest task first: label task start_seed episodes episode_offset
  python3 - "${JOBS_ROOT}" "${SEEDS_FROM}" "${SHARD}" "${ST_SEED}" "${TEST_NUM}" "${TASKS}" \
    "$(labels | tr '\n' ' ')" <<'EOF'
import re
import sys
from pathlib import Path

jobs_root, seeds_from, shard, st_seed, test_num, tasks, labels = sys.argv[1:]
shard, st_seed, test_num = int(shard), int(st_seed), int(test_num)
ansi = re.compile(r"\x1b\[[0-9;]*m")
for task in tasks.split():
    if seeds_from:
        ref_job, ref_label = seeds_from.split(":")
        logs = sorted((Path(jobs_root) / ref_job / "jobs").glob(f"{ref_label}__{task}*.client.log"))
        seeds = sorted({int(s) for log in logs
                        for s in re.findall(r"current seed: (\d+)", ansi.sub("", log.read_text(errors="replace")))})
        if not seeds:
            sys.exit(f"no seeds for {task} from {ref_label} in {jobs_root}/{ref_job}/jobs")
        chunks = [(seeds[i], len(seeds[i:i + shard]), i) for i in range(0, len(seeds), shard)]
    else:
        chunks = [(st_seed, test_num, 0)]
    for start, n, offset in chunks:
        for label in labels.split():
            print(label, task, start, n, offset)
EOF
}

build_queue() {
  local label task start n off
  write_jobs > "${JOB_DIR}/jobs.list" || return 1
  : > "${JOB_DIR}/queue"
  while read -r label task start n off; do
    job_done "${label}" "${task}" "${start}" "${n}" || echo "${label} ${task} ${start} ${n} ${off}" >> "${JOB_DIR}/queue"
  done < "${JOB_DIR}/jobs.list"
}

next_job() {  # pop the first line of the queue
  (
    flock 9
    line=$(head -n 1 "${JOB_DIR}/queue")
    [[ -n "${line}" ]] || exit 1
    sed -i '1d' "${JOB_DIR}/queue"
    echo "${line}"
  ) 9> "${JOB_DIR}/queue.lock"
}

stop_server() {  # pid port
  local pattern="wan_va_server --config-name robotwin --port $2 " i
  kill -TERM -- "-$1" 2>/dev/null || kill -TERM "$1" 2>/dev/null
  for i in $(seq 60); do
    pgrep -f -- "${pattern}" >/dev/null || break
    sleep 1
  done
  pkill -KILL -f -- "${pattern}" 2>/dev/null
  wait "$1" 2>/dev/null
  return 0
}

start_server() {  # slot gpu label; sets SERVER_PID and SERVER_LABEL
  local slot=$1 gpu=$2 label=$3 root deadline
  local port=$((START_PORT + slot)) mport=$((MASTER_PORT + slot))
  local slog="${JOB_DIR}/jobs/${label}.gpu${gpu}.server.log"
  root=$(model_root "${label}") || return 1
  echo "===== $(now) start ${label} on GPU ${gpu} (${root})" >> "${slog}"
  CUDA_VISIBLE_DEVICES="${gpu}" MODEL_PATH="${root}" PORT="${port}" MASTER_PORT="${mport}" \
  SAVE_ROOT="${OUT_ROOT}/${label}/visualization" ICL_CFG="${ICL_CFG}" TARGET_TEXT_CFG="${TARGET_TEXT_CFG}" \
  ZW_INDUCTOR_DIR="/tmp/zero_wam_torchinductor/gpu_${gpu}" \
    setsid bash -c 'source "$1/env.sh" zero-wam >/dev/null
      export TORCHINDUCTOR_CACHE_DIR="${ZW_INDUCTOR_DIR}"  # per GPU, as in launch_server_multigpus.sh
      cd "$1/Zero-WAM" && exec bash evaluation/robotwin/launch_server.sh' _ "${ZW_ROOT}" \
    >> "${slog}" 2>&1 < /dev/null &
  SERVER_PID=$!
  SERVER_LABEL=""
  deadline=$((SECONDS + SERVER_START_TIMEOUT))
  until curl --noproxy '*' --fail --silent --max-time 2 "http://127.0.0.1:${port}/healthz" >/dev/null; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null || (( SECONDS > deadline )); then
      stop_server "${SERVER_PID}" "${port}"
      SERVER_PID=""
      return 1
    fi
    sleep 5
  done
  SERVER_LABEL="${label}"
}

run_job() {  # slot gpu label task start episodes offset
  local slot=$1 gpu=$2 label=$3 task=$4 start=$5 n=$6 off=$7
  local port=$((START_PORT + slot)) name="$3__$4__$5"
  local clog="${JOB_DIR}/jobs/${name}.client.log" save="${OUT_ROOT}/${label}" rc
  mkdir -p "${JOB_DIR}/jobs" "${save}"
  mark "${name} START on GPU ${gpu} (${n} episodes from seed ${start})"
  if [[ -z "${SERVER_PID}" || "${SERVER_LABEL}" != "${label}" ]] || ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    [[ -n "${SERVER_PID}" ]] && stop_server "${SERVER_PID}" "${port}"
    SERVER_PID=""
    if ! start_server "${slot}" "${gpu}" "${label}"; then
      mark "${name} FAIL: policy server for ${label} not healthy, see ${JOB_DIR}/jobs/${label}.gpu${gpu}.server.log"
      return 1
    fi
  fi
  rm -rf "${save}/stseed-${start}/metrics/${task}"
  # Same arguments as evaluation/robotwin/launch_client.sh, plus the first seed and episode index.
  # 30 minutes per episode is far above the longest step limit (1500 steps at ~0.9 s/step).
  CUDA_VISIBLE_DEVICES="${gpu}" timeout $((n * 1800 + 1800)) bash -c 'source "$1/env.sh" robotwin >/dev/null
    export LD_LIBRARY_PATH="/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$1/Zero-WAM:${ROBOTWIN_ROOT}:${PYTHONPATH:-}" PYTHONWARNINGS=ignore::UserWarning
    cd "${ROBOTWIN_ROOT}"
    exec python -m evaluation.robotwin.eval_policy_client_openpi \
      --config "${ROBOTWIN_ROOT}/policy/ACT/deploy_policy.yml" --port "$2" --save_root "$3" \
      --video_guidance_scale "$4" --action_guidance_scale 1 --icl_guidance_scale "$5" \
      --icl_human_video_map "$1/Zero-WAM/evaluation/robotwin/robotwin_icl_human_videos.py" \
      --icl_latent_root "$1/Zero-WAM/data/HumanGen/human_latents/robotwin" \
      --icl_seed "$6" --start_seed "$7" --episode_offset "$8" --test_num "$9" \
      --overrides --task_name "${10}" --task_config demo_clean --train_config_name 0 \
      --model_name 0 --ckpt_setting 0 --seed "$6" --policy_name ACT' \
    _ "${ZW_ROOT}" "${port}" "${save}" "${TARGET_TEXT_CFG}" "${ICL_CFG}" "${SEED}" \
      "${start}" "${off}" "${n}" "${task}" > "${clog}" 2>&1 < /dev/null
  rc=$?
  if (( rc == 0 )) && job_done "${label}" "${task}" "${start}" "${n}"; then
    mark "${name} OK $(res_str "${label}" "${task}" "${start}")"
  else
    mark "${name} FAIL rc=${rc}, see ${clog}"
  fi
}

worker() {  # slot gpu
  SERVER_PID=""
  SERVER_LABEL=""
  WORKER_PORT=$((START_PORT + $1))
  trap '[[ -n "${SERVER_PID}" ]] && stop_server "${SERVER_PID}" "${WORKER_PORT}"; exit 143' TERM INT
  local job label task start n off
  while job=$(next_job); do
    read -r label task start n off <<< "${job}"
    run_job "$1" "$2" "${label}" "${task}" "${start}" "${n}" "${off}"
  done
  [[ -n "${SERVER_PID}" ]] && stop_server "${SERVER_PID}" "${WORKER_PORT}"
  SERVER_PID=""
}

preflight() {
  local idx free bad=0 label slot
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv || return 1
  for idx in ${GPUS//,/ }; do
    free=$(nvidia-smi -i "${idx}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc '0-9')
    if [[ -z "${free}" ]] || (( free < MIN_FREE_MIB )); then
      echo "GPU ${idx}: ${free:-?} MiB free, need ${MIN_FREE_MIB}. Is another job using it?"
      bad=1
    fi
  done
  for label in $(labels); do
    echo "model ${label}: $(model_root "${label}" || echo MISSING)"
    model_root "${label}" >/dev/null || bad=1
  done
  for slot in $(seq 0 $(( $(tr ',' '\n' <<< "${GPUS}" | wc -l) - 1 ))); do
    if (echo > "/dev/tcp/127.0.0.1/$((START_PORT + slot))") 2>/dev/null; then
      echo "port $((START_PORT + slot)) is already in use"
      bad=1
    fi
  done
  return "${bad}"
}

JOB_FINAL=failed  # written to the runner file when the job exits
run_all() {
  echo "$(hostname) $$ running $(now)" > "${JOB_DIR}/runner"
  trap 'echo "$(hostname) $$ ${JOB_FINAL} $(now)" > "${JOB_DIR}/runner"' EXIT
  trap 'JOB_FINAL=stopped; mark "job STOPPED"; exit 143' TERM INT
  local plan="${TEST_NUM} episodes per task from seed ${ST_SEED}"
  [[ -n "${SEEDS_FROM}" ]] && plan="seeds of ${SEEDS_FROM}, ${SHARD} episodes per job"
  mark "job START on $(hostname) (${MLP_TASK_ID:-no task id}), GPUs ${GPUS}, ${plan}"
  preflight || { mark "job FAIL: preflight, see ${JOB_DIR}/job.log"; exit 1; }
  build_queue || { mark "job FAIL: could not build the job list, see ${JOB_DIR}/job.log"; exit 1; }
  mark "queue: $(wc -l < "${JOB_DIR}/queue") of $(wc -l < "${JOB_DIR}/jobs.list") jobs left ($(labels | tr '\n' ' '))"
  local gpus=() pids=() i
  IFS=',' read -r -a gpus <<< "${GPUS}"
  for i in "${!gpus[@]}"; do
    worker "${i}" "${gpus[$i]}" &
    pids+=("$!")
    sleep 20  # stagger the 22 GB checkpoint loads
  done
  wait "${pids[@]}"
  JOB_FINAL=finished
  mark "job DONE"
  show_status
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
  echo "progress: JOB=${JOB} bash ${SELF} status"
}

show_status() {
  echo "job ${JOB} (${JOB_DIR})"
  [[ -f "${JOB_DIR}/runner" ]] && echo "runner: $(cat "${JOB_DIR}/runner")"
  python3 - "${OUT_ROOT}" "${JOB_DIR}" "${TASKS}" "$(labels | tr '\n' ' ')" "${ST_SEED}" "${TEST_NUM}" <<'EOF'
import json
import sys
from pathlib import Path

root, job_dir, tasks, labels, st_seed, test_num = sys.argv[1:]
root, job_dir, tasks, labels = Path(root), Path(job_dir), tasks.split(), labels.split()
# Released Zero-WAM results (README table: mean of 3 seeds x 100 episodes).
paper = {"place_object_scale": 24.67, "stamp_seal": 47.00, "open_microwave": 59.00,
         "move_stapler_pad": 69.14, "place_bread_basket": 35.00, "place_empty_cup": 84.87,
         "stack_blocks_three": 9.00}
jobs = {}  # (label, task) -> [(start, episodes)]
if (job_dir / "jobs.list").is_file():
    for line in (job_dir / "jobs.list").read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            jobs.setdefault((p[0], p[1]), []).append((p[2], int(p[3])))
else:
    jobs = {(label, task): [(st_seed, int(test_num))] for label in labels for task in tasks}
runner = (job_dir / "runner").read_text().split() if (job_dir / "runner").is_file() else []
running_now = len(runner) > 2 and runner[2] == "running"
state = {}
if (job_dir / "status").is_file():
    for line in (job_dir / "status").read_text().splitlines():
        p = line.split()
        if len(p) >= 3 and "__" in p[1]:
            state[p[1]] = p[2]
done = {}
print(f"{'task':20s} {'paper%':>7s} " + " ".join(f"{label:>9s}" for label in labels))
for task in tasks:
    cells = []
    for label in labels:
        succ = total = 0
        complete, run, bad = True, False, False
        for start, n in jobs.get((label, task), []):
            f = root / label / f"stseed-{start}" / "metrics" / task / "res.json"
            if f.is_file():
                d = json.loads(f.read_text())
                succ, total = succ + int(d["succ_num"]), total + int(d["total_num"])
                complete &= int(d["total_num"]) >= n
            else:
                complete = False
            s = state.get(f"{label}__{task}__{start}", state.get(f"{label}__{task}"))
            run |= s == "START" and running_now
            bad |= s in ("FAIL", "FAIL:") or (s == "START" and not running_now)
        if complete and total:
            done[label, task] = succ / total
            cell = f"{succ}/{total}"
        elif total or run or bad:
            cell = f"{succ}/{total}" + ("*" if run else "") + ("!" if bad else "") + ("" if run or bad else "+")
        else:
            cell = "-"
        cells.append(f"{cell:>9s}")
    print(f"{task:20s} {paper.get(task, float('nan')):7.2f} " + " ".join(cells))
common = [t for t in tasks if all((label, t) in done for label in labels)]
if common:
    ref = sum(paper.get(t, 0.0) for t in common) / len(common)
    means = [100 * sum(done[label, t] for t in common) / len(common) for label in labels]
    print(f"{'mean, ' + str(len(common)) + ' common tasks':20s} {ref:7.2f} "
          + " ".join(f"{m:8.1f}%" for m in means))
print("* running   + more jobs queued   ! a job failed or was stopped   - not started")
EOF
  if [[ -f "${JOB_DIR}/status" ]]; then tail -n 6 "${JOB_DIR}/status"; fi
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
  sleep 15
  pkill -TERM -f -- "${OUT_ROOT}/" 2>/dev/null || true
  sleep 5
  echo "processes left: $(pgrep -fc -- "${OUT_ROOT}/" || true)"
}

case "${1:-start}" in
  start) start_job ;;
  run) mkdir -p "${JOB_DIR}"; run_all ;;
  status) show_status ;;
  stop) stop_job ;;
  *) echo "usage: bash ${SELF} [start|status|stop]" >&2; exit 2 ;;
esac
