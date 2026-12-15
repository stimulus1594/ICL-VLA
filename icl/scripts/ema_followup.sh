#!/usr/bin/env bash
# Round 6, after scripts/ema_jobs.sh (pi0.5-ICL v3 + EMA):
#   wait        wait until scripts/ema_jobs.sh has finished (its final probe result exists and it no longer runs)
#   raw         export the raw (non-EMA) weights of that run's final checkpoint (openpi_icl.raw_params) and evaluate
#               them like the EMA weights (kNN with and without the instruction, offline probe): the same training
#               run with and without the averaging
#   ricl_train  RICL-pi0-FAST + EMA 0.999 (config pi0_fast_libero_ricl_ema), 10k steps, data parallel on the 8 GPUs
#               like the RICL run1, under the vePFS training lock
#   ricl_eval   task buffer with interpolation (RICL's setting) and shared buffer without interpolation
#               (arXiv:2610.05492's) for the EMA weights; task buffer with interpolation for the raw weights
#   ricl_probe  offline context probe of the EMA weights (kNN / random / other-task context, interpolation off)
#   report      python -m libero_icl.report
# Finished work is skipped, so the script can be restarted (STAGES selects the stages).
#
#   setsid nohup bash icl/scripts/ema_followup.sh >> icl/logs/ema_followup_$(hostname).log 2>&1 < /dev/null &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ICL_ROOT/scripts/train_lock.sh"
STAGES="${STAGES:-wait raw ricl_train ricl_eval ricl_probe report}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
CONFIG=pi05_libero_ricl_mix_ac_pd_ema
RUN=pi05_ricl_mix_ac_pd_ema
CKPT="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1/9999"
RAW="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1_raw/9999"
RICL_CONFIG=pi0_fast_libero_ricl_ema
RICL_DIR="$ICL_ROOT/outputs/checkpoints/$RICL_CONFIG/run1"
RICL_CKPT="$RICL_DIR/9999"
RICL_RAW="$ICL_ROOT/outputs/checkpoints/$RICL_CONFIG/run1_raw/9999"
RICL_LOCK="$ICL_ROOT/outputs/checkpoints/${RICL_CONFIG}_run1.lock"
RICL_MEM="${RICL_MEM:-0.9}"
PROBE="$ICL_ROOT/outputs/offline_eval/probe"
E="$ICL_ROOT/outputs/eval"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

eval_job() {  # NAME CODE MEM_FRACTION args... (as in v3_jobs.sh)
  local name=$1 code=$2 mem=$3; shift 3
  local out="$E/$name" logs="$ICL_ROOT/logs/eval/$name/$(hostname)"
  mkdir -p "$out" "$logs"
  (
    source "$ICL_ROOT/env.sh" "$code"
    for i in "${!GPUS[@]}"; do
      g=${GPUS[$i]}
      CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=$mem OMP_NUM_THREADS=8 \
        python -m libero_icl.eval_libero "$@" --task_ids "$TASKS" --exclude "$EXCLUDE" --num_trials "$TRIALS" \
        --out_dir "$out" --shard "$i/${#GPUS[@]}" > "$logs/shard_$i.log" 2>&1 &
    done
    wait
  ) > "$logs/job.log" 2>&1 &
  PIDS+=($!)
  log "eval $name started (pid $!)"
}

probe_job() {  # NAME GPU CODE args... : one offline_eval process in the background
  local name=$1 gpu=$2 code=$3; shift 3
  [ -f "$PROBE/$name.json" ] && return 0
  (
    source "$ICL_ROOT/env.sh" "$code"
    CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
      python -m libero_icl.offline_eval "$@" --task_ids "$TASKS" --exclude "$EXCLUDE" --out "$PROBE/$name.json"
  ) > "$ICL_ROOT/logs/probe/$name.log" 2>&1 &
  PIDS+=($!)
}

export_raw() {  # SRC DST CODE
  [ -d "$2/params" ] && return 0
  ( source "$ICL_ROOT/env.sh" "$3"; JAX_PLATFORMS=cpu python -m openpi_icl.raw_params "$1" "$2" )
}

summary() {
  ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.summarize "$@" | grep -v "^ *[0-9]" )
}

print_probes() {
  for f in "$@"; do
    [ -f "$f" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:44s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
  done
}

mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
for stage in $STAGES; do
  log "stage $stage START"
  PIDS=()
  case $stage in
    wait)
      until [ -f "$PROBE/${RUN}_knn.json" ] && ! pgrep -f "scripts/ema_jobs.sh" > /dev/null; do sleep 300; done
      ;;
    raw)
      export_raw "$CKPT" "$RAW" openpi || { log "raw export of $CKPT failed"; exit 1; }
      P=(--policy pi05_icl --config "$CONFIG" --checkpoint "$RAW")
      [ "$(ls "$E/${RUN}_raw_run1_task"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] || eval_job ${RUN}_raw_run1_task openpi 0.12 "${P[@]}" --buffer task
      [ "$(ls "$E/${RUN}_raw_run1_task_noprompt"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] || \
        eval_job ${RUN}_raw_run1_task_noprompt openpi 0.12 "${P[@]}" --buffer task --no_prompt 1
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      summary "$E/pi05_libero" "$E/pi05_ricl_mix_ac_pd_run1_task" "$E/${RUN}_run1_task" "$E/${RUN}_raw_run1_task" \
        "$E/pi05_ricl_mix_ac_pd_run1_task_noprompt" "$E/${RUN}_run1_task_noprompt" "$E/${RUN}_raw_run1_task_noprompt"
      PIDS=(); n=0
      for spec in "knn 0" "random 0" "other_task 0" "knn 1" "random 1" "other_task 1"; do
        set -- $spec
        name=${RUN}_raw_$1; [ "$2" = 1 ] && name=${name}_noprompt
        probe_job "$name" "${GPUS[$n]}" openpi "${P[@]}" --context "$1" --no_prompt "$2"; n=$((n + 1))
      done
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      print_probes "$PROBE"/${RUN}_raw_*.json
      ;;
    ricl_train)
      run_locked_training "$RICL_CONFIG/run1" "$RICL_LOCK" "$RICL_CKPT/params" \
        bash -c "source '$ICL_ROOT/env.sh' ricl; cd '$ICL_ROOT/ricl_openpi'; mkdir -p '$ICL_ROOT/logs/train'; \
                 extra=''; [ -d '$RICL_DIR' ] && extra='--resume'; \
                 XLA_PYTHON_CLIENT_MEM_FRACTION=$RICL_MEM python scripts/train_pi0_fast_ricl.py $RICL_CONFIG \
                   --exp-name=run1 \$extra >> '$ICL_ROOT/logs/train/ricl_ema_run1.log' 2>&1"
      [ -d "$RICL_CKPT/params" ] || { log "no final checkpoint $RICL_CKPT, stopping"; exit 1; }
      ;;
    ricl_eval)
      export_raw "$RICL_CKPT" "$RICL_RAW" ricl || { log "raw export of $RICL_CKPT failed"; exit 1; }
      R=(--policy ricl --config "$RICL_CONFIG")
      [ "$(ls "$E/ricl_ema_run1_task"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] || \
        eval_job ricl_ema_run1_task ricl 0.2 "${R[@]}" --checkpoint "$RICL_CKPT" --buffer task
      [ "$(ls "$E/ricl_ema_run1_shared"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] || \
        eval_job ricl_ema_run1_shared ricl 0.2 "${R[@]}" --checkpoint "$RICL_CKPT" --buffer shared --interp off
      [ "$(ls "$E/ricl_ema_raw_run1_task"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] || \
        eval_job ricl_ema_raw_run1_task ricl 0.2 "${R[@]}" --checkpoint "$RICL_RAW" --buffer task
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      summary "$E/pi0_fast_libero" "$E/ricl_run1_task" "$E/ricl_ema_run1_task" "$E/ricl_ema_raw_run1_task" \
        "$E/ricl_run1_shared" "$E/ricl_ema_run1_shared"
      ;;
    ricl_probe)
      R=(--policy ricl --config "$RICL_CONFIG" --checkpoint "$RICL_CKPT" --interp off)
      probe_job ricl_ema_knn 0 ricl "${R[@]}" --context knn
      probe_job ricl_ema_random 1 ricl "${R[@]}" --context random
      probe_job ricl_ema_other_task 2 ricl "${R[@]}" --context other_task
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      print_probes "$PROBE"/ricl_*.json
      ;;
    report)
      ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
