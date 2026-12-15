#!/usr/bin/env bash
# Round 4: does pi0.5-RICL use its context, and does giving the action expert the retrieved actions (v2) help?
#   train_bg    start pi0.5-ICL v2 training (pi05_libero_ricl_mix_ac, openpi_icl/config.py) in the background: same data
#               and recipe as pi05_libero_ricl_mix, FSDP over the 8 GPUs so that it fits next to the evaluations that
#               are still running (same global batch 16)
#   wait_evals  wait until no libero_icl.eval_libero process runs on this machine (scripts/final_evals.sh, phase B)
#   probe       offline action MAE on the 49 held-out tasks under kNN / random / other-task context
#               (libero_icl.offline_eval) for pi0.5-RICL-mix and RICL-pi0-FAST, the no-context baselines and kNN copying
#   knncopy     closed-loop kNN action copying (no model), task buffer
#   wait_train  wait for the v2 training to finish
#   eval        v2 with the task buffer (kNN) and with random retrieval from it
#   report      python -m libero_icl.report
# Finished work is skipped, so the script can be restarted.
#
#   nohup bash icl/scripts/v2_jobs.sh > icl/logs/v2_jobs_$(hostname).log 2>&1 &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGES="${STAGES:-train_bg wait_evals probe knncopy wait_train eval report}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
V2_CONFIG=pi05_libero_ricl_mix_ac
V2_DIR="$ICL_ROOT/outputs/checkpoints/$V2_CONFIG/run1"
V2_CKPT="$V2_DIR/9999"
V2_LOG="$ICL_ROOT/logs/train/${V2_CONFIG}_run1.log"
V1_CKPT="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix/run1/9999"
RICL_CKPT="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/9999"
PI0FAST="$ICL_ROOT/checkpoints/pi0_fast_libero"
PI05_BASE=/high_perf_store3/evad-autolabeling/fuhu/shared/models/pi05_libero
TRAIN_MEM="${TRAIN_MEM:-0.42}"   # JAX memory fraction of the training processes (evaluations hold ~50 GB per GPU)
PROBE="$ICL_ROOT/outputs/offline_eval/probe"
TRAIN_PID_FILE="$ICL_ROOT/logs/train/${V2_CONFIG}_run1.pid"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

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

eval_job() {  # NAME CODE MEM_FRACTION args... (as in pipeline.sh)
  local name=$1 code=$2 mem=$3; shift 3
  local out="$ICL_ROOT/outputs/eval/$name" logs="$ICL_ROOT/logs/eval/$name/$(hostname)"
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
  LAST_PID=$!
  log "eval $name started (pid $LAST_PID)"
}

for stage in $STAGES; do
  log "stage $stage START"
  case $stage in
    train_bg)
      if [ -d "$V2_CKPT/params" ]; then
        log "v2 final checkpoint exists, skipping training"
      else
        extra=""; [ -d "$V2_DIR" ] && extra="--resume"
        mkdir -p "$ICL_ROOT/logs/train"
        (
          source "$ICL_ROOT/env.sh" openpi
          XLA_PYTHON_CLIENT_MEM_FRACTION=$TRAIN_MEM exec python -m openpi_icl.train --config "$V2_CONFIG" --exp_name run1 \
            --fsdp_devices 8 $extra
        ) >> "$V2_LOG" 2>&1 &
        echo $! > "$TRAIN_PID_FILE"
        log "v2 training started (pid $(cat "$TRAIN_PID_FILE"), log $V2_LOG)"
      fi
      ;;
    wait_evals)
      while pgrep -f "libero_icl.eval_libero" > /dev/null; do sleep 60; done
      ;;
    probe)
      mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
      PIDS=()
      P05=(--policy pi05_icl --config pi05_libero_ricl_mix --checkpoint "$V1_CKPT")
      RICL=(--policy ricl --checkpoint "$RICL_CKPT" --interp off)
      probe_job pi05_libero 0 openpi --policy openpi --config pi05_libero --checkpoint "$PI05_BASE"
      probe_job pi05_ricl_mix_knn 1 openpi "${P05[@]}" --context knn
      probe_job pi05_ricl_mix_random 2 openpi "${P05[@]}" --context random
      probe_job pi05_ricl_mix_other_task 3 openpi "${P05[@]}" --context other_task
      probe_job ricl_knn 4 ricl "${RICL[@]}" --context knn
      probe_job ricl_random 5 ricl "${RICL[@]}" --context random
      probe_job ricl_other_task 6 ricl "${RICL[@]}" --context other_task
      probe_job knn_copy 7 openpi --policy knn_copy --context knn
      probe_job knn_copy_random 7 openpi --policy knn_copy --context random
      probe_job knn_copy_other_task 7 openpi --policy knn_copy --context other_task
      probe_job pi0_fast_libero 0 openpi --policy openpi --config pi0_fast_libero --norm zscore --checkpoint "$PI0FAST"
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      for f in "$PROBE"/*.json; do
        python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:28s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
      done
      ;;
    knncopy)
      eval_job knn_copy_task openpi 0.05 --policy knn_copy --buffer task; wait "$LAST_PID"
      ;;
    wait_train)
      pid=$(cat "$TRAIN_PID_FILE" 2>/dev/null)
      [ -n "$pid" ] && while kill -0 "$pid" 2>/dev/null; do sleep 120; done
      [ -d "$V2_CKPT/params" ] || { log "no final v2 checkpoint ($V2_CKPT), stopping; see $V2_LOG"; exit 1; }
      ;;
    eval)
      P05V2=(--policy pi05_icl --config "$V2_CONFIG" --checkpoint "$V2_CKPT")
      eval_job pi05_ricl_mix_ac_run1_task openpi 0.12 "${P05V2[@]}" --buffer task; e1=$LAST_PID
      eval_job pi05_ricl_mix_ac_run1_task_random openpi 0.12 "${P05V2[@]}" --buffer task --retrieval random; e2=$LAST_PID
      wait "$e1" "$e2"
      ( source "$ICL_ROOT/env.sh" openpi; E="$ICL_ROOT/outputs/eval"
        python -m libero_icl.summarize "$E/pi05_libero" "$E/pi05_ricl_mix_run1_task" "$E/pi05_ricl_mix_run1_task_random" \
          "$E/pi05_ricl_mix_ac_run1_task" "$E/pi05_ricl_mix_ac_run1_task_random" "$E/knn_copy_task" | grep -v "^ *[0-9]" )
      ;;
    report)
      ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
