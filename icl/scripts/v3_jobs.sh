#!/usr/bin/env bash
# Round 5: pi0.5-ICL v3 = v2 (action context) + prompt dropout 0.5 (config pi05_libero_ricl_mix_ac_pd).
#   wait_v2  wait until the v2 training on this machine has written its final checkpoint and exited (skip it on a
#            machine that does not run v2, e.g. STAGES="train eval probe report")
#   train    10k steps, FSDP over the 8 GPUs, under the vePFS training lock (scripts/train_lock.sh): a second machine
#            running this script waits for the lock instead of training the same run twice
#   eval     49 held-out tasks x 10: task buffer kNN with the instruction, kNN without the instruction
#            (demonstrations only), random retrieval with the instruction; task claims let two machines share the work
#   probe    offline context probe (kNN / random / other-task context, and kNN without the instruction)
#   report   python -m libero_icl.report
#
#   nohup bash icl/scripts/v3_jobs.sh > icl/logs/v3_jobs_$(hostname).log 2>&1 &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ICL_ROOT/scripts/train_lock.sh"
STAGES="${STAGES:-wait_v2 train eval probe report}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
CONFIG=pi05_libero_ricl_mix_ac_pd
CKPT="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1/9999"
LOCK="$ICL_ROOT/outputs/checkpoints/${CONFIG}_run1.lock"
V2_CKPT="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix_ac/run1/9999"
TRAIN_MEM="${TRAIN_MEM:-0.5}"   # leaves room for evaluations running next to the training
PROBE="$ICL_ROOT/outputs/offline_eval/probe"
P=(--policy pi05_icl --config "$CONFIG" --checkpoint "$CKPT")

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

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
    wait_v2)
      until [ -f "$V2_CKPT/_CHECKPOINT_METADATA" ] && ! pgrep -f "openpi_icl.train --config pi05_libero_ricl_mix_ac " > /dev/null; do
        sleep 120
      done
      ;;
    train)
      run_locked_training "$CONFIG/run1" "$LOCK" "$CKPT/params" \
        bash -c "source '$ICL_ROOT/env.sh' openpi; mkdir -p '$ICL_ROOT/logs/train'; \
                 extra=''; [ -d '$ICL_ROOT/outputs/checkpoints/$CONFIG/run1' ] && extra='--resume'; \
                 XLA_PYTHON_CLIENT_MEM_FRACTION=$TRAIN_MEM python -m openpi_icl.train --config $CONFIG --exp_name run1 \
                   --fsdp_devices 8 \$extra >> '$ICL_ROOT/logs/train/${CONFIG}_run1.log' 2>&1"
      [ -d "$CKPT/params" ] || { log "no final checkpoint $CKPT, stopping"; exit 1; }
      ;;
    eval)
      eval_job pi05_ricl_mix_ac_pd_run1_task openpi 0.12 "${P[@]}" --buffer task; e1=$LAST_PID
      eval_job pi05_ricl_mix_ac_pd_run1_task_noprompt openpi 0.12 "${P[@]}" --buffer task --no_prompt 1; e2=$LAST_PID
      eval_job pi05_ricl_mix_ac_pd_run1_task_random openpi 0.12 "${P[@]}" --buffer task --retrieval random; e3=$LAST_PID
      wait "$e1" "$e2" "$e3"
      ( source "$ICL_ROOT/env.sh" openpi; E="$ICL_ROOT/outputs/eval"
        python -m libero_icl.summarize "$E/pi05_libero" "$E/pi05_ricl_mix_run1_task" "$E/pi05_ricl_mix_ac_run1_task" \
          "$E/pi05_ricl_mix_ac_pd_run1_task" "$E/pi05_ricl_mix_ac_pd_run1_task_noprompt" \
          "$E/pi05_ricl_mix_ac_pd_run1_task_random" "$E/knn_copy_task" | grep -v "^ *[0-9]" )
      ;;
    probe)
      mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
      pids=()
      for spec in "knn 0 0" "random 1 0" "other_task 2 0" "knn 3 1"; do
        set -- $spec
        name=pi05_ricl_mix_ac_pd_$1; [ "$3" = 1 ] && name=${name}_noprompt
        [ -f "$PROBE/$name.json" ] && continue
        (
          source "$ICL_ROOT/env.sh" openpi
          CUDA_VISIBLE_DEVICES=$2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
            python -m libero_icl.offline_eval "${P[@]}" --context "$1" --no_prompt "$3" \
            --task_ids "$TASKS" --exclude "$EXCLUDE" --out "$PROBE/$name.json"
        ) > "$ICL_ROOT/logs/probe/$name.log" 2>&1 &
        pids+=($!)
      done
      [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
      for f in "$PROBE"/pi05_ricl_mix_ac_pd_*.json; do
        python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:36s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
      done
      ;;
    report)
      ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
