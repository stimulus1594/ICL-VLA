#!/usr/bin/env bash
# Round 6: EMA of the weights during training. pi0.5-ICL v3 (v2 + prompt dropout 0.5) with an EMA of the trainable
# weights, decay 0.999 (config pi05_libero_ricl_mix_ac_pd_ema); data, seed and optimization exactly as in
# scripts/v3_jobs.sh, so the raw weights follow the v3 run and the checkpoint params are their EMA.
#   train    10k steps, FSDP over the 8 GPUs, under the vePFS training lock (scripts/train_lock.sh)
#   eval     49 held-out tasks x 10: task buffer kNN with the instruction, kNN without the instruction
#            (demonstrations only), random retrieval with the instruction
#   probe    offline context probe of the EMA weights at steps 5000 and 9999 (kNN / random / other-task context, each
#            with and without the instruction)
#   report   python -m libero_icl.report
#
#   setsid nohup bash icl/scripts/ema_jobs.sh >> icl/logs/ema_jobs_$(hostname).log 2>&1 < /dev/null &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ICL_ROOT/scripts/train_lock.sh"
STAGES="${STAGES:-train eval probe report}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
CONFIG=pi05_libero_ricl_mix_ac_pd_ema
RUN=pi05_ricl_mix_ac_pd_ema   # prefix of the eval and probe result names
CKPT_DIR="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1"
CKPT="$CKPT_DIR/9999"
LOCK="$ICL_ROOT/outputs/checkpoints/${CONFIG}_run1.lock"
TRAIN_MEM="${TRAIN_MEM:-0.6}"
PROBE="$ICL_ROOT/outputs/offline_eval/probe"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

eval_job() {  # NAME CODE MEM_FRACTION args... (as in v3_jobs.sh)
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
    train)
      run_locked_training "$CONFIG/run1" "$LOCK" "$CKPT/params" \
        bash -c "source '$ICL_ROOT/env.sh' openpi; mkdir -p '$ICL_ROOT/logs/train'; \
                 extra=''; [ -d '$CKPT_DIR' ] && extra='--resume'; \
                 XLA_PYTHON_CLIENT_MEM_FRACTION=$TRAIN_MEM python -m openpi_icl.train --config $CONFIG --exp_name run1 \
                   --fsdp_devices 8 \$extra >> '$ICL_ROOT/logs/train/${CONFIG}_run1.log' 2>&1"
      [ -d "$CKPT/params" ] || { log "no final checkpoint $CKPT, stopping"; exit 1; }
      ;;
    eval)
      P=(--policy pi05_icl --config "$CONFIG" --checkpoint "$CKPT")
      eval_job ${RUN}_run1_task openpi 0.12 "${P[@]}" --buffer task; e1=$LAST_PID
      eval_job ${RUN}_run1_task_noprompt openpi 0.12 "${P[@]}" --buffer task --no_prompt 1; e2=$LAST_PID
      eval_job ${RUN}_run1_task_random openpi 0.12 "${P[@]}" --buffer task --retrieval random; e3=$LAST_PID
      wait "$e1" "$e2" "$e3"
      ( source "$ICL_ROOT/env.sh" openpi; E="$ICL_ROOT/outputs/eval"
        python -m libero_icl.summarize "$E/pi05_libero" "$E/pi05_ricl_mix_ac_pd_run1_task" \
          "$E/pi05_ricl_mix_ac_pd_run1_task_noprompt" "$E/pi05_ricl_mix_ac_pd_run1_task_random" \
          "$E/${RUN}_run1_task" "$E/${RUN}_run1_task_noprompt" "$E/${RUN}_run1_task_random" "$E/knn_copy_task" \
          | grep -v "^ *[0-9]" )
      ;;
    probe)
      mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
      pids=(); n=0
      for step in 5000 9999; do
        for spec in "knn 0" "random 0" "other_task 0" "knn 1" "random 1" "other_task 1"; do
          set -- $spec
          name=$RUN; [ "$step" != 9999 ] && name=${name}_$step
          name=${name}_$1; [ "$2" = 1 ] && name=${name}_noprompt
          g=${GPUS[$(( n % ${#GPUS[@]} ))]}; n=$((n + 1))
          [ -f "$PROBE/$name.json" ] && continue
          (
            source "$ICL_ROOT/env.sh" openpi
            CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
              python -m libero_icl.offline_eval --policy pi05_icl --config "$CONFIG" --checkpoint "$CKPT_DIR/$step" \
              --context "$1" --no_prompt "$2" --task_ids "$TASKS" --exclude "$EXCLUDE" --out "$PROBE/$name.json"
          ) > "$ICL_ROOT/logs/probe/$name.log" 2>&1 &
          pids+=($!)
        done
      done
      [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
      for f in "$PROBE"/${RUN}_*.json; do
        python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:44s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
      done
      ;;
    report)
      ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
