#!/usr/bin/env bash
# Round 7: EMA with a learning rate that stays high. pi0.5-ICL v3 + EMA 0.999 with the LR held at 2.5e-5 after the
# 300-step warmup (config pi05_libero_ricl_mix_ac_pd_ema_constlr), like pi05_libero's own recipe. In round 6
# (scripts/ema_jobs.sh) the LR is at 2.5e-6 from step 3000 and the EMA weights stayed within 2.4 (L2) of the raw ones;
# here the EMA has noisy weights to average. EMA does not change the updates, so the raw weights of this run are the
# constant-LR model without EMA.
#   train    10k steps, FSDP over the 8 GPUs, under the vePFS training lock (scripts/train_lock.sh)
#   raw      export the raw weights of steps 5000 and 9999 (openpi_icl.raw_params -> run1_raw/{5000,9999})
#   eval     49 held-out tasks x 10. EMA weights: kNN with the instruction, kNN without it, random retrieval;
#            raw weights: kNN with and without the instruction. All five at once (5 processes per GPU).
#   probe    offline context probe of the EMA and raw weights at steps 5000 and 9999 (kNN / random / other-task
#            context, each with and without the instruction)
#   report   python -m libero_icl.report
#   ricl     resume the RICL + EMA training that was paused at step 1000 for this run, then its evaluations, probe
#            and report (scripts/ema_followup.sh stages ricl_train ricl_eval ricl_probe report)
# Finished work is skipped, so the script can be restarted (STAGES selects the stages).
#
#   setsid nohup bash icl/scripts/ema_constlr_jobs.sh >> icl/logs/ema_constlr_jobs_$(hostname).log 2>&1 < /dev/null &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ICL_ROOT/scripts/train_lock.sh"
STAGES="${STAGES:-train raw eval probe report ricl}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
CONFIG=pi05_libero_ricl_mix_ac_pd_ema_constlr
RUN=pi05_ricl_mix_ac_pd_ema_constlr   # prefix of the eval and probe result names
CKPT_DIR="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1"
RAW_DIR="$ICL_ROOT/outputs/checkpoints/$CONFIG/run1_raw"
CKPT="$CKPT_DIR/9999"
LOCK="$ICL_ROOT/outputs/checkpoints/${CONFIG}_run1.lock"
TRAIN_MEM="${TRAIN_MEM:-0.6}"
PROBE="$ICL_ROOT/outputs/offline_eval/probe"
E="$ICL_ROOT/outputs/eval"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

eval_job() {  # NAME args... : 8 shards of libero_icl.eval_libero in the background (as in v3_jobs.sh)
  local name=$1; shift
  [ "$(ls "$E/$name"/task_*.json 2>/dev/null | wc -l)" -ge 49 ] && return 0
  local out="$E/$name" logs="$ICL_ROOT/logs/eval/$name/$(hostname)"
  mkdir -p "$out" "$logs"
  (
    source "$ICL_ROOT/env.sh" openpi
    for i in "${!GPUS[@]}"; do
      g=${GPUS[$i]}
      CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
        python -m libero_icl.eval_libero "$@" --task_ids "$TASKS" --exclude "$EXCLUDE" --num_trials "$TRIALS" \
        --out_dir "$out" --shard "$i/${#GPUS[@]}" > "$logs/shard_$i.log" 2>&1 &
    done
    wait
  ) > "$logs/job.log" 2>&1 &
  PIDS+=($!)
  log "eval $name started (pid $!)"
}

probe_job() {  # NAME GPU args... : one offline_eval process in the background
  local name=$1 gpu=$2; shift 2
  [ -f "$PROBE/$name.json" ] && return 0
  (
    source "$ICL_ROOT/env.sh" openpi
    CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
      python -m libero_icl.offline_eval "$@" --task_ids "$TASKS" --exclude "$EXCLUDE" --out "$PROBE/$name.json"
  ) > "$ICL_ROOT/logs/probe/$name.log" 2>&1 &
  PIDS+=($!)
}

summary() {
  ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.summarize "$@" | grep -v "^ *[0-9]" )
}

mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
for stage in $STAGES; do
  log "stage $stage START"
  PIDS=()
  case $stage in
    train)
      run_locked_training "$CONFIG/run1" "$LOCK" "$CKPT/params" \
        bash -c "source '$ICL_ROOT/env.sh' openpi; mkdir -p '$ICL_ROOT/logs/train'; \
                 extra=''; [ -d '$CKPT_DIR' ] && extra='--resume'; \
                 XLA_PYTHON_CLIENT_MEM_FRACTION=$TRAIN_MEM python -m openpi_icl.train --config $CONFIG --exp_name run1 \
                   --fsdp_devices 8 \$extra >> '$ICL_ROOT/logs/train/${CONFIG}_run1.log' 2>&1"
      [ -d "$CKPT/params" ] || { log "no final checkpoint $CKPT, stopping"; exit 1; }
      ;;
    raw)
      for step in 5000 9999; do
        [ -d "$RAW_DIR/$step/params" ] && continue
        ( source "$ICL_ROOT/env.sh" openpi; JAX_PLATFORMS=cpu python -m openpi_icl.raw_params "$CKPT_DIR/$step" "$RAW_DIR/$step" ) \
          || { log "raw export of $CKPT_DIR/$step failed"; exit 1; }
      done
      ;;
    eval)
      P=(--policy pi05_icl --config "$CONFIG")
      eval_job ${RUN}_run1_task "${P[@]}" --checkpoint "$CKPT" --buffer task
      eval_job ${RUN}_run1_task_noprompt "${P[@]}" --checkpoint "$CKPT" --buffer task --no_prompt 1
      eval_job ${RUN}_run1_task_random "${P[@]}" --checkpoint "$CKPT" --buffer task --retrieval random
      eval_job ${RUN}_raw_run1_task "${P[@]}" --checkpoint "$RAW_DIR/9999" --buffer task
      eval_job ${RUN}_raw_run1_task_noprompt "${P[@]}" --checkpoint "$RAW_DIR/9999" --buffer task --no_prompt 1
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      V3=pi05_ricl_mix_ac_pd; EMA=pi05_ricl_mix_ac_pd_ema
      summary "$E/pi05_libero" "$E/${V3}_run1_task" "$E/${EMA}_run1_task" "$E/${EMA}_raw_run1_task" \
        "$E/${RUN}_run1_task" "$E/${RUN}_raw_run1_task" "$E/${RUN}_run1_task_random" "$E/knn_copy_task"
      summary "$E/${V3}_run1_task_noprompt" "$E/${EMA}_run1_task_noprompt" "$E/${EMA}_raw_run1_task_noprompt" \
        "$E/${RUN}_run1_task_noprompt" "$E/${RUN}_raw_run1_task_noprompt"
      log "paired: raw weights (first) vs EMA weights of this run"
      summary "$E/${RUN}_raw_run1_task" "$E/${RUN}_run1_task"
      summary "$E/${RUN}_raw_run1_task_noprompt" "$E/${RUN}_run1_task_noprompt"
      log "paired: kNN (first) vs random retrieval, EMA weights"
      summary "$E/${RUN}_run1_task" "$E/${RUN}_run1_task_random"
      ;;
    probe)
      n=0
      for w in ema raw; do
        for step in 5000 9999; do
          if [ $w = ema ]; then ckpt="$CKPT_DIR/$step"; base=$RUN; else ckpt="$RAW_DIR/$step"; base=${RUN}_raw; fi
          [ "$step" != 9999 ] && base=${base}_$step
          for spec in "knn 0" "random 0" "other_task 0" "knn 1" "random 1" "other_task 1"; do
            set -- $spec
            name=${base}_$1; [ "$2" = 1 ] && name=${name}_noprompt
            probe_job "$name" "${GPUS[$(( n % ${#GPUS[@]} ))]}" --policy pi05_icl --config "$CONFIG" \
              --checkpoint "$ckpt" --context "$1" --no_prompt "$2"
            n=$((n + 1))
          done
        done
      done
      [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
      for f in "$PROBE"/${RUN}_*.json; do
        python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:50s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
      done
      ;;
    report)
      ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
      ;;
    ricl)
      STAGES="ricl_train ricl_eval ricl_probe report" bash "$ICL_ROOT/scripts/ema_followup.sh" \
        >> "$ICL_ROOT/logs/ema_followup_$(hostname).log" 2>&1
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
