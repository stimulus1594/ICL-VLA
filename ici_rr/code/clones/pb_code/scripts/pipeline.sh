#!/usr/bin/env bash
# Chains the GPU stages of the project. Every stage is resumable and safe to run on two machines at once:
#   * eval stages share icl/outputs/eval/<name>/ through per-task claim files (a task is evaluated once);
#   * the pi0.5-RICL training is guarded by a lock on the shared vePFS (scripts/train_lock.sh).
#
#   nohup bash icl/scripts/pipeline.sh > icl/logs/pipeline_$(hostname).log 2>&1 &
#   STAGES="train_pi05 eval_pi05" bash icl/scripts/pipeline.sh       # a subset, in order
#
# Stages:
#   wait_ricl         wait until RICL training run1 wrote its final checkpoint (9999)
#   wait_evals        wait until no libero_icl.eval_libero process runs on this machine (after a driver restart)
#   eval_ricl         RICL, task buffer, interpolation on (RICL default) + pi0_fast_libero baseline
#   eval_ricl2        RICL, task buffer, interpolation off (arXiv:2610.05492 setting) + pi05_libero baseline
#   eval_baselines    pi0_fast_libero + pi05_libero baselines
#   train_pi05        pi0.5-RICL training run1 (10k steps, 8 GPUs)
#   eval_pi05         pi0.5-RICL, task buffer
#   eval_shared_ricl  RICL, shared buffer (demos of all evaluated tasks), interpolation off
#   eval_shared_pi05  pi0.5-RICL, shared buffer
#   eval_random_ricl  RICL, task buffer, uniformly random retrieval, interpolation off
#   eval_round2       eval_pi05 + RICL without interpolation + pi05_libero baseline at once
#   eval_round3       shared-buffer evals of both models, then RICL with random retrieval
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ICL_ROOT/scripts/train_lock.sh"
STAGES="${STAGES:-wait_ricl eval_ricl train_pi05 eval_round2 eval_round3}"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
RICL_CKPT="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/9999"
PI05_CONFIG="${PI05_CONFIG:-pi05_libero_ricl_mix}"   # pi0.5-RICL config (openpi_icl/config.py)
PI05_EXP="${PI05_EXP:-run1}"
PI05_CKPT="$ICL_ROOT/outputs/checkpoints/$PI05_CONFIG/$PI05_EXP/9999"
PI05_NAME="${PI05_CONFIG#pi05_libero_}_$PI05_EXP"   # eval directory prefix, e.g. ricl_mix_run1
PI05_LOCK="$ICL_ROOT/outputs/checkpoints/${PI05_CONFIG}_${PI05_EXP}.lock"
PI0FAST="$ICL_ROOT/checkpoints/pi0_fast_libero"
PI05_BASE=/high_perf_store3/evad-autolabeling/fuhu/shared/models/pi05_libero
GPUS=(0 1 2 3 4 5 6 7)

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

# eval_job NAME CODE MEM_FRACTION args... : 8 shards in a background subshell; its pid goes to LAST_PID
eval_job() {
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

wait_for() {  # wait until a checkpoint directory exists (trained here or on the other machine)
  until [ -d "$1/params" ]; do sleep 300; done
}

summary() {
  ( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.summarize "$@" ) | grep -v "^ *[0-9]" | tail -n 12
}

E="$ICL_ROOT/outputs/eval"
for stage in $STAGES; do
  log "stage $stage START"
  case $stage in
    wait_ricl)
      until [ -d "$RICL_CKPT/params" ] && ! pgrep -f "train_pi0_fast_ricl.py pi0_fast_libero_ricl" > /dev/null; do sleep 120; done
      ;;
    wait_evals)  # wait for eval processes started by an earlier driver on this machine
      while pgrep -f "libero_icl.eval_libero" > /dev/null; do sleep 60; done
      summary "$E/ricl_run1_task" "$E/pi0_fast_libero"
      ;;
    eval_ricl)
      eval_job ricl_run1_task ricl 0.35 --policy ricl --checkpoint "$RICL_CKPT" --buffer task; p1=$LAST_PID
      eval_job pi0_fast_libero openpi 0.2 --policy openpi --config pi0_fast_libero --norm zscore --checkpoint "$PI0FAST"; p2=$LAST_PID
      wait "$p1" "$p2"
      summary "$E/ricl_run1_task" "$E/pi0_fast_libero"
      ;;
    eval_ricl2)
      eval_job ricl_run1_task_nointerp ricl 0.35 --policy ricl --checkpoint "$RICL_CKPT" --buffer task --interp off; p1=$LAST_PID
      eval_job pi05_libero openpi 0.2 --policy openpi --config pi05_libero --checkpoint "$PI05_BASE"; p2=$LAST_PID
      wait "$p1" "$p2"
      summary "$E/ricl_run1_task" "$E/ricl_run1_task_nointerp" "$E/pi0_fast_libero"
      ;;
    eval_baselines)
      eval_job pi0_fast_libero openpi 0.3 --policy openpi --config pi0_fast_libero --norm zscore --checkpoint "$PI0FAST"; p1=$LAST_PID
      eval_job pi05_libero openpi 0.3 --policy openpi --config pi05_libero --checkpoint "$PI05_BASE"; p2=$LAST_PID
      wait "$p1" "$p2"
      summary "$E/pi0_fast_libero" "$E/pi05_libero"
      ;;
    train_pi05)
      if lock_fresh "$PI05_LOCK"; then
        log "pi0.5-RICL training is running elsewhere ($(cat "$PI05_LOCK")), skipping"
        continue
      fi
      run_locked_training "$PI05_CONFIG/$PI05_EXP" "$PI05_LOCK" "$PI05_CKPT/params" \
        bash -c "source '$ICL_ROOT/env.sh' openpi; mkdir -p '$ICL_ROOT/logs/train'; \
                 extra=''; [ -d '$ICL_ROOT/outputs/checkpoints/$PI05_CONFIG/$PI05_EXP' ] && extra='--resume'; \
                 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m openpi_icl.train --config $PI05_CONFIG --exp_name $PI05_EXP \$extra \
                   >> '$ICL_ROOT/logs/train/${PI05_CONFIG}_${PI05_EXP}.log' 2>&1"
      ;;
    eval_pi05)
      wait_for "$PI05_CKPT"
      eval_job pi05_${PI05_NAME}_task openpi 0.35 --policy pi05_icl --config "$PI05_CONFIG" --checkpoint "$PI05_CKPT" --buffer task; p1=$LAST_PID
      wait "$p1"
      summary "$E/pi05_${PI05_NAME}_task" "$E/pi05_libero"
      ;;
    eval_shared_ricl)
      wait_for "$RICL_CKPT"
      eval_job ricl_run1_shared ricl 0.25 --policy ricl --checkpoint "$RICL_CKPT" --buffer shared --interp off; p1=$LAST_PID
      wait "$p1"
      summary "$E/ricl_run1_shared" "$E/ricl_run1_task_nointerp"
      ;;
    eval_shared_pi05)
      wait_for "$PI05_CKPT"
      eval_job pi05_${PI05_NAME}_shared openpi 0.25 --policy pi05_icl --config "$PI05_CONFIG" --checkpoint "$PI05_CKPT" --buffer shared; p1=$LAST_PID
      wait "$p1"
      summary "$E/pi05_${PI05_NAME}_shared" "$E/pi05_${PI05_NAME}_task"
      ;;
    eval_random_ricl)
      wait_for "$RICL_CKPT"
      eval_job ricl_run1_task_random ricl 0.35 --policy ricl --checkpoint "$RICL_CKPT" --buffer task --interp off --retrieval random; p1=$LAST_PID
      wait "$p1"
      summary "$E/ricl_run1_task_nointerp" "$E/ricl_run1_task_random"
      ;;
    eval_round2)  # pi0.5-RICL + RICL without interpolation + pi05_libero baseline, 3 processes per GPU
      wait_for "$PI05_CKPT"
      eval_job pi05_${PI05_NAME}_task openpi 0.25 --policy pi05_icl --config "$PI05_CONFIG" --checkpoint "$PI05_CKPT" --buffer task; p1=$LAST_PID
      eval_job ricl_run1_task_nointerp ricl 0.25 --policy ricl --checkpoint "$RICL_CKPT" --buffer task --interp off; p2=$LAST_PID
      eval_job pi05_libero openpi 0.15 --policy openpi --config pi05_libero --checkpoint "$PI05_BASE"; p3=$LAST_PID
      wait "$p1" "$p2" "$p3"
      summary "$E/ricl_run1_task" "$E/ricl_run1_task_nointerp" "$E/pi0_fast_libero" "$E/pi05_${PI05_NAME}_task" "$E/pi05_libero"
      ;;
    eval_round3)  # shared retrieval buffers (about 28 GB of embeddings on each GPU per process) + random retrieval
      wait_for "$PI05_CKPT"
      eval_job ricl_run1_shared ricl 0.2 --policy ricl --checkpoint "$RICL_CKPT" --buffer shared --interp off; p1=$LAST_PID
      eval_job pi05_${PI05_NAME}_shared openpi 0.2 --policy pi05_icl --config "$PI05_CONFIG" --checkpoint "$PI05_CKPT" --buffer shared; p2=$LAST_PID
      wait "$p1" "$p2"
      eval_job ricl_run1_task_random ricl 0.3 --policy ricl --checkpoint "$RICL_CKPT" --buffer task --interp off --retrieval random; p3=$LAST_PID
      wait "$p3"
      summary "$E/ricl_run1_task_nointerp" "$E/ricl_run1_shared" "$E/ricl_run1_task_random" "$E/pi05_${PI05_NAME}_task" "$E/pi05_${PI05_NAME}_shared"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage DONE"
done
