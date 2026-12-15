#!/usr/bin/env bash
# Ablations that run after the main pipeline driver on this machine has finished (it waits for that).
#
#   nohup bash icl/scripts/extra_evals.sh > icl/logs/extra_evals_$(hostname).log 2>&1 &
#
#   pi05_ricl_mix_run1_task_random   pi0.5-RICL-mix, task buffer, uniformly random retrieval (does it use the context?)
#   pi05_ricl_mix_run1_task_interp   pi0.5-RICL-mix, task buffer, inference-time action interpolation on
#   ricl_run1_5000_task              RICL step 5000 checkpoint, task buffer, interpolation on (earlier checkpoint)
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
PI05_CKPT="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix/run1/9999"
RICL5000="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/5000"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

eval_job() {  # same as pipeline.sh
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

log "waiting for the main pipeline driver to finish"
while pgrep -f "bash scripts/pipeline.sh" > /dev/null || pgrep -f "libero_icl.eval_libero" > /dev/null; do sleep 120; done
eval_job pi05_ricl_mix_run1_task_random openpi 0.25 --policy pi05_icl --config pi05_libero_ricl_mix \
  --checkpoint "$PI05_CKPT" --buffer task --retrieval random; p1=$LAST_PID
eval_job pi05_ricl_mix_run1_task_interp openpi 0.25 --policy pi05_icl --config pi05_libero_ricl_mix \
  --checkpoint "$PI05_CKPT" --buffer task --interp on; p2=$LAST_PID
eval_job ricl_run1_5000_task ricl 0.3 --policy ricl --checkpoint "$RICL5000" --buffer task; p3=$LAST_PID
wait "$p1" "$p2" "$p3"
( source "$ICL_ROOT/env.sh" openpi
  E="$ICL_ROOT/outputs/eval"
  python -m libero_icl.summarize "$E/pi05_ricl_mix_run1_task" "$E/pi05_ricl_mix_run1_task_random" \
    "$E/pi05_ricl_mix_run1_task_interp" "$E/pi05_libero" | grep -v "^ *[0-9]"
  python -m libero_icl.summarize "$E/ricl_run1_task" "$E/ricl_run1_5000_task" "$E/pi0_fast_libero" | grep -v "^ *[0-9]" )
log "extra evals done"
