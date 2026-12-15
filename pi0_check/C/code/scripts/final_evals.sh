#!/usr/bin/env bash
# Remaining evaluations, scheduled for GPU memory (replaces the eval_round3 stage of pipeline.sh and extra_evals.sh):
#   phase A (next to the running RICL no-interp eval): pi0.5-RICL random retrieval, pi0.5-RICL with interpolation,
#           RICL step 5000                                            (~10-15 GB per process)
#   phase B: shared-buffer evals of RICL and pi0.5-RICL (fp16 buffer, ~30 GB per process) + RICL random retrieval
#   then the report is regenerated.
#
#   nohup bash icl/scripts/final_evals.sh > icl/logs/final_evals_$(hostname).log 2>&1 &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
RICL_CKPT="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/9999"
RICL5000="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/5000"
PI05_CKPT="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix/run1/9999"
P05=(--policy pi05_icl --config pi05_libero_ricl_mix --checkpoint "$PI05_CKPT")

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }

eval_job() {  # NAME CODE MEM_FRACTION args... (same as pipeline.sh)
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

log "phase A"
eval_job pi05_ricl_mix_run1_task_random openpi 0.12 "${P05[@]}" --buffer task --retrieval random; a1=$LAST_PID
eval_job pi05_ricl_mix_run1_task_interp openpi 0.12 "${P05[@]}" --buffer task --interp on; a2=$LAST_PID
eval_job ricl_run1_5000_task ricl 0.15 --policy ricl --checkpoint "$RICL5000" --buffer task; a3=$LAST_PID
wait "$a1" "$a2" "$a3"
log "phase A done; waiting for other eval processes (RICL no-interp)"
while pgrep -f "libero_icl.eval_libero" > /dev/null; do sleep 60; done

log "phase B"
eval_job ricl_run1_shared ricl 0.15 --policy ricl --checkpoint "$RICL_CKPT" --buffer shared --interp off; b1=$LAST_PID
eval_job pi05_ricl_mix_run1_shared openpi 0.12 "${P05[@]}" --buffer shared; b2=$LAST_PID
eval_job ricl_run1_task_random ricl 0.15 --policy ricl --checkpoint "$RICL_CKPT" --buffer task --interp off --retrieval random; b3=$LAST_PID
wait "$b1" "$b2" "$b3"
log "phase B done"

( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
