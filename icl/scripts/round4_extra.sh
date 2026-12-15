#!/usr/bin/env bash
# Round 4 extras, scheduled around the pi0.5-ICL v2 training (scripts/v2_jobs.sh) and the v3 training that follows it
# (scripts/v3_jobs.sh):
#   1. after the v2 final checkpoint: offline context probe of v2 (kNN / random / other-task context), next to the v2
#      evaluations of v2_jobs.sh
#   2. after the v3 final checkpoint: RICL, shared buffer, uniformly random retrieval, no interpolation
#      (arXiv:2610.05492's RICL-Random), next to the v3 evaluations. RICL's autoregressive decoding next to a training
#      slowed the training ~9x, so it does not run while v3 trains.
#
#   nohup bash icl/scripts/round4_extra.sh > icl/logs/round4_extra_$(hostname).log 2>&1 &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS="${TASKS:-20-69}"
EXCLUDE="${EXCLUDE:-51}"
TRIALS="${TRIALS:-10}"
GPUS=(0 1 2 3 4 5 6 7)
RICL_CKPT="$ICL_ROOT/outputs/checkpoints/pi0_fast_libero_ricl/run1/9999"
V2_CONFIG=pi05_libero_ricl_mix_ac
V2_CKPT="$ICL_ROOT/outputs/checkpoints/$V2_CONFIG/run1/9999"
V3_CKPT="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix_ac_pd/run1/9999"
PROBE="$ICL_ROOT/outputs/offline_eval/probe"
E="$ICL_ROOT/outputs/eval"

log() { echo "[$(date '+%F %T')] $(hostname): $*"; }
n_done() { ls "$E/$1"/task_*.json 2>/dev/null | wc -l; }

log "waiting for $V2_CKPT"
until [ -d "$V2_CKPT/params" ] && [ -f "$V2_CKPT/_CHECKPOINT_METADATA" ]; do sleep 120; done
sleep 120  # let the training process exit and free its GPU memory

mkdir -p "$PROBE" "$ICL_ROOT/logs/probe"
pids=()
for spec in "knn 5" "random 6" "other_task 7"; do
  set -- $spec
  pname=pi05_ricl_mix_ac_$1
  [ -f "$PROBE/$pname.json" ] && continue
  (
    source "$ICL_ROOT/env.sh" openpi
    CUDA_VISIBLE_DEVICES=$2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 OMP_NUM_THREADS=8 \
      python -m libero_icl.offline_eval --policy pi05_icl --config "$V2_CONFIG" --checkpoint "$V2_CKPT" --context "$1" \
      --task_ids "$TASKS" --exclude "$EXCLUDE" --out "$PROBE/$pname.json"
  ) > "$ICL_ROOT/logs/probe/$pname.log" 2>&1 &
  pids+=($!)
done
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
log "v2 probe done"
for f in "$PROBE"/pi05_ricl_mix_ac_*.json; do
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{sys.argv[1].split('/')[-1][:-5]:32s} mean MAE {d['mean']:.4f} over {len(d['per_task'])} tasks\")" "$f"
done

log "waiting for the v3 final checkpoint $V3_CKPT"
until [ -d "$V3_CKPT/params" ] && [ -f "$V3_CKPT/_CHECKPOINT_METADATA" ]; do sleep 120; done

name=ricl_run1_shared_random
out="$E/$name" logs="$ICL_ROOT/logs/eval/$name/$(hostname)"
mkdir -p "$out" "$logs"
(
  source "$ICL_ROOT/env.sh" ricl
  for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}
    CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.15 OMP_NUM_THREADS=8 \
      python -m libero_icl.eval_libero --policy ricl --checkpoint "$RICL_CKPT" --buffer shared --interp off \
      --retrieval random --task_ids "$TASKS" --exclude "$EXCLUDE" --num_trials "$TRIALS" \
      --out_dir "$out" --shard "$i/${#GPUS[@]}" > "$logs/shard_$i.log" 2>&1 &
  done
  wait
) > "$logs/job.log" 2>&1
log "eval $name done"
( source "$ICL_ROOT/env.sh" openpi
  python -m libero_icl.summarize "$E/ricl_run1_shared" "$E/ricl_run1_shared_random" "$E/ricl_run1_task_random" | grep -v "^ *[0-9]" )
( source "$ICL_ROOT/env.sh" openpi; python -m libero_icl.report ) && log "report written to $ICL_ROOT/report"
