#!/usr/bin/env bash
# Run libero_icl.eval_libero sharded over GPUs (one process per GPU, tasks split round-robin), in the background.
#
#   CODE=openpi GPUS=0,1,2,3,4,5,6,7 NAME=pi0_fast_libero bash icl/scripts/eval_parallel.sh \
#       --policy openpi --config pi0_fast_libero --norm zscore --checkpoint $ICL_ROOT/checkpoints/pi0_fast_libero
#
# Results: icl/outputs/eval/$NAME/task_XX.json; logs: icl/logs/eval/$NAME/shard_<i>.log.
# Summary: python -m libero_icl.summarize icl/outputs/eval/$NAME
# MEM_FRACTION (default 0.15) is the JAX memory fraction per process (training may share the GPUs).
set -euo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${NAME:?set NAME (output directory name)}"
CODE="${CODE:-openpi}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
source "$ICL_ROOT/env.sh" "$CODE"
IFS=',' read -r -a gpu_list <<< "$GPUS"
n=${#gpu_list[@]}
out="$ICL_ROOT/outputs/eval/$NAME"
logs="$ICL_ROOT/logs/eval/$NAME"
mkdir -p "$out" "$logs"
for i in "${!gpu_list[@]}"; do
  g=${gpu_list[$i]}
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.15}" \
    nohup python -m libero_icl.eval_libero "$@" --out_dir "$out" --shard "$i/$n" > "$logs/shard_$i.log" 2>&1 &
  echo "shard $i/$n on GPU $g: pid $!"
done
