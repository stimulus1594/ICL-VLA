#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in video|index|retry0|retry1|retry2) ;; *) exit 24;; esac
[[ "${FLEET_GPU_COUNT:-}" == 8 && "$(cd "$FLEET_OUT" && pwd -P)" == "$(pwd -P)/out" ]] || exit 23
: "${FLEET_RUN:?missing batch}" "${FLEET_GPU_IDS:?missing device list}" "${CUDA_VISIBLE_DEVICES:?missing mask}"
source video_icl/env.sh
export PYTHONPATH="$PWD/jv_validation_1219:$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.70
export TMPDIR="$FLEET_OUT/tmp" XDG_CACHE_HOME="$FLEET_OUT/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec "$ICL_ENV/bin/python" -u jv_validation_1219/dispatch.py "$1"
