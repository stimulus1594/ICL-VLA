#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FLEET_OUT:?missing output}" "${FLEET_GPU_IDS:?no physical mapping}" "${CUDA_VISIBLE_DEVICES:?no mask}" "${FLEET_RUN:?missing run}"
[[ "$(cd "$FLEET_OUT" && pwd -P)" = "$(pwd -P)/out" ]] || exit 22
source video_icl/env.sh
export PYTHONPATH="$PWD/jv_points_1220:$PWD/jv_confirm_1220:$PWD/jv_open_1220:$PWD/jv_transfer_1219:$PWD/jv_grounding_1219:$PWD/jv_objects_1219:$PWD/jv_heads_1219:$PWD/jv_gates_1219:$PWD/jv_validation_1219:$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.70
export TMPDIR="$FLEET_OUT/tmp" XDG_CACHE_HOME="$FLEET_OUT/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec "$ICL_ENV/bin/python" -u jv_points_1220/point_run.py "$@"
