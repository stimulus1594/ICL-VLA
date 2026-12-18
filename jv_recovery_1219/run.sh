#!/usr/bin/env bash
# Launch from a disposable fleet checkout. All writes stay inside this copy.
set -euo pipefail
cd "$(dirname "$0")/.."
ROLE="${1:?base|zero|full|partial}"
: "${FLEET_OUT:?missing fleet output}" "${FLEET_RUN:?missing batch}" "${FLEET_GPU_COUNT:?missing GPU allocation}"
: "${FLEET_GPU_IDS:?physical EGL mapping required}" "${CUDA_VISIBLE_DEVICES:?no GPU mask}"
[[ "$(cd "$FLEET_OUT" && pwd -P)" == "$(pwd -P)/out" ]] || exit 22
case "$ROLE" in
  full|partial)
    if [[ " $* " == *" --score-only "* ]]; then
      [[ "$FLEET_GPU_COUNT" == 1 ]] || exit 23
    else
      [[ "$FLEET_GPU_COUNT" == 8 ]] || exit 23
    fi ;;
  base|zero) [[ "$FLEET_GPU_COUNT" == 1 ]] || exit 23 ;;
  *) exit 24 ;;
esac
source video_icl/env.sh
# Prefer the pinned checkout. Only external data, environment and caches are shared.
export PYTHONPATH="$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl:$SHARED_ROOT/libero/LIBERO"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_EGL_DEVICE_ID="${FLEET_GPU_IDS%%,*}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.80
export TMPDIR="$FLEET_OUT/tmp" MPLCONFIGDIR="$FLEET_OUT/mpl" XDG_CACHE_HOME="$FLEET_OUT/cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
PY="${JV_PYTHON:-$ICL_ENV/bin/python}"
exec "$PY" -u jv_recovery_1219/runner.py "$ROLE" "${@:2}"
