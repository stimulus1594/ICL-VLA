#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source video_icl/env.sh
export PYTHONPATH="$PWD/jv_confirm_1220:$PWD/jv_open_1220:$PWD/jv_transfer_1219:$PWD/jv_grounding_1219:$PWD/jv_objects_1219:$PWD/jv_heads_1219:$PWD/jv_gates_1219:$PWD/jv_validation_1219:$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$ICL_ENV/bin/python" -u jv_confirm_1220/audit_time.py
