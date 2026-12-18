#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8
python -m pytest -p no:cacheprovider -q jv_recovery_1219/test_recovery.py joint_video_1222/test_{contract,joint,bridge,nnx}.py joint_video_1222/bc_1217/test_bc.py
