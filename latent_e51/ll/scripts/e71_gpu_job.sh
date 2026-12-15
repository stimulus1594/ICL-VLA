#!/bin/bash
# One single-GPU job of E7.1 (step-0 check, offline probe, policy check of the replayed frames): logs host, GPU and the
# versions of both repositories, then runs the command in $LL/code_cf with CUDA_VISIBLE_DEVICES = MUJOCO_EGL_DEVICE_ID
# = GPU and XLA_PYTHON_CLIENT_MEM_FRACTION = $MEM (default 0.9).
# usage: e71_gpu_job.sh GPU COMMAND...
# Start: setsid nohup bash $LL/scripts/e71_gpu_job.sh 0 python -m contextflow.e71_step0 --data e71 --out ... \
#            >> $LL/logs/e71/m3/step0.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
G=$1; shift
LL=$LL_ROOT
cd $LL/code_cf
echo "$(date -u '+%F %T') $(hostname) GPU $G: $*; code_cf $(git -C $LL/code_cf describe --tags --always --dirty), libero_latent $(git -C $LL describe --tags --always --dirty)"
CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-0.9} "$@"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
