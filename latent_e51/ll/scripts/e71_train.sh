#!/bin/bash
# E7.1 M3 (GOAL_e71.md sections 1.2 and 3): train one model as in the example at the top of contextflow/train.py,
# --fsdp_devices 4, 0.9 of the GPU memory; e71_h on GPUs 0-3, e71_nh on GPUs 4-7, everything else the same.
# Checkpoints: $LL/outputs/checkpoints/<config>/run/{5000,9999} (contextflow/e71_config.py). HOME is
# $LL/.cache/home_<config> for this process only, so that train.py's JAX compilation cache (~/.cache/jax) is in
# $LL/.cache, starts empty and is not shared by the two runs (nor with the old CPU entries of the shared home cache).
# usage: e71_train.sh CONFIG GPUS [extra train.py arguments, e.g. --resume]
# Start: setsid nohup bash $LL/scripts/e71_train.sh e71_h 0,1,2,3 >> $LL/logs/e71/m3/train_e71_h.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
CFG=$1; G=$2; shift 2
LL=$LL_ROOT
export HOME=$LL/.cache/home_$CFG
mkdir -p $HOME
cd $LL/code_cf
INFO="$(date -u '+%F %T') $(hostname) train $CFG on GPUs $G, code_cf $(git -C $LL/code_cf describe --tags --always --dirty) ($(git -C $LL/code_cf rev-parse --abbrev-ref HEAD)), libero_latent $(git -C $LL describe --tags --always --dirty), args $*"
echo "$INFO"
# the versions next to the checkpoints (train.py needs <config>/run itself not to exist unless --resume)
mkdir -p $LL/outputs/checkpoints/$CFG
echo "$INFO" >> $LL/outputs/checkpoints/$CFG/run_versions.txt
CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m contextflow.train --config $CFG --exp_name run --fsdp_devices 4 "$@"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
