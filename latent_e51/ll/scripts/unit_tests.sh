#!/bin/bash
# M1 CPU unit tests (GOAL.md section 4.4): tests/ (retry_stats against the RoboTwin numbers, latent L1 / L2, the
# multi_attempt runner on a fake env and on LIBERO envs without cameras). No rendering, no model, no GPU.
# Start: setsid nohup bash $LL/scripts/unit_tests.sh >> $LL/logs/m1/unit_tests.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
LL=$LL_ROOT
cd $LL/tests
echo "$(date -u '+%F %T') $(hostname) unit tests at libero_latent $(git -C $LL describe --tags --always --dirty), code_cf $(git -C $LL/code_cf describe --tags --always --dirty)"
python -m pytest -s -p no:cacheprovider -q "${@:-.}"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
