#!/bin/bash
# E7.1 M1: CPU unit tests of the model code (code_cf branch e71): pytest contextflow/tests (the original tests and
# test_e71.py). Arguments are passed to pytest (default: the whole contextflow/tests).
# Start: setsid nohup bash $LL/scripts/e71_cf_tests.sh >> $LL/logs/e71/m1/cf_tests.log 2>&1 < /dev/null &
# HOME is a new empty directory under $LL/.cache for every run: contextflow.train turns on JAX's persistent
# compilation cache in ~/.cache/jax, and CPU executables loaded from the shared $HOME/.cache/jax gave wrong losses, NaN
# and heap corruption in test_train_debug_e71 (PROGRESS.md, E7.1 M1); a fresh cache compiles everything anew.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
LL=$LL_ROOT
export HOME=$(mktemp -d $LL/.cache/home_cf_tests.XXXXXX)
cd $LL/code_cf
echo "$(date -u '+%F %T') $(hostname) HOME $HOME; code_cf tests at $(git -C $LL/code_cf describe --tags --always --dirty) ($(git -C $LL/code_cf rev-parse --abbrev-ref HEAD)), libero_latent $(git -C $LL describe --tags --always --dirty)"
python -m pytest -s -p no:cacheprovider -q "${@:-contextflow/tests}"
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
