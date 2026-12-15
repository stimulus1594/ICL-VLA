#!/bin/bash
# M1 CPU unit tests: the existing contextflow tests plus contextflow/tests/test_demo_swap.py.
# Start: setsid nohup bash $SW/scripts/unit_tests.sh >> $SW/logs/unit_tests.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/demo_swap/env.sh
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
cd $SW_ROOT/code
echo "$(date -u '+%F %T') $(hostname) unit tests at $(git -C $SW_ROOT/code describe --tags --always --dirty)"
python -m pytest -s -p no:cacheprovider contextflow/tests
echo "$(date -u '+%F %T') exit $?"
