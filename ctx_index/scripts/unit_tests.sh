#!/bin/bash
# CPU unit tests of the clone (ctx_index tests and the existing contextflow / relayout tests).
# Start: setsid nohup bash $CI/scripts/unit_tests.sh >> $CI/logs/m1/unit_tests.log 2>&1 < /dev/null &
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
source $CI/env.sh
cd $CI/code
echo "$(date -u '+%F %T') $(hostname) unit tests, code $(git -C $CI/code describe --tags --always --dirty)"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m pytest -q -p no:cacheprovider -W ignore contextflow/tests/test_ctx_index.py \
  contextflow/tests/test_contextflow.py relayout/tests/test_data.py 2>&1 | tail -n 15
echo "$(date -u '+%F %T') unit tests done"
