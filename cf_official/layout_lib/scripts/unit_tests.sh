#!/bin/bash
# M1 CPU unit tests (GOAL.md section 5): tests/test_layout_eval.py, no rendering, no model, simulation cases in a pool
# of worker processes. Writes logs/m1/unit_plan_stats.json.
# Start: setsid nohup bash $LT/scripts/unit_tests.sh >> $LT/logs/m1/unit_tests.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/layout_test/env_cf.sh
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
LT=$ZW_ROOT/layout_test
cd $LT
echo "$(date -u '+%F %T') $(hostname) unit tests at layout_test $(git -C $LT describe --tags --always --dirty), code_cf $(git -C $LT/code_cf describe --tags --always --dirty)"
python -m pytest -s -p no:cacheprovider tests
rc=$?
echo "$(date -u '+%F %T') exit $rc"
exit $rc
