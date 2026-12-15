#!/bin/bash
# CPU tests of GOAL_C.md 3.3: the new test_pi0_check_c.py, then test_pi0_check.py -k b0_unchanged
PCC=/high_perf_store3/users/fuhu/zero-wam/pi0_check/C
source $PCC/env.sh
cd $PCC/code
echo "$(date -u '+%F %T') $(hostname) code $(git -C $PCC/code describe --tags --always --dirty), test file status: $(git -C $PCC/code status --short contextflow/tests/test_pi0_check_c.py)"
JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s -v contextflow/tests/test_pi0_check_c.py > $PCC/outputs/report/tests_c.log 2>&1
rc=$?; echo "$(date -u '+%F %T') test_pi0_check_c.py exit $rc"
JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s -v contextflow/tests/test_pi0_check.py -k b0_unchanged > $PCC/outputs/report/tests_b0_unchanged.log 2>&1
rc=$?; echo "$(date -u '+%F %T') test_pi0_check.py -k b0_unchanged exit $rc"
