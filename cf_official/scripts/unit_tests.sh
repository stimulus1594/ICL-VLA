#!/bin/bash
# M1 unit tests (GOAL.md section 5). Parts run at once:
#   server_demo  server env, CPU, no model           tests/test_server_demo.py
#   perturb      our client env, CPU                  tests/test_perturb_none.py (layout_lib's sim case)
#   client       our client env + official client env, EGL on GPU $GPU_CLIENT   tests/test_client.py
#   server_gpu   server env, model on GPU $GPU_SERVER  tests/test_server_gpu.py
# Logs logs/m1/unit_<part>.log; exit 0 only if all four pass.
# Start: setsid nohup bash $CO/scripts/unit_tests.sh >> $CO/logs/m1/unit_tests.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
L=$CO/logs/m1
mkdir -p $L
GPU_SERVER=${GPU_SERVER:-0}; GPU_CLIENT=${GPU_CLIENT:-1}
echo "$(date -u '+%F %T') $(hostname) unit tests at CO $(git -C $CO describe --tags --always --dirty)"
( source $CO/env_server.sh; export PYTHONPATH=$CO/lib:$PYTHONPATH JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=; cd $CO
  $SERVER_PY -m pytest -s -p no:cacheprovider tests/test_server_demo.py ) > $L/unit_server_demo.log 2>&1 &
P1=$!
( source $CO/env_client.sh; cd $CO; python -m pytest -s -p no:cacheprovider tests/test_perturb_none.py ) > $L/unit_perturb.log 2>&1 &
P2=$!
( source $CO/env_client.sh; cd $CO; TEST_GPU=$GPU_CLIENT python -m pytest -s -p no:cacheprovider tests/test_client.py ) > $L/unit_client.log 2>&1 &
P3=$!
( source $CO/env_server.sh; export PYTHONPATH=$CO/lib:$PYTHONPATH; cd $CO
  TEST_GPU=$GPU_SERVER $SERVER_PY -m pytest -s -p no:cacheprovider tests/test_server_gpu.py ) > $L/unit_server_gpu.log 2>&1 &
P4=$!
rc=0
for x in "server_demo $P1" "perturb $P2" "client $P3" "server_gpu $P4"; do
  set -- $x; wait $2; r=$?; echo "$(date -u '+%F %T') $1 exit $r: $(grep -E '^(=+ .* (passed|failed|error).* =+|FAILED|ERROR)' $L/unit_$1.log | tail -3 | tr '\n' ' ')"
  [ $r -eq 0 ] || rc=1
done
echo "$(date -u '+%F %T') unit tests done, rc $rc"
exit $rc
