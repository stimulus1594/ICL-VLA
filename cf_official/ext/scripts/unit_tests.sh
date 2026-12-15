#!/bin/bash
# Extension unit tests (GOAL_EXT.md section 5). PART=noweights (X0: tests/test_ext_noweights.py, client env, CPU, and
# tests/test_ext_server_cpu.py, server env, CPU) or PART=all (X1: also tests/test_ext_gpu.py, server env, GPU $GPU).
# Logs $CO/logs/ext/unit_<test>.log.
# Start: setsid nohup env PART=all bash $EXT/scripts/unit_tests.sh >> $CO/logs/ext/unit_tests.log 2>&1 < /dev/null &
EXT=/high_perf_store3/users/fuhu/zero-wam/cf_official/ext
CO=$(dirname $EXT)
L=$CO/logs/ext
mkdir -p $L
PART=${PART:-noweights}; GPU=${GPU:-0}
echo "$(date -u '+%F %T') $(hostname) unit tests ($PART) at EXT $(git -C $EXT describe --tags --always --dirty), core $(git -C $EXT/core describe --tags --always --dirty)"
( source $EXT/env_ext.sh; cd $EXT; python -m pytest -s -p no:cacheprovider tests/test_ext_noweights.py ) > $L/unit_noweights.log 2>&1 &
P1=$!
( source $EXT/env_ext_server.sh; cd $EXT; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= $SERVER_PY -m pytest -s -p no:cacheprovider tests/test_ext_server_cpu.py ) > $L/unit_server_cpu.log 2>&1 &
P2=$!
jobs="noweights:$P1 server_cpu:$P2"
if [ "$PART" = all ]; then
  ( source $EXT/env_ext_server.sh; cd $EXT; CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 $SERVER_PY -m pytest -s -p no:cacheprovider tests/test_ext_gpu.py ) > $L/unit_gpu.log 2>&1 &
  jobs="$jobs gpu:$!"
fi
rc=0
for j in $jobs; do
  n=${j%%:*}; p=${j##*:}; wait $p; r=$?
  echo "$(date -u '+%F %T') $n exit $r: $(grep -E '^=+ .*(passed|failed|error).* =+' $L/unit_$n.log | tail -1)"
  [ $r -eq 0 ] || rc=1
done
echo "$(date -u '+%F %T') unit tests done, rc $rc"
exit $rc
