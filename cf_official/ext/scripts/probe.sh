#!/bin/bash
# Offline probe (GOAL_EXT.md section 5): lib/probe_official.py for RUN (default run1) on GPU G (default 1).
# Writes $CO/outputs/eval/ext/probe/official.{json,txt} (run1) or official_<run>.{json,txt}; log $CO/logs/ext/probe_<run>.log.
# Start: setsid nohup bash $EXT/scripts/probe.sh [RUN] [GPU] >> $CO/logs/ext/probe.log 2>&1 < /dev/null &
EXT=/high_perf_store3/users/fuhu/zero-wam/cf_official/ext
CO=$(dirname $EXT)
RUN=${1:-run1}; G=${2:-1}
OUT=$CO/outputs/eval/ext/probe/official$([ $RUN = run1 ] || echo _$RUN)
source $EXT/env_ext_server.sh
mkdir -p $EXT/.cache/tmp/probe_$RUN $(dirname $OUT); cd $EXT/.cache/tmp/probe_$RUN
echo "$(date -u '+%F %T') $(hostname) probe $RUN on GPU $G, EXT $(git -C $EXT describe --tags --always --dirty)"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 CUDA_VISIBLE_DEVICES=$G $SERVER_PY -m probe_official --run $RUN --out $OUT > $CO/logs/ext/probe_$RUN.log 2>&1
rc=$?
echo "$(date -u '+%F %T') probe $RUN exit $rc"
exit $rc
