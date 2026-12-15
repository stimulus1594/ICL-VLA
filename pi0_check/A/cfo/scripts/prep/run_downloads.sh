#!/bin/bash
# Background download of the official ContextFlow checkpoints (run1 first; run2, run3 for run-to-run variation).
set -u
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
export TMPDIR=$CO/.cache/tmp PYTHONDONTWRITEBYTECODE=1
PY=/high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python
for run in ContextFlow/ContextFlow_run1/19999 ContextFlow/ContextFlow_run2/19999 ContextFlow/ContextFlow_run3/19999; do
  echo "$(date -u '+%F %T') start $run"
  $PY $CO/scripts/prep/dl_checkpoint.py $run || echo "$(date -u '+%F %T') FAILED $run"
  echo "$(date -u '+%F %T') end $run"
done
echo "$(date -u '+%F %T') all downloads done"
