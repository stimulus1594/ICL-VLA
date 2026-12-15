#!/bin/bash
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
cd $CO
echo "$(date -u '+%F %T') start dl_parallel.py with 2 workers (6 workers gave proxy/SSL errors)" >> logs/prep/downloads.log
export TMPDIR=$CO/.cache/tmp PYTHONDONTWRITEBYTECODE=1
exec /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python scripts/prep/dl_parallel.py --workers 2 \
  ContextFlow/ContextFlow_run1/19999 ContextFlow/ContextFlow_run2/19999 ContextFlow/ContextFlow_run3/19999 >> logs/prep/downloads.log 2>&1
