#!/bin/bash
# Overlay venv on top of conda_envs/openpi (system site packages). `uv sync` through the proxy is too slow
# (PyPI ~50 KB/s), so only the packages the official code needs to import are added; jax 0.5.3, orbax 0.11.13 and
# transformers 4.53.2 come from the base env instead of the lock's 0.5.0 / 0.11.1 / 4.48.1 (recorded in PROGRESS.md).
set -eu
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
export TMPDIR=$CO/.cache/tmp PIP_CACHE_DIR=$CO/.cache/pip PYTHONDONTWRITEBYTECODE=1 PIP_DEFAULT_TIMEOUT=300
echo "$(date -u '+%F %T') start (minimal)"
$CO/tools/fallback_env/bin/pip install -q -i https://mirrors.aliyun.com/pypi/simple "s3fs==2024.9.0" "types-boto3[boto3,s3]==1.35.81"
echo "$(date -u '+%F %T') done"
