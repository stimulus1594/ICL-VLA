#!/bin/bash
# CPU-only load + one-inference check of the official ContextFlow checkpoints (no GPU on this host may be used).
# lerobot raises an error if LEROBOT_HOME is set, so only HF_LEROBOT_HOME is used. It points to a private root
# ($CO/.cache/lerobot): meta/ is a copy, data/ a symlink to the shared dataset, so nothing is written into shared.
set -eu
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
mkdir -p $CO/.cache/tmp $CO/.cache/hf_datasets $CO/logs/prep
export TMPDIR=$CO/.cache/tmp XDG_CACHE_HOME=$CO/.cache PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= JAX_DEFAULT_MATMUL_PRECISION=float32
export PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src
export OPENPI_DATA_HOME=/high_perf_store3/users/fuhu/zero-wam/icl/.cache/openpi
export HF_LEROBOT_HOME=$CO/.cache/lerobot
export HF_DATASETS_CACHE=$CO/.cache/hf_datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
unset LEROBOT_HOME || true
cd $CO/.cache/tmp
exec $CO/tools/fallback_env/bin/python $CO/scripts/prep/cpu_load_test.py "$@"
