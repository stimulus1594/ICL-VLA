# Environment of the A policy servers (pi0_check GOAL.md 3.6; source this file). Copied from $CO/env_server.sh with the
# caches moved to $PA/.cache (TMPDIR, XDG_CACHE_HOME, HF_DATASETS_CACHE, JAX_COMPILATION_CACHE_DIR per host) and $PA/lib
# appended to PYTHONPATH (lib/pc_serve.py; its sitecustomize.py keeps numpydantic from rewriting the conda env's
# numpydantic/ndarray.pyi). Everything else as $CO/env_server.sh, including JAX_DEFAULT_MATMUL_PRECISION=float32
# (the policy itself is built by the official create_trained_policy, which restores the parameters in bfloat16).
#   - LEROBOT_HOME stays unset (lerobot @ 6674e368 then reads ~/.cache/huggingface/lerobot, read only); HF_LEROBOT_HOME
#     of $CO/env_server.sh pointed into $CO/.cache and is not read by this lerobot version: left unset.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export PA=$ZW_ROOT/pi0_check/A
export SERVER_PY=$CO/tools/fallback_env/bin/python
export TMPDIR=$PA/.cache/tmp XDG_CACHE_HOME=$PA/.cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export JAX_DEFAULT_MATMUL_PRECISION=float32
export PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src:$PA/lib
export OPENPI_DATA_HOME=$ZW_ROOT/icl/.cache/openpi
export HF_DATASETS_CACHE=$PA/.cache/hf_datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export MPLCONFIGDIR=$PA/.cache/matplotlib CUDA_CACHE_PATH=$PA/.cache/nv
export JAX_COMPILATION_CACHE_DIR=$PA/.cache/jax/$(hostname)
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
unset LEROBOT_HOME HF_LEROBOT_HOME || true
mkdir -p $TMPDIR $JAX_COMPILATION_CACHE_DIR $MPLCONFIGDIR $CUDA_CACHE_PATH
