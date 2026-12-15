# Environment of the A trainings and norm-stats runs (pi0_check GOAL.md 3.2; source this file).
# Copied from $CO/env_server.sh with the two required changes:
#   1. every cache / temporary directory is under $PA/.cache: TMPDIR, XDG_CACHE_HOME, HF_DATASETS_CACHE,
#      JAX_COMPILATION_CACHE_DIR=$PA/.cache/jax/<hostname> (the official scripts/train.py sets
#      jax_compilation_cache_dir to ~/.cache/jax itself; lib/pc_train.py redirects that call to this variable);
#   2. JAX_DEFAULT_MATMUL_PRECISION is not set (training uses the official default); WANDB_MODE=disabled.
# Everything else as $CO/env_server.sh:
#   - python: $CO/tools/fallback_env (overlay venv on conda_envs/openpi with lerobot @ 6674e368), used, never changed;
#   - PYTHONPATH: the official code (read only) and $PA/lib (this task's modules; its sitecustomize.py keeps
#     numpydantic from rewriting conda_envs/openpi/.../numpydantic/ndarray.pyi at import time);
#   - OPENPI_DATA_HOME=$ZW/icl/.cache/openpi (PaliGemma tokenizer, read only);
#   - LEROBOT_HOME stays unset: lerobot @ 6674e368 then reads ~/.cache/huggingface/lerobot (the shared dataset, read
#     only, local_files_only=True). HF_LEROBOT_HOME of $CO/env_server.sh is not read by this lerobot version and
#     pointed into $CO/.cache; it is left unset here.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export PA=$ZW_ROOT/pi0_check/A
export SERVER_PY=$CO/tools/fallback_env/bin/python
export TMPDIR=$PA/.cache/tmp XDG_CACHE_HOME=$PA/.cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset JAX_DEFAULT_MATMUL_PRECISION || true
export PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src:$PA/lib
export OPENPI_DATA_HOME=$ZW_ROOT/icl/.cache/openpi
export HF_DATASETS_CACHE=$PA/.cache/hf_datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export WANDB_DIR=$PA/.cache/wandb
export MPLCONFIGDIR=$PA/.cache/matplotlib CUDA_CACHE_PATH=$PA/.cache/nv
export JAX_COMPILATION_CACHE_DIR=$PA/.cache/jax/$(hostname)
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
unset LEROBOT_HOME HF_LEROBOT_HOME || true
mkdir -p $TMPDIR $JAX_COMPILATION_CACHE_DIR $HF_DATASETS_CACHE $WANDB_DIR $MPLCONFIGDIR $CUDA_CACHE_PATH
