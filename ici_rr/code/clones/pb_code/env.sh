# Environment for the openpi in-context-learning project.
#
#   source /high_perf_store3/users/fuhu/zero-wam/icl/env.sh          # RICL code base (icl/ricl_openpi, pi0-FAST)
#   source /high_perf_store3/users/fuhu/zero-wam/icl/env.sh openpi   # upstream openpi code base (icl/openpi, pi0.5)
#
# Both code bases share one conda env (conda_envs/openpi, a clone of the spatialforcing-jax env:
# jax 0.5.3, flax 0.10.2, torch 2.7.1+cu126, transformers 4.53.2, robosuite 1.4.1, mujoco 3.8.1).
# The code base is selected through PYTHONPATH; nothing is pip-installed into the env.

export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export ICL_ROOT=$ZW_ROOT/icl
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/evad-autolabeling/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH

case "${1:-ricl}" in
  ricl) export ICL_CODE=$ICL_ROOT/ricl_openpi ;;
  openpi) export ICL_CODE=$ICL_ROOT/openpi ;;
  *) echo "env.sh: unknown code base '$1' (use ricl or openpi)" >&2; return 1 ;;
esac

export PYTHONPATH=$ICL_ROOT:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO

# LIBERO (benchmark files, assets, init states) from the shared checkout; EGL rendering on the GPU.
export LIBERO_CONFIG_PATH=$ICL_ROOT/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# Caches and offline switches. openpi resolves gs://big_vision/paligemma_tokenizer.model to
# $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model (a symlink to the shared tokenizer).
export OPENPI_DATA_HOME=$ICL_ROOT/.cache/openpi
export HF_HOME=$ZW_ROOT/.cache/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
# Line-buffered logs (training loss lines go to stdout).
export PYTHONUNBUFFERED=1

# Local websocket connections must not go through the proxy.
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
