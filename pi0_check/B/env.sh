# Environment for pi0_check B (pi0_check/GOAL.md 4.1); source this file. Copied from relayout/env.sh; changes:
#  - PYTHONPATH: pi0_check/B/code (clone of contextflow_pi05/code, branch pi0_check), our openpi (icl/openpi: src and
#    packages/openpi-client/src), shared LIBERO, pi0_check/B/layout_lib/lib (clone of layout_test at tag layout_m1,
#    read only) and embodied_icl (eicl.cf_colorspace_eval), in this order; second entry pi0_check/B/lib/pb_site: its
#    sitecustomize.py stops numpydantic from rewriting numpydantic/ndarray.pyi in the conda env on import
#  - ICL_ROOT (default output root of libero_icl / openpi_icl) and PB_ROOT (default output root of contextflow: checkpoints,
#    logs, reports) are pi0_check/B, so nothing is written under contextflow_pi05
#  - CF_ROOT still points at contextflow_pi05: its data (libero4), splits, norm stats and the B0 checkpoints are read only
#  - caches under pi0_check/B/.cache: TMPDIR, XDG_CACHE_HOME, HF_HOME, HF_DATASETS_CACHE, MPLCONFIGDIR, CUDA_CACHE_PATH and
#    the JAX compilation cache (one directory per host)
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export PC_ROOT=$ZW_ROOT/pi0_check
export PB_ROOT=$PC_ROOT/B
export CF_ROOT=$ZW_ROOT/contextflow_pi05   # read-only inputs (data/libero4, data/splits.json, data/norm_stats.json, B0 checkpoints)
export ICL_RO=$ZW_ROOT/icl                 # read-only
export ICL_ROOT=$PB_ROOT                   # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi  # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$PB_ROOT/code:$PB_ROOT/lib/pb_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$PB_ROOT/layout_lib/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi   # read only: the PaliGemma tokenizer (already there, mode 777, no download)
_PB_HOST=$(hostname)
mkdir -p $PB_ROOT/.cache/tmp $PB_ROOT/.cache/jax/$_PB_HOST $PB_ROOT/.cache/huggingface $PB_ROOT/.cache/hf_datasets \
  $PB_ROOT/.cache/matplotlib $PB_ROOT/.cache/nv
export XDG_CACHE_HOME=$PB_ROOT/.cache
export TMPDIR=$PB_ROOT/.cache/tmp
export HF_HOME=$PB_ROOT/.cache/huggingface
export HF_DATASETS_CACHE=$PB_ROOT/.cache/hf_datasets
export JAX_COMPILATION_CACHE_DIR=$PB_ROOT/.cache/jax/$_PB_HOST
export MPLCONFIGDIR=$PB_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$PB_ROOT/.cache/nv
unset _PB_HOST
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
