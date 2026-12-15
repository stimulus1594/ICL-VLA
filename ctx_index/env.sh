# Environment of ctx_index (GOAL.md section 2) (source this file). Copied from relayout/env.sh; changes:
#  - SHARED_ROOT is the new shared directory /high_perf_store3/evad-autolabeling/fuhu/shared (LIBERO code and assets, models,
#    LeRobot data); the old shared directory (users/fuhu/shared) is not used by any process
#  - PYTHONPATH: ctx_index/code (clone of relayout/code at 91e63f02c82c, branch ctx_index), ctx_index/code/ci_site (stand-in
#    numpydantic.meta, see ci_site/sitecustomize.py), our openpi (icl/openpi: src and packages/openpi-client/src, read
#    only), LIBERO of the new shared directory, ctx_index/layout_lib/lib (clone of layout_test at tag layout_m1) and
#    embodied_icl (eicl.cf_colorspace_eval, read only), in this order
#  - LIBERO_CONFIG_PATH: ctx_index/libero_config (its config.yaml points at the new shared directory)
#  - ICL_ROOT (default output root of libero_icl / openpi_icl) is ctx_index, so nothing is written under relayout or icl
#  - CF_ROOT still points at contextflow_pi05 and RL_ROOT at relayout: read only (data, splits, norm stats, checkpoints)
#  - OPENPI_DATA_HOME / TORCH_HOME: the PaliGemma tokenizer and DINOv2 copied from icl/.cache into ctx_index/.cache
#  - caches and temporary files under ctx_index/.cache: TMPDIR, XDG_CACHE_HOME, HF_HOME, HF_DATASETS_CACHE, MPLCONFIGDIR,
#    CUDA_CACHE_PATH, TRITON_CACHE_DIR, PIP_CACHE_DIR and the JAX compilation cache (one directory per host)
#  - CI_AUDIT_OPEN: the open audit of ci_site/sitecustomize.py logs to ctx_index/logs/audit
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CI_ROOT=$ZW_ROOT/ctx_index
export RL_ROOT=$ZW_ROOT/relayout            # read-only: data/ (v9's training data)
export CF_ROOT=$ZW_ROOT/contextflow_pi05    # read-only inputs (data/libero4, data/splits.json, data/norm_stats.json, checkpoints)
export ICL_RO=$ZW_ROOT/icl                  # read-only (openpi code)
export ICL_ROOT=$CI_ROOT                    # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi   # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/evad-autolabeling/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$CI_ROOT/code:$CI_ROOT/code/ci_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$CI_ROOT/layout_lib/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$CI_ROOT/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$CI_ROOT/.cache/openpi   # paligemma_tokenizer.model copied from icl/.cache/openpi (sha256 checked)
export TORCH_HOME=$CI_ROOT/.cache/torch          # DINOv2 ViT-B/14 hub repo and weights copied from icl/.cache/torch
_CI_HOST=$(hostname)
mkdir -p $CI_ROOT/.cache/tmp $CI_ROOT/.cache/jax/$_CI_HOST $CI_ROOT/.cache/huggingface $CI_ROOT/.cache/hf_datasets \
  $CI_ROOT/.cache/matplotlib $CI_ROOT/.cache/nv $CI_ROOT/.cache/triton $CI_ROOT/.cache/pip $CI_ROOT/.cache/xdg
export XDG_CACHE_HOME=$CI_ROOT/.cache/xdg
export TMPDIR=$CI_ROOT/.cache/tmp
export HF_HOME=$CI_ROOT/.cache/huggingface
export HF_DATASETS_CACHE=$CI_ROOT/.cache/hf_datasets
export HF_LEROBOT_HOME=$CI_ROOT/.cache/huggingface/lerobot   # never ~/.cache/huggingface/lerobot (links to the old directory)
export JAX_COMPILATION_CACHE_DIR=$CI_ROOT/.cache/jax/$_CI_HOST
export MPLCONFIGDIR=$CI_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$CI_ROOT/.cache/nv
export TRITON_CACHE_DIR=$CI_ROOT/.cache/triton
export PIP_CACHE_DIR=$CI_ROOT/.cache/pip
# robosuite's numba functions (cache=True) would otherwise probe / write their cache in site-packages/robosuite/utils/__pycache__
mkdir -p $CI_ROOT/.cache/numba
export NUMBA_CACHE_DIR=$CI_ROOT/.cache/numba
unset _CI_HOST
# open audit of ci_site/sitecustomize.py: files of the old shared directory, writes outside ctx_index (log only on hits)
mkdir -p $CI_ROOT/logs/audit
export CI_AUDIT_OPEN=$CI_ROOT/logs/audit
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
