# Environment for the cappro project (source this file). Copied from video_icl/env.sh with three changes (GOAL.md 3.1):
#   1. PYTHONPATH starts with $CP_ROOT/code (the cappro branch of the contextflow code);
#   2. the openpi sources are the merged tree $CP_ROOT/code/third_party/openpi/src
#      (upstream icl/openpi @ 215abfb, overwritten by the CapPro release files; manifest in PROGRESS.md);
#   3. PYTHONPATH still ends with $ZW_ROOT/embodied_icl (eicl.cf_colorspace_eval, the texture colour fix).
# Plus the GOAL.md 2 rules: no bytecode files, caches and temp files under $CP_ROOT/.cache (XDG_CACHE_HOME, TMPDIR,
# the JAX compilation cache, OPENPI_DATA_HOME, HF_HOME), ICL_ROOT (default output root) = $CP_ROOT, so that nothing
# defaults to a read-only directory, and the sitecustomize.py in $CP_ROOT/code/cappro_site (second PYTHONPATH entry).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CF_ROOT=$ZW_ROOT/contextflow_pi05      # read-only
export VID_ROOT=$ZW_ROOT/video_icl            # read-only
export CP_ROOT=$ZW_ROOT/cappro
export EGO_ROOT=$ZW_ROOT/embodied_icl/data/LIBERO-Ego   # read-only
export ICL_RO=$ZW_ROOT/icl                    # read-only
export ICL_ROOT=$CP_ROOT                      # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi     # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$CP_ROOT/code/third_party/openpi
# $CP_ROOT/code/cappro_site holds sitecustomize.py, which stops numpydantic from rewriting a file in the conda env on import
export PYTHONPATH=$CP_ROOT/code:$CP_ROOT/code/cappro_site:$ICL_CODE/src:$ICL_RO/openpi/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $CP_ROOT/.cache/tmp $CP_ROOT/.cache/jax $CP_ROOT/.cache/openpi $CP_ROOT/.cache/huggingface $CP_ROOT/.cache/matplotlib $CP_ROOT/.cache/nv
export XDG_CACHE_HOME=$CP_ROOT/.cache
export TMPDIR=$CP_ROOT/.cache/tmp
export JAX_COMPILATION_CACHE_DIR=$CP_ROOT/.cache/jax
export MPLCONFIGDIR=$CP_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$CP_ROOT/.cache/nv
export OPENPI_DATA_HOME=$CP_ROOT/.cache/openpi
export HF_HOME=$CP_ROOT/.cache/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
