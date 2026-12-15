# Environment for the cappro offload run on d9r42 (role A, pi05lora_l36; cappro/GOAL_offload.md 3). Copied from
# $CP/env.sh with the two changes GOAL_offload.md 3 asks for:
#   1. every $CP_ROOT/code in PYTHONPATH and ICL_CODE is replaced by $OF/code, the read-only clone of tag cappro_m3
#      (contextflow, cappro_site, third_party/openpi);
#   2. JAX_COMPILATION_CACHE_DIR, TMPDIR, XDG_CACHE_HOME, CUDA_CACHE_PATH and MPLCONFIGDIR live under $OF/.cache/,
#      not shared with other machines (the mkdir line creates only these).
# CP_ROOT is unchanged, so data, checkpoints and results stay under $CP. OPENPI_DATA_HOME and HF_HOME still point at
# $CP/.cache (read-only use).
#
# Original header of $CP/env.sh:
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
export OF=$CP_ROOT/offload/d9r42              # this session's directory (code clone, caches, logs)
export EGO_ROOT=$ZW_ROOT/embodied_icl/data/LIBERO-Ego   # read-only
export ICL_RO=$ZW_ROOT/icl                    # read-only
export ICL_ROOT=$CP_ROOT                      # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi     # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$OF/code/third_party/openpi
# $OF/code/cappro_site holds sitecustomize.py, which stops numpydantic from rewriting a file in the conda env on import
export PYTHONPATH=$OF/code:$OF/code/cappro_site:$ICL_CODE/src:$ICL_RO/openpi/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $OF/.cache/tmp $OF/.cache/jax $OF/.cache/matplotlib $OF/.cache/nv
export XDG_CACHE_HOME=$OF/.cache
export TMPDIR=$OF/.cache/tmp
export JAX_COMPILATION_CACHE_DIR=$OF/.cache/jax
export MPLCONFIGDIR=$OF/.cache/matplotlib
export CUDA_CACHE_PATH=$OF/.cache/nv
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
