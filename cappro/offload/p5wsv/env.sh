# Environment for the cappro offload run on p5wsv (GOAL_offload.md 3, role B, cappro_l36_nocap); source this file.
# Copied from $CP_ROOT/env.sh with the two changes of GOAL_offload.md 3:
#   1. every $CP_ROOT/code in PYTHONPATH and ICL_CODE is $OF_ROOT/code (the clone of $CP_ROOT/code at tag cappro_m3),
#      including cappro_site and third_party/openpi;
#   2. JAX_COMPILATION_CACHE_DIR, TMPDIR, XDG_CACHE_HOME, CUDA_CACHE_PATH, MPLCONFIGDIR are under $OF_ROOT/.cache/,
#      not shared with the other machines (the mkdir line only creates those; $CP_ROOT/.cache/openpi and huggingface
#      already exist and are only read).
# CP_ROOT is unchanged, so data, checkpoints and results stay under $CP_ROOT; OPENPI_DATA_HOME and HF_HOME still point to
# $CP_ROOT/.cache (read-only use).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CF_ROOT=$ZW_ROOT/contextflow_pi05      # read-only
export VID_ROOT=$ZW_ROOT/video_icl            # read-only
export CP_ROOT=$ZW_ROOT/cappro
export OF_ROOT=$CP_ROOT/offload/p5wsv         # this machine's offload directory
export EGO_ROOT=$ZW_ROOT/embodied_icl/data/LIBERO-Ego   # read-only
export ICL_RO=$ZW_ROOT/icl                    # read-only
export ICL_ROOT=$CP_ROOT                      # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi     # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$OF_ROOT/code/third_party/openpi
# $OF_ROOT/code/cappro_site holds sitecustomize.py, which stops numpydantic from rewriting a file in the conda env on import
export PYTHONPATH=$OF_ROOT/code:$OF_ROOT/code/cappro_site:$ICL_CODE/src:$ICL_RO/openpi/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $OF_ROOT/.cache/tmp $OF_ROOT/.cache/jax $OF_ROOT/.cache/matplotlib $OF_ROOT/.cache/nv
export XDG_CACHE_HOME=$OF_ROOT/.cache
export TMPDIR=$OF_ROOT/.cache/tmp
export JAX_COMPILATION_CACHE_DIR=$OF_ROOT/.cache/jax
export MPLCONFIGDIR=$OF_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$OF_ROOT/.cache/nv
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
