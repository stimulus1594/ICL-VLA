# Environment for pi0_check C (pi0_check/GOAL_C.md 3.1); source this file. Copied from pi0_check/B/env.sh; changes:
#  - PB_ROOT (default output root of contextflow: checkpoints, logs, reports; also where pc_b0_32 reads data/splits.json)
#    and ICL_ROOT (default output root of libero_icl / openpi_icl) are pi0_check/C, so nothing is written under
#    contextflow_pi05 or pi0_check/B
#  - PYTHONPATH: pi0_check/C/code (clone of pi0_check/B/code, branch pi0_check_c from tag pc_b_m1), pi0_check/C/lib/pb_site
#    (copied from pi0_check/B/lib/pb_site: its sitecustomize.py stops numpydantic from rewriting numpydantic/ndarray.pyi in
#    the conda env on import), our openpi (icl/openpi: src and packages/openpi-client/src), shared LIBERO,
#    pi0_check/C/layout_lib/lib (clone of layout_test at tag layout_m1, read only) and embodied_icl
#    (eicl.cf_colorspace_eval), in this order
#  - CF_ROOT still points at contextflow_pi05: its data (libero4), norm stats and the B0 checkpoints are only read
#  - caches under pi0_check/C/.cache: TMPDIR, XDG_CACHE_HOME, HF_HOME, HF_DATASETS_CACHE, MPLCONFIGDIR, CUDA_CACHE_PATH and
#    the JAX compilation cache (one directory per host)
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export PC_ROOT=$ZW_ROOT/pi0_check
export PCC_ROOT=$PC_ROOT/C
export PB_ROOT=$PCC_ROOT                   # contextflow's default output root (and data/splits.json of pc_b0_32)
export CF_ROOT=$ZW_ROOT/contextflow_pi05   # read-only inputs (data/libero4, data/norm_stats.json, B0 checkpoints)
export ICL_RO=$ZW_ROOT/icl                 # read-only
export ICL_ROOT=$PCC_ROOT                  # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi  # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$PCC_ROOT/code:$PCC_ROOT/lib/pb_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$PCC_ROOT/layout_lib/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi   # read only: the PaliGemma tokenizer (already there, mode 777, no download)
_PCC_HOST=$(hostname)
mkdir -p $PCC_ROOT/.cache/tmp $PCC_ROOT/.cache/jax/$_PCC_HOST $PCC_ROOT/.cache/huggingface $PCC_ROOT/.cache/hf_datasets \
  $PCC_ROOT/.cache/matplotlib $PCC_ROOT/.cache/nv
export XDG_CACHE_HOME=$PCC_ROOT/.cache
export TMPDIR=$PCC_ROOT/.cache/tmp
export HF_HOME=$PCC_ROOT/.cache/huggingface
export HF_DATASETS_CACHE=$PCC_ROOT/.cache/hf_datasets
export JAX_COMPILATION_CACHE_DIR=$PCC_ROOT/.cache/jax/$_PCC_HOST
export MPLCONFIGDIR=$PCC_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$PCC_ROOT/.cache/nv
unset _PCC_HOST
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
