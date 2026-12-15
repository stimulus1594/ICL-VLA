# Environment of vlm_critic A (vlm_critic/GOAL.md 4.2): the policy rollouts and the vc package (source this file).
# Copied from pi0_check/B/env.sh; changes:
#  - PYTHONPATH: vlm_critic/A/clones/pb_code (clone of pi0_check/B/code at tag pc_b_m1), vlm_critic/A/code/va_site (copy
#    of pi0_check/B/lib/pb_site/sitecustomize.py: keeps numpydantic from rewriting a file in the conda env), our openpi
#    (icl/openpi: src and packages/openpi-client/src), shared LIBERO, vlm_critic/A/clones/layout_lib/lib (clone of
#    layout_test at tag layout_m1), embodied_icl (eicl: StepLabeler and the texture colour fix; read only, not a git
#    repository), $VC_CODE (default vlm_critic/A/code: vc package, recorder) and vlm_critic/A/clones/critic/lib (critic at 92526ba), in this
#    order
#  - ICL_ROOT (default output root of libero_icl / openpi_icl) and PB_ROOT (default output root of contextflow) are
#    vlm_critic/A, so nothing is written under pi0_check or contextflow_pi05
#  - CF_ROOT still points at contextflow_pi05 (read only: B0 checkpoints, norm stats)
#  - caches under vlm_critic/A/.cache: TMPDIR, XDG_CACHE_HOME, HF_HOME, HF_DATASETS_CACHE, MPLCONFIGDIR, CUDA_CACHE_PATH,
#    TORCH_HOME, TRITON_CACHE_DIR, PIP_CACHE_DIR, UV_CACHE_DIR and the JAX compilation cache (one directory per host)
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export VC_ROOT=$ZW_ROOT/vlm_critic
export VA_ROOT=$VC_ROOT/A
export PC_ROOT=$ZW_ROOT/pi0_check          # read-only
export PB_RO=$PC_ROOT/B                    # read-only: pi0_check B results and checkpoints
export PB_ROOT=$VA_ROOT                    # default output root of contextflow (nothing is trained here)
export CF_ROOT=$ZW_ROOT/contextflow_pi05   # read-only (B0 checkpoints, data/norm_stats.json)
export ICL_RO=$ZW_ROOT/icl                 # read-only
export ICL_ROOT=$VA_ROOT                   # default outputs of libero_icl / openpi_icl go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi  # read-only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared   # read-only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export VC_CODE=${VC_CODE:-$VA_ROOT/code}   # the rollouts run from a frozen clone of this repository (scripts/eval_cell.sh)
export PYTHONPATH=$VA_ROOT/clones/pb_code:$VC_CODE/va_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$VA_ROOT/clones/layout_lib/lib:$ZW_ROOT/embodied_icl:$VC_CODE:$VA_ROOT/clones/critic/lib
export LIBERO_ROOT=$SHARED_ROOT/libero/LIBERO
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi   # read only: the PaliGemma tokenizer (already there, no download)
_VA_HOST=$(hostname)
mkdir -p $VA_ROOT/.cache/tmp $VA_ROOT/.cache/jax/$_VA_HOST $VA_ROOT/.cache/huggingface $VA_ROOT/.cache/hf_datasets \
  $VA_ROOT/.cache/matplotlib $VA_ROOT/.cache/nv $VA_ROOT/.cache/torch $VA_ROOT/.cache/triton $VA_ROOT/.cache/pip \
  $VA_ROOT/.cache/uv
export XDG_CACHE_HOME=$VA_ROOT/.cache
export TMPDIR=$VA_ROOT/.cache/tmp
export HF_HOME=$VA_ROOT/.cache/huggingface
export HF_DATASETS_CACHE=$VA_ROOT/.cache/hf_datasets
export JAX_COMPILATION_CACHE_DIR=$VA_ROOT/.cache/jax/$_VA_HOST
export MPLCONFIGDIR=$VA_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$VA_ROOT/.cache/nv
export TORCH_HOME=$VA_ROOT/.cache/torch
export TRITON_CACHE_DIR=$VA_ROOT/.cache/triton
export PIP_CACHE_DIR=$VA_ROOT/.cache/pip
export UV_CACHE_DIR=$VA_ROOT/.cache/uv
unset _VA_HOST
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
