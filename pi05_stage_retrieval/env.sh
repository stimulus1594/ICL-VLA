# Environment of pi05_stage_retrieval (GOAL.md section 2) for the JAX side: pi0.5 training / inference, LIBERO
# evaluation, data preparation. Source this file. Copied from ctx_index/env.sh (not sourced); changes:
#  - every root, cache, temporary file and output is under PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
#  - PYTHONPATH: PSR/code (clone of ctx_index/code at ci_m1 = aed57aa, branch stage_retrieval), PSR/code/psr_site
#    (numpydantic stand-in + open audit), PSR/openpi (clone of icl/openpi at 215abfb: src and packages/openpi-client/src),
#    LIBERO of the new shared directory (read only), PSR/layout_lib/lib (clone of ctx_index/layout_lib at 5d22a59,
#    layout_m1), PSR/vendor (eicl.libero_subtasks / eicl.cf_colorspace_eval copied from embodied_icl, sha256 in
#    vendor/SHA256SUMS), in this order
#  - CF_ROOT points at contextflow_pi05 (read only: data/libero4, data/splits.json, suite_map.json); the trainer's
#    checkpoints, norm stats and JAX cache are set explicitly to PSR by the psr_* configs (code/contextflow/config.py)
#  - the conda env conda_envs/openpi is only used (nothing is installed); the old shared directory is never used
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export PSR=$ZW_ROOT/pi05_stage_retrieval
export PSR_ROOT=$PSR
export CF_ROOT=$ZW_ROOT/contextflow_pi05     # read only
export RL_ROOT=$ZW_ROOT/relayout             # read only (not used by the psr configs)
export ICL_ROOT=$PSR/.cache/icl_root         # default output root of libero_icl / openpi_icl (nothing expected)
export ICL_ENV=$ZW_ROOT/conda_envs/openpi    # read only, nothing is installed into it
export SHARED_ROOT=/high_perf_store3/evad-autolabeling/fuhu/shared   # read only
export SH=$SHARED_ROOT
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$PSR/openpi
export PYTHONPATH=$PSR/code:$PSR/code/psr_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$PSR/layout_lib/lib:$PSR/vendor
export LIBERO_CONFIG_PATH=$PSR/libero_config
export LIBERO_ROOT=$SHARED_ROOT/libero/LIBERO
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$PSR/.cache/openpi   # paligemma_tokenizer.model copied from ctx_index/.cache/openpi (sha256 8986bb4f)
_PSR_HOST=$(hostname)
mkdir -p $PSR/.cache/tmp $PSR/.cache/jax/$_PSR_HOST $PSR/.cache/huggingface $PSR/.cache/hf_datasets $ICL_ROOT \
  $PSR/.cache/matplotlib $PSR/.cache/nv $PSR/.cache/triton $PSR/.cache/pip $PSR/.cache/xdg $PSR/.cache/torch \
  $PSR/.cache/numba
export XDG_CACHE_HOME=$PSR/.cache/xdg
export TMPDIR=$PSR/.cache/tmp
export HF_HOME=$PSR/.cache/huggingface
export HF_DATASETS_CACHE=$PSR/.cache/hf_datasets
export HF_LEROBOT_HOME=$PSR/.cache/huggingface/lerobot   # never ~/.cache/huggingface/lerobot (links to the old directory)
export JAX_COMPILATION_CACHE_DIR=$PSR/.cache/jax/$_PSR_HOST
export MPLCONFIGDIR=$PSR/.cache/matplotlib
export CUDA_CACHE_PATH=$PSR/.cache/nv
export TRITON_CACHE_DIR=$PSR/.cache/triton
export TORCH_HOME=$PSR/.cache/torch
export PIP_CACHE_DIR=$PSR/.cache/pip
export NUMBA_CACHE_DIR=$PSR/.cache/numba
unset _PSR_HOST
# open audit of psr_site/sitecustomize.py: files of the old shared directory, writes outside PSR (log only on hits)
mkdir -p $PSR/logs/audit
export PSR_AUDIT_OPEN=$PSR/logs/audit
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
