# Environment for the critic task (source this file). Copied from contextflow_pi05/env.sh:
# the first PYTHONPATH entry is critic/code_cf (clone of contextflow_pi05/code at demo_swap_m1), critic/lib is appended.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CR_ROOT=$ZW_ROOT/critic
export CF_ROOT=$ZW_ROOT/contextflow_pi05     # read-only
export ICL_RO=$ZW_ROOT/icl                   # read-only
export ICL_ROOT=$CR_ROOT                     # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$CR_ROOT/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$CR_ROOT/lib
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$CR_ROOT/.cache/openpi   # was $ICL_RO/.cache/openpi (read-only)
export HF_HOME=$CR_ROOT/.cache/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
# critic-specific: no .pyc files, caches and temp files under critic/.cache
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$CR_ROOT/.cache
export TMPDIR=$CR_ROOT/.cache/tmp
export MPLCONFIGDIR=$CR_ROOT/.cache/matplotlib
export TORCH_HOME=$CR_ROOT/.cache/torch
export TRITON_CACHE_DIR=$CR_ROOT/.cache/triton
export JAX_COMPILATION_CACHE_DIR=$CR_ROOT/.cache/jax
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR"
# data (read-only)
export CR_HDF5=$SHARED_ROOT/datasets/libero_original_hdf5
export CR_SUBTASKS=$ZW_ROOT/embodied_icl/outputs/subtasks/libero_raw
export CR_JD=/high_perf_store3/evad-autolabeling/junjie_data
export CR_GX=$CR_JD/gxllll/libero_failure
export CR_MH=$CR_JD/Minhao-VWM-metrics/libero-branch-rollouts/c2_branches
export CR_PI05=$SHARED_ROOT/models/pi05_base/params
