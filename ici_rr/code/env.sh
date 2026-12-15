# Environment of ici_vla (GOAL.md section 2; source this file). Everything this task writes lives under $IV:
# envs, models, caches, temporary files, outputs and logs. Read-only inputs: the LeRobot LIBERO data ($LR), the LIBERO
# code and assets under $SH (the new shared directory; the old /high_perf_store3/users/fuhu/shared is never used),
# conda_envs/openpi (evaluation client only, nothing is installed into it), icl/openpi (openpi_client),
# embodied_icl (eicl.cf_colorspace_eval, eicl.libero_subtasks), cf_official (openpi-client websocket code).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export IV=$ZW_ROOT/ici_rr/code
export IV_ROOT=$IV
export SH=/high_perf_store3/evad-autolabeling/fuhu/shared          # read only
export SHARED_ROOT=$SH
export LR=/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot   # read only (not the ~/.cache symlink)
export IV_MODELS=$IV/models
export IV_VLM_ENV=$IV/envs/vlm
export LIBERO_CONFIG_PATH=$IV/libero_config
_IV_HOST=$(hostname)
mkdir -p $IV/.cache/tmp $IV/.cache/xdg $IV/.cache/huggingface $IV/.cache/hf_datasets $IV/.cache/matplotlib \
  $IV/.cache/nv $IV/.cache/torch $IV/.cache/triton $IV/.cache/pip $IV/.cache/uv $IV/.cache/torchinductor \
  $IV/.cache/vllm $IV/.cache/flashinfer $IV/.cache/jax/$_IV_HOST $IV/.cache/xdg/torch/kernels
export XDG_CACHE_HOME=$IV/.cache/xdg
export TMPDIR=$IV/.cache/tmp
export HF_HOME=$IV/.cache/huggingface
export HF_DATASETS_CACHE=$IV/.cache/hf_datasets
export HF_LEROBOT_HOME=$IV/.cache/huggingface/lerobot
export MPLCONFIGDIR=$IV/.cache/matplotlib
export CUDA_CACHE_PATH=$IV/.cache/nv
export TORCH_HOME=$IV/.cache/torch
export TRITON_CACHE_DIR=$IV/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$IV/.cache/torchinductor
export VLLM_CACHE_ROOT=$IV/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$IV/.cache/flashinfer
export PIP_CACHE_DIR=$IV/.cache/pip
export UV_CACHE_DIR=$IV/.cache/uv
export UV_PYTHON_INSTALL_DIR=$IV/envs/uv_python
export JAX_COMPILATION_CACHE_DIR=$IV/.cache/jax/$_IV_HOST
unset _IV_HOST
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export no_proxy=127.0.0.1,localhost,0.0.0.0,.ivolces.com
export NO_PROXY=$no_proxy
export PYTHONPATH=$IV${PYTHONPATH:+:$PYTHONPATH}
