# Environment of vlm_critic B (vlm_critic/GOAL.md section 5): training, inference and scoring (source this file).
# Everything (envs, caches, temp files, models) lives under vlm_critic/B; read-only inputs are vlm_critic/A,
# critic, pi0_check, embodied_icl, junjie_data and shared.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export VC_ROOT=$ZW_ROOT/vlm_critic
export VA_ROOT=$VC_ROOT/A          # read only
export VB_ROOT=$VC_ROOT/B
export VB_ENV=$VB_ROOT/envs/train
export VB_MODELS=$VB_ROOT/models
_VB_HOST=$(hostname)
mkdir -p $VB_ROOT/.cache/tmp $VB_ROOT/.cache/huggingface $VB_ROOT/.cache/hf_datasets $VB_ROOT/.cache/matplotlib \
  $VB_ROOT/.cache/nv $VB_ROOT/.cache/torch $VB_ROOT/.cache/triton $VB_ROOT/.cache/pip $VB_ROOT/.cache/uv \
  $VB_ROOT/.cache/torchinductor $VB_ROOT/.cache/vllm $VB_ROOT/.cache/xdg $VB_ROOT/.cache/flashinfer
export XDG_CACHE_HOME=$VB_ROOT/.cache/xdg
export TMPDIR=$VB_ROOT/.cache/tmp
export HF_HOME=$VB_ROOT/.cache/huggingface
export HF_DATASETS_CACHE=$VB_ROOT/.cache/hf_datasets
export MPLCONFIGDIR=$VB_ROOT/.cache/matplotlib
export CUDA_CACHE_PATH=$VB_ROOT/.cache/nv
export TORCH_HOME=$VB_ROOT/.cache/torch
export TRITON_CACHE_DIR=$VB_ROOT/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$VB_ROOT/.cache/torchinductor
export VLLM_CACHE_ROOT=$VB_ROOT/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$VB_ROOT/.cache/flashinfer
export PIP_CACHE_DIR=$VB_ROOT/.cache/pip
export UV_CACHE_DIR=$VB_ROOT/.cache/uv
export UV_PYTHON_INSTALL_DIR=$VB_ROOT/envs/uv_python
unset _VB_HOST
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
export no_proxy=127.0.0.1,localhost,0.0.0.0,.ivolces.com
export NO_PROXY=$no_proxy
if [ -x $VB_ENV/bin/python ]; then
  export VIRTUAL_ENV=$VB_ENV
  export PATH=$VB_ENV/bin:$PATH
fi
export PYTHONPATH=$VB_ROOT/vc_code:$VB_ROOT/code${PYTHONPATH:+:$PYTHONPATH}
