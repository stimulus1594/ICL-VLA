# Environment of the zero-shot VLMs of vlm_critic A (GOAL.md 4.2, 4.4): source this file.
# Python 3.11 from uv's standalone builds (vlm_critic/A/envs/pythons), venv vlm_critic/A/envs/${VC_VENV:-vlm}
# (torch with CUDA 12: the driver is 535, CUDA 13 builds do not run here). Nothing outside vlm_critic/A is written:
# every cache and temporary directory is under vlm_critic/A/.cache, models are read from vlm_critic/A/models.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export VC_ROOT=$ZW_ROOT/vlm_critic
export VA_ROOT=$VC_ROOT/A
export VC_CODE=${VC_CODE:-$VA_ROOT/code}
export VC_VENV=${VC_VENV:-vlm}
export VIRTUAL_ENV=$VA_ROOT/envs/$VC_VENV
export PATH=$VIRTUAL_ENV/bin:$VA_ROOT/envs/tools/uv/bin:$PATH
export PYTHONPATH=$VC_CODE${VC_EXTRA_PYTHONPATH:+:$VC_EXTRA_PYTHONPATH}
export VC_MODELS=$VA_ROOT/models
mkdir -p $VA_ROOT/.cache/tmp $VA_ROOT/.cache/huggingface $VA_ROOT/.cache/torch $VA_ROOT/.cache/triton \
  $VA_ROOT/.cache/pip $VA_ROOT/.cache/uv $VA_ROOT/.cache/vllm $VA_ROOT/.cache/nv $VA_ROOT/.cache/matplotlib \
  $VA_ROOT/.cache/flashinfer
export XDG_CACHE_HOME=$VA_ROOT/.cache
export TMPDIR=$VA_ROOT/.cache/tmp
export HF_HOME=$VA_ROOT/.cache/huggingface
export TORCH_HOME=$VA_ROOT/.cache/torch
export TRITON_CACHE_DIR=$VA_ROOT/.cache/triton
export PIP_CACHE_DIR=$VA_ROOT/.cache/pip
export UV_CACHE_DIR=$VA_ROOT/.cache/uv
export UV_PYTHON_INSTALL_DIR=$VA_ROOT/envs/pythons
export UV_PYTHON_PREFERENCE=only-managed
export UV_PYTHON_INSTALL_BIN=0
export VLLM_CACHE_ROOT=$VA_ROOT/.cache/vllm
export VLLM_CONFIG_ROOT=$VA_ROOT/.cache/vllm
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export FLASHINFER_WORKSPACE_BASE=$VA_ROOT/.cache/flashinfer
export CUDA_CACHE_PATH=$VA_ROOT/.cache/nv
export MPLCONFIGDIR=$VA_ROOT/.cache/matplotlib
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1          # set to 0 only for the download step
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
