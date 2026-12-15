# Environment of pi05_stage_retrieval (GOAL.md sections 2 and 7) for the RD-Encoder side: frozen Qwen3-VL-Embedding-2B
# (ici_vla/outputs/retriever/round_1, read only) for the offline encodings and the 127.0.0.1 retriever service.
# Python: ici_vla/envs/vlm (uv venv, Python 3.11, torch 2.10.0, transformers 5.5.4; used read only, nothing is
# installed; PYTHONDONTWRITEBYTECODE keeps it free of __pycache__). No JAX. Source this file.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export PSR=$ZW_ROOT/pi05_stage_retrieval
export PSR_ROOT=$PSR
export CF_ROOT=$ZW_ROOT/contextflow_pi05     # read only
export SHARED_ROOT=/high_perf_store3/evad-autolabeling/fuhu/shared   # read only
export RD_ENV=$ZW_ROOT/ici_vla/envs/vlm      # read only
export ENC=$ZW_ROOT/ici_vla/outputs/retriever/round_1        # frozen RD-Encoder, read only
export ENC_STATS=$ZW_ROOT/ici_vla/data/stats.json            # min / max of the state text, read only
export PATH=$RD_ENV/bin:$PATH
export PYTHONPATH=$PSR/code:$PSR/code/psr_site
_PSR_HOST=$(hostname)
mkdir -p $PSR/.cache/tmp $PSR/.cache/xdg $PSR/.cache/huggingface $PSR/.cache/hf_datasets $PSR/.cache/matplotlib \
  $PSR/.cache/nv $PSR/.cache/torch $PSR/.cache/triton $PSR/.cache/torchinductor $PSR/.cache/pip $PSR/logs/audit
export XDG_CACHE_HOME=$PSR/.cache/xdg
export TMPDIR=$PSR/.cache/tmp
export HF_HOME=$PSR/.cache/huggingface
export HF_DATASETS_CACHE=$PSR/.cache/hf_datasets
export MPLCONFIGDIR=$PSR/.cache/matplotlib
export CUDA_CACHE_PATH=$PSR/.cache/nv
export TORCH_HOME=$PSR/.cache/torch
export TRITON_CACHE_DIR=$PSR/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$PSR/.cache/torchinductor
export PIP_CACHE_DIR=$PSR/.cache/pip
unset _PSR_HOST
export PSR_AUDIT_OPEN=$PSR/logs/audit
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export DO_NOT_TRACK=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
