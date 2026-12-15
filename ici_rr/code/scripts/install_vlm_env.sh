#!/usr/bin/env bash
# Build the VLM environment $IV/envs/vlm (GOAL.md 1.4, 8 M0): policy / retriever training, vLLM inference servers.
# Driver 535.261.03 (CUDA 12.2) runs only CUDA 12 builds: torch 2.10.0 is the last PyPI torch built on CUDA 12 (12.8),
# vllm 0.19.1 the last vLLM pinned to torch 2.10.0, transformers 5.5.4 (vllm 0.19.1 excludes 5.0-5.4 and 5.5.0) --
# the set vlm_critic B verified on 7qgg5 (vlm_critic/B/PROGRESS.md M0). trl and peft are not installed: the training
# loops of this task are plain torch (FSDP2 / DDP) and no LoRA is used. scikit-learn is not installed (with it,
# pyarrow 26.0.1 segfaults vLLM's model registry import, vlm_critic/B/PROGRESS.md M0).
# Packages come from the Volcengine PyPI mirror only (direct, no proxy): pypi.org through the proxy ran at ~20 KB/s on
# 2026-12-08 (the first attempt, logs/m0/install_vlm_env_try1.log, stalled on a wheel from pypi.org);
# Python 3.11 from uv's standalone builds (UV_PYTHON_INSTALL_DIR=$IV/envs/uv_python).
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/ici_vla/env.sh
UV=$IV/envs/tools/bin/uv
ENV=$IV/envs/vlm
export UV_INDEX_URL=https://mirrors.ivolces.com/pypi/simple/
unset UV_EXTRA_INDEX_URL
export UV_INDEX_STRATEGY=first-index
export UV_PYTHON_PREFERENCE=only-managed
export UV_HTTP_TIMEOUT=300
# mistral-common>=1.10 (a vllm 0.19.1 dependency) is not on the mirror: the wheel mistral_common-1.13.1 (the version
# vlm_critic B uses) was fetched from files.pythonhosted.org into $IV/.cache/wheels, sha256 98b4d075... checked
# against pypi.org/pypi/mistral-common/json; likewise nvidia-cutlass-dsl-libs-base, -libs-core and -libs-cu12 4.9.0
# (vllm 0.19.1 -> nvidia-cutlass-dsl>=4.4; the mirror has nvidia-cutlass-dsl 4.9.0 but not its libs packages), fetched
# with scripts/fetch_wheel.sh in parallel ranges, sha256 checked against pypi.org/pypi/<name>/4.9.0/json; and
# quack-kernels 0.6.5 (vllm needs >= 0.2.7, the mirror has <= 0.2.4), found by scripts/fill_wheels.py
export UV_FIND_LINKS=$IV/.cache/wheels
date -u
if [ ! -x $ENV/bin/python ]; then
  $UV python install 3.11
  $UV venv --python 3.11 $ENV
fi
$UV pip install --python $ENV/bin/python \
  "torch==2.10.0" "torchvision==0.25.0" \
  "vllm==0.19.1" "transformers==5.5.4" "accelerate>=1.10.1" \
  numpy pillow pyarrow pandas scipy matplotlib pytest "huggingface_hub" websockets msgpack tensorboard
echo "install exit $?"
$ENV/bin/python -c "import torch, vllm, transformers; print(torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__)"
$ENV/bin/python -m pip --version 2>/dev/null || true
$UV pip freeze --python $ENV/bin/python > $IV/logs/m0/pip_freeze_vlm.txt
date -u
