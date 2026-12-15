#!/usr/bin/env bash
# Build the B training environment vlm_critic/B/envs/train (GOAL.md 5.2).
# Driver 535.261.03 (CUDA 12.2) cannot run CUDA 13 builds, so torch must be a CUDA 12 build:
#   vllm 0.19.1 is the newest vLLM whose PyPI wheel is built on a CUDA 12 torch (torch==2.10.0, CUDA 12.8);
#   vllm >= 0.20 pins torch 2.11+, whose PyPI wheels use CUDA 13.
#   trl 1.13.0 is the newest TRL whose vllm extra (>=0.19.1,<=0.28.0) contains 0.19.1.
#   transformers 5.5.4: vllm 0.19.1 excludes 5.0-5.4 and 5.5.0.
# deepspeed is not installed: LoRA runs under DDP, full fine-tuning would use FSDP from accelerate.
# scikit-learn is not installed: with it, transformers imports sklearn -> pandas -> pyarrow 26.0.1 in an order that
# segfaults the import of vllm.model_executor.models.registry (logs/m0/smoke/import_trace.log; removed 12:52).
# Packages come from the Volcengine PyPI mirror (direct, no proxy); Python 3.11 from uv's standalone builds.
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
UV=$VB_ROOT/envs/tools/bin/uv
export UV_INDEX_URL=https://mirrors.ivolces.com/pypi/simple/
# packages missing or too old on the mirror (e.g. mistral-common>=1.10) come from pypi.org through HTTPS_PROXY;
# for a version on both, uv takes the first index (the mirror)
export UV_EXTRA_INDEX_URL=https://pypi.org/simple/
export UV_INDEX_STRATEGY=unsafe-best-match
export UV_PYTHON_PREFERENCE=only-managed
export UV_HTTP_TIMEOUT=300
# trl 1.13.0 and peft 0.22.0 are not on the Volcengine mirror yet: wheels fetched from pypi.org (sha256 checked)
export UV_FIND_LINKS=$VB_ROOT/.cache/wheels
date -u
if [ ! -x $VB_ENV/bin/python ]; then
  $UV python install 3.11
  $UV venv --python 3.11 $VB_ENV
fi
$UV pip install --python $VB_ENV/bin/python \
  "torch==2.10.0" "torchvision==0.25.0" "torchaudio==2.10.0" \
  "vllm==0.19.1" "transformers==5.5.4" "trl==1.13.0" "peft==0.22.0" "accelerate>=1.10.1" "datasets>=4.7.0" \
  "qwen-vl-utils>=0.0.11,<0.1.0" \
  numpy pillow h5py pyarrow scipy pandas matplotlib pytest "huggingface_hub[hf_xet]" tensorboard
echo "install exit $?"
$VB_ENV/bin/python -c "import torch, vllm, transformers, trl, peft; print(torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__, trl.__version__, peft.__version__)"
date -u
