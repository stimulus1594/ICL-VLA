#!/usr/bin/env bash
# Environment for the VLA-0 official checkpoint server $IV/envs/vla0 (GOAL.md 4.4): VLA-0's own inference code needs
# the versions its repository pins (third_party/vla0 fd2ff6d, libs/RoboVerse/setup.py post-install: torch 2.7.1,
# torchvision 0.22.1, transformers 4.51.3, numpy 1.26.4), which conflict with the VLM
# environment (torch 2.10 / transformers 5.5.4). Python 3.11 (its README says 3.10; uv's 3.10 build did not download through
# the proxy in 6 minutes on 2026-12-08, 3.11.18 was already in $IV/envs/uv_python; torch 2.7.1 and transformers 4.51.3
# support 3.11). torch 2.7.1's PyPI wheel is built on CUDA 12.6 (driver 535 runs
# CUDA 12 builds). Only what the server imports is installed: the model (rv_train.models.qwen: qwen-vl-utils, peft,
# PIL), the image unifier (roboverse.unifiers.image_unifier: einops, torchvision), the config (yacs) and
# rv_train.utils.train_utils (tbparse, tensorboardX), plus websockets / msgpack for the server. LIBERO is not needed:
# the simulator runs in our evaluation client. Packages from the Volcengine mirror (+ $IV/.cache/wheels).
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/ici_vla/env.sh
UV=$IV/envs/tools/bin/uv
ENV=$IV/envs/vla0
export UV_INDEX_URL=https://mirrors.ivolces.com/pypi/simple/
unset UV_EXTRA_INDEX_URL
export UV_INDEX_STRATEGY=first-index
export UV_PYTHON_PREFERENCE=only-managed
export UV_HTTP_TIMEOUT=300
export UV_FIND_LINKS=$IV/.cache/wheels
date -u
if [ ! -x $ENV/bin/python ]; then
  $UV python install 3.11
  $UV venv --python 3.11 $ENV
fi
$UV pip install --python $ENV/bin/python \
  "torch==2.7.1" "torchvision==0.22.1" "transformers==4.51.3" "numpy==1.26.4" \
  "qwen-vl-utils" "peft" "accelerate" "yacs==0.1.8" einops tqdm tensorboardx tbparse pillow websockets msgpack
echo "install exit $?"
$ENV/bin/python -c "import torch, transformers, numpy; print(torch.__version__, torch.version.cuda, transformers.__version__, numpy.__version__)"
$UV pip freeze --python $ENV/bin/python > $IV/logs/m0/pip_freeze_vla0.txt
date -u
