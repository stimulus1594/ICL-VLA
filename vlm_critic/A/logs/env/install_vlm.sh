#!/bin/bash
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
set -x
date -u
uv pip install --python $VIRTUAL_ENV/bin/python "vllm==0.19.1" "transformers==5.5.4" "accelerate>=1.2.1" "qwen-vl-utils>=0.0.11,<0.1.0" \
  pillow numpy scipy h5py pyarrow pandas matplotlib "huggingface_hub[hf_xet]" pytest
rc=$?
date -u
echo "install exit $rc"
