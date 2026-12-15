#!/bin/bash
# Robometer-4B environment (GOAL.md 4.2: a separate env when its dependencies conflict with the main one): Python 3.10,
# the robometer package (github.com/robometer/robometer 352d160, cloned to envs/src/robometer) with its pinned
# torch 2.8.0 from the PyTorch cu128 index (CUDA 12.8 runs on driver 535) and the [robometer] extra.
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
set -x
date -u
uv python install 3.10
uv venv --python 3.10 $VA_ROOT/envs/robometer
uv pip install --python $VA_ROOT/envs/robometer/bin/python -e "$VA_ROOT/envs/src/robometer[robometer]" --index-strategy unsafe-best-match
rc=$?
date -u
echo "install exit $rc"
