#!/usr/bin/env bash
# Build cuRobo v0.7.8 (RoboTwin motion planner) against the robotwin env's torch 2.4.1+cu121.
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="${ZW_ROOT}/conda_envs/cuda-12.6-toolchain"
export PATH="${ZW_ROOT}/conda_envs/robotwin/bin:${CUDA_HOME}/bin:${PATH}"
export CPATH="${CUDA_HOME}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"
export LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;9.0}"
export MAX_JOBS="${MAX_JOBS:-32}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.ivolces.com/pypi/simple}"
export no_proxy="127.0.0.1,localhost,.ivolces.com" NO_PROXY="127.0.0.1,localhost,.ivolces.com"
cd "${ZW_ROOT}/RoboTwin/envs/curobo"
python -m pip install --no-build-isolation -v -e .
