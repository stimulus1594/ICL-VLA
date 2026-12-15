#!/usr/bin/env bash
# Build flash-attn 2.8.3 against the env's torch 2.9.0+cu126 (no official wheel exists for torch 2.9).
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="${ZW_ROOT}/conda_envs/cuda-12.6-toolchain"
export PATH="${ZW_ROOT}/conda_envs/zero-wam/bin:${CUDA_HOME}/bin:${PATH}"
# conda-forge CUDA keeps headers/libs under targets/x86_64-linux; nvcc finds them via
# nvcc.profile, but the host compiler (for flash_api.cpp) and the linker need them too.
export CPATH="${CUDA_HOME}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"
export LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80;90}"
export MAX_JOBS="${MAX_JOBS:-48}"
export NVCC_THREADS="${NVCC_THREADS:-4}"
cd "${ZW_ROOT}/.cache/src/flash_attn-2.8.3"
python -m pip wheel --no-build-isolation --no-deps -v -w "${ZW_ROOT}/.cache/wheels" .
python -m pip install --no-deps "${ZW_ROOT}"/.cache/wheels/flash_attn-2.8.3-*.whl
