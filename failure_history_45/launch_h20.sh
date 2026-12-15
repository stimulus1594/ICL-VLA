#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export FH_OUT="${FH_OUT:-$PWD/results8_verified}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Use unambiguous NVIDIA UUIDs; keep the physical PCI order from device_mapping.json.
export CUDA_VISIBLE_DEVICES=GPU-d2e5225b-0432-039c-06bb-1254838b3e65,GPU-bb18d38f-6489-93cc-6104-080ebbb84d2f,GPU-1a216f79-0548-ca9f-f3e8-1eb4df064f85,GPU-a1dbc3d9-c12b-b980-5876-a5bb4e977a04,GPU-3dfc762b-016a-7d2a-2c8b-5e2f334b906c,GPU-bd7d11e7-ca3a-a6cf-6fa4-8239beb54a86,GPU-38eadde7-2cf1-492c-87d2-c6aa0ab32a80,GPU-85bbf89c-88b3-132e-3e56-0f3e6cf55ac2
# EGL 4 and 5 failed the exact reference render. Use verified renderers for every slot.
export FH_EGL_IDS=6,2,7,3,2,3,0,1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
date -u '+Start: %Y-%m-%dT%H:%M:%SZ'
bash run.sh plan
exec bash run.sh h20
