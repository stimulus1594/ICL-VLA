#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export FH_ZW=/high_perf_store3/users/fuhu/zero-wam
export FH_PREV="$FH_ZW/failure_history_45"
export PYTHON="$FH_ZW/conda_envs/openpi/bin/python"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FHT_OUT="${FHT_OUT:-$PWD/runs/temporal_v1}"
date -u '+Start: %Y-%m-%dT%H:%M:%SZ'
bash run.sh plan
exec bash run.sh h20
