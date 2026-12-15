#!/usr/bin/env bash
# Download the checkpoints the ICL project needs through hf-mirror.com.
# Re-running is safe: finished files are skipped and partial files are resumed.
#
# Usage: bash icl/scripts/download_assets.sh {pi0_fast_libero|dinov2|all}
set -uo pipefail

ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZW_ROOT="$(cd "${ICL_ROOT}/.." && pwd)"
HF="${ZW_ROOT}/conda_envs/zero-wam/bin/hf"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${ZW_ROOT}/.cache/huggingface"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=120

WORKERS="${WORKERS:-4}"
MAX_TRIES="${MAX_TRIES:-30}"

retry() {
  local n=1
  until "$@"; do
    if (( n >= MAX_TRIES )); then
      echo "[$(date '+%F %T')] FAILED after ${n} attempts: $*" >&2
      return 1
    fi
    echo "[$(date '+%F %T')] attempt ${n} failed, retrying in 30s: $*" >&2
    n=$((n + 1))
    sleep 30
  done
}

# pi0-FAST LIBERO checkpoint (JAX/orbax), mirror of gs://openpi-assets/checkpoints/pi0_fast_libero.
# Used by arXiv:2610.05492 as the init for the LIBERO version of RICL post-training.
dl_pi0_fast_libero() {
  retry "$HF" download Fisher-Wang/pi0-fast-libero-jax \
    --local-dir "${ICL_ROOT}/checkpoints/pi0_fast_libero" --max-workers "$WORKERS"
}

# DINOv2 ViT-B/14, the retrieval embedding model used by RICL.
dl_dinov2() {
  retry "$HF" download facebook/dinov2-base \
    --include "*.json" "model.safetensors" \
    --local-dir "${ICL_ROOT}/checkpoints/dinov2-base" --max-workers "$WORKERS"
}

# FAST action tokenizer used by pi0-FAST (AutoProcessor with trust_remote_code). Goes into the
# HF hub cache so that AutoProcessor.from_pretrained("physical-intelligence/fast") works offline.
dl_fast_tokenizer() {
  retry "$HF" download physical-intelligence/fast --max-workers "$WORKERS"
}

case "${1:-all}" in
  pi0_fast_libero) dl_pi0_fast_libero ;;
  dinov2) dl_dinov2 ;;
  fast) dl_fast_tokenizer ;;
  all) dl_dinov2 && dl_fast_tokenizer && dl_pi0_fast_libero ;;
  *) echo "usage: $0 {pi0_fast_libero|dinov2|fast|all}" >&2; exit 2 ;;
esac
