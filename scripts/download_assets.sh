#!/usr/bin/env bash
# Download Zero-WAM checkpoints and the RoboTwin ICL subset of HumanGen through
# hf-mirror.com. Re-running is safe: finished files are skipped and partial
# files are resumed.
#
# Usage: bash scripts/download_assets.sh {checkpoints|data|all}
set -uo pipefail

ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${ZW_ROOT}/Zero-WAM"
HF="${ZW_ROOT}/conda_envs/zero-wam/bin/hf"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${ZW_ROOT}/.cache/huggingface"
export HF_HUB_OFFLINE=0
# hf-mirror only proxies plain HTTP downloads; the Xet CAS backend is not reachable here.
export HF_HUB_DISABLE_XET=1
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=120

# Pinned revisions (recorded 2026-11-18).
PRETRAIN_REV=7040c4195df216c900334ef62d5fdcf05c0601aa
POSTTRAIN_REV=07ee865f175d9474a5653e9147698390e47b6143
HUMANGEN_REV=971d12e942bf101c0d47716f928b1c044d02ac71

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

download_checkpoints() {
  local ckpt="${PROJECT_ROOT}/checkpoints"
  mkdir -p "${ckpt}"
  echo "[$(date '+%F %T')] zero-wam-pretrain (full)"
  retry "${HF}" download Robbyant-Research/zero-wam-pretrain \
    --revision "${PRETRAIN_REV}" --max-workers "${WORKERS}" \
    --local-dir "${ckpt}/zero-wam-pretrain" || return 1

  # text_encoder/, tokenizer/ and vae/ are byte-identical in both repos
  # (same LFS sha256), so only the post-trained transformer is downloaded.
  echo "[$(date '+%F %T')] zero-wam-posttrain-robotwin (transformer + metadata)"
  retry "${HF}" download Robbyant-Research/zero-wam-posttrain-robotwin \
    --revision "${POSTTRAIN_REV}" --max-workers "${WORKERS}" \
    --exclude "text_encoder/*" "tokenizer/*" "vae/*" \
    --local-dir "${ckpt}/zero-wam-posttrain-robotwin" || return 1
  for part in text_encoder tokenizer vae; do
    if [[ ! -d "${ckpt}/zero-wam-posttrain-robotwin/${part}" ]]; then
      echo "[$(date '+%F %T')] copying shared ${part}/ from zero-wam-pretrain"
      cp -a "${ckpt}/zero-wam-pretrain/${part}" \
        "${ckpt}/zero-wam-posttrain-robotwin/${part}.partial" &&
        mv "${ckpt}/zero-wam-posttrain-robotwin/${part}.partial" \
          "${ckpt}/zero-wam-posttrain-robotwin/${part}" || return 1
    fi
  done
  echo "[$(date '+%F %T')] checkpoints done"
}

download_data() {
  # Minimal subset for RoboTwin post-training and evaluation (~22 GB).
  echo "[$(date '+%F %T')] HumanGen RoboTwin ICL subset"
  retry "${HF}" download Robbyant-Research/HumanGen --repo-type dataset \
    --revision "${HUMANGEN_REV}" --max-workers "${WORKERS}" \
    --local-dir "${PROJECT_ROOT}/data/HumanGen" \
    --include "icl_configs/*" "robotwin_data/**" "human_latents/robotwin/**" \
    || return 1
  echo "[$(date '+%F %T')] data done"
}

case "${1:-all}" in
  checkpoints) download_checkpoints ;;
  data) download_data ;;
  all) download_checkpoints && download_data ;;
  *) echo "usage: $0 {checkpoints|data|all}" >&2; exit 2 ;;
esac
