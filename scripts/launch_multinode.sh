#!/usr/bin/env bash
# Multi-node launcher for Zero-WAM post-training on the Volcano Engine ML platform
# (PyTorchDDP framework). Run the same command on every worker of one task; node count,
# node rank and the master address come from the MLP_* variables the platform injects.
#
#   bash scripts/launch_multinode.sh check               # NCCL connectivity + bandwidth, ~1 min
#   bash scripts/launch_multinode.sh train [train args]  # e.g. --num-steps 25000
#
# Overrides: NNODES NODE_RANK MASTER_ADDR MASTER_PORT NGPU RUN_NAME MODEL_PATH DATASETS
#            ZERO_WAM_SAVE_ROOT CONFIG_NAME ALLOW_NO_RDMA=1 OVERWRITE=1
# Use the same RUN_NAME on every node. Only global rank 0 writes checkpoints.
#
# Platform entry command (PyTorch DDP, N worker instances), runs on every worker:
#   bash -lc '
#   cd /high_perf_store3/users/fuhu/zero-wam
#   bash scripts/launch_multinode.sh check && \
#   RUN_NAME=mn2_robotwin_${MLP_TASK_ID} bash scripts/launch_multinode.sh train --num-steps 25000
#   '
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-}"
shift || true
case "${MODE}" in
  check|train) ;;
  *) echo "usage: $0 {check|train} [wan_va.train args]" >&2; exit 2 ;;
esac

NNODES="${NNODES:-${MLP_WORKER_NUM:-1}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-0}}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}"
MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-29501}}"
NGPU="${NGPU:-${MLP_WORKER_GPU:-8}}"
RUN_NAME="${RUN_NAME:-${MLP_TASK_ID:-local}_$(date +%m%d_%H%M)}"

source "${ZW_ROOT}/env.sh" zero-wam
# Training reads only local files. Keep the Hugging Face libraries and wandb offline so a
# new task does not depend on this dev container's ~/.bashrc, which sets the same flags.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled

# NCCL settings. The platform's bashrc derives the RDMA ones (NCCL_IB_HCA,
# NCCL_IB_GID_INDEX, ...) from the devices under /dev/infiniband; shells that did not
# source it (e.g. SSH sessions) get them from the same platform script here.
if [[ "${MODE}" == check ]]; then
  export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
else
  export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
fi
has_rdma=0
[[ -d /dev/infiniband ]] && has_rdma=1
platform_nccl="${MLP_ENTRYPOINT_DIR:-/ml_platform/customtask/entrypoint}/utils/rdma/nccl"
if (( has_rdma )) && [[ -z "${NCCL_IB_HCA:-}" && -f "${platform_nccl}" ]]; then
  set +eu
  source "${platform_nccl}" >/dev/null 2>&1
  set -eu
fi
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${MLP_IFNAME:-eth1}}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME}}"

if (( NNODES > 1 && ! has_rdma )) && [[ "${ALLOW_NO_RDMA:-0}" != 1 ]]; then
  echo "[launch] /dev/infiniband not found: this task has no RDMA, so NCCL would fall back" >&2
  echo "[launch] to TCP on ${NCCL_SOCKET_IFNAME}. FSDP gathers and reduces the whole 10.8B model" >&2
  echo "[launch] every step, so this is likely slower than one node. Enable RDMA for the task," >&2
  echo "[launch] or set ALLOW_NO_RDMA=1 to run anyway." >&2
  exit 1
fi

LOG="${ZW_ROOT}/logs/multinode_${MODE}_${RUN_NAME}_node${NODE_RANK}.log"
RANK_LOG_DIR="${ZW_ROOT}/logs/torchrun/${RUN_NAME}_${MODE}_node${NODE_RANK}"
mkdir -p "${ZW_ROOT}/logs"
# The task console shows stdout plus *.log files under MLP_LOG_PATH; keep a copy there.
PLATFORM_LOG=""
if [[ -n "${MLP_LOG_PATH:-}" ]] && mkdir -p "${MLP_LOG_PATH}" 2>/dev/null; then
  PLATFORM_LOG="${MLP_LOG_PATH%/}/zero-wam_${MODE}_${RUN_NAME}_node${NODE_RANK}.log"
fi
{
  echo "[launch] mode=${MODE} run=${RUN_NAME} node=${NODE_RANK}/${NNODES} gpus/node=${NGPU}"
  echo "[launch] master=${MASTER_ADDR}:${MASTER_PORT} rdma=${has_rdma} host=$(hostname)"
  env | grep -E '^NCCL_' | sort | sed 's/^/[launch]   /'
} | tee "${LOG}" ${PLATFORM_LOG:+"${PLATFORM_LOG}"}

# Console output is limited to local rank 0; every rank's stdout/stderr also goes to
# RANK_LOG_DIR, so a crash on another rank can be read without logging into the node.
TORCHRUN=(python -m torch.distributed.run
  --nnodes "${NNODES}" --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}"
  --nproc_per_node "${NGPU}" --local-ranks-filter 0 --tee 3
  --log-dir "${RANK_LOG_DIR}")

status=0
if [[ "${MODE}" == check ]]; then
  "${TORCHRUN[@]}" "${ZW_ROOT}/scripts/nccl_check.py" 2>&1 \
    | tee -a "${LOG}" ${PLATFORM_LOG:+"${PLATFORM_LOG}"} || status=$?
  echo "[launch] NCCL network plugin and transports (local rank 0 on this node):"
  grep -aoE 'Assigned NET plugin [^ ]+|Loaded net plugin .*|NET/[A-Za-z]+ : Using .*|via (NET|P2P|SHM)[^ ]*' \
    "${LOG}" | sort | uniq -c | head -15
else
  export MODEL_PATH="${MODEL_PATH:-${ZW_PRETRAIN}}"
  export ZERO_WAM_SAVE_ROOT="${ZERO_WAM_SAVE_ROOT:-${ZW_ROOT}/outputs/train_multinode/${RUN_NAME}}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  # Training cannot resume (optimizer state is not saved), so a re-run or a platform
  # auto-retry would start again from step 0 and overwrite the existing checkpoints.
  if compgen -G "${ZERO_WAM_SAVE_ROOT}/checkpoints/checkpoint_step_*" >/dev/null \
      && [[ "${OVERWRITE:-0}" != 1 ]]; then
    echo "[launch] ${ZERO_WAM_SAVE_ROOT}/checkpoints already has checkpoints. Training would" >&2
    echo "[launch] restart from step 0 and overwrite them. Use a new RUN_NAME or set OVERWRITE=1." >&2
    exit 1
  fi
  echo "[launch] MODEL_PATH=${MODEL_PATH}" | tee -a "${LOG}" ${PLATFORM_LOG:+"${PLATFORM_LOG}"}
  echo "[launch] checkpoints -> ${ZERO_WAM_SAVE_ROOT}/checkpoints" \
    | tee -a "${LOG}" ${PLATFORM_LOG:+"${PLATFORM_LOG}"}
  cd "${PROJECT_ROOT}"
  "${TORCHRUN[@]}" -m wan_va.train --config-name "${CONFIG_NAME:-robotwin_train}" \
    --datasets "${DATASETS:-robotwin:1.0}" --init-worker 1 "$@" 2>&1 \
    | tee -a "${LOG}" ${PLATFORM_LOG:+"${PLATFORM_LOG}"} || status=$?
fi
echo "[launch] exit status ${status}; log: ${LOG}; per-rank logs: ${RANK_LOG_DIR}"
exit "${status}"
