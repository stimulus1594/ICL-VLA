# Zero-WAM workspace environment.
#
#   source /high_perf_store3/users/fuhu/zero-wam/env.sh            # Zero-WAM env: tests, training, policy server
#   source /high_perf_store3/users/fuhu/zero-wam/env.sh robotwin   # RoboTwin env: simulation / eval client
#
# MODEL_PATH is intentionally not exported: set it per command, e.g.
#   MODEL_PATH="$ZW_PRETRAIN"  for post-training,
#   MODEL_PATH="$ZW_POSTTRAIN" for the RoboTwin policy server.
# (tests/test_training_alignment.py expects the default training model path.)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Run: source ${BASH_SOURCE[0]} [zero-wam|robotwin]" >&2
  exit 2
fi

ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_zw_env="${1:-zero-wam}"
case "${_zw_env}" in
  zero-wam|robotwin) ;;
  *) echo "unknown env '${_zw_env}' (expected zero-wam or robotwin)" >&2; unset _zw_env; return 2 ;;
esac

export ZW_ROOT
export PROJECT_ROOT="${ZW_ROOT}/Zero-WAM"
export ROBOTWIN_ROOT="${ZW_ROOT}/RoboTwin"
export ZW_PRETRAIN="${PROJECT_ROOT}/checkpoints/zero-wam-pretrain"
export ZW_POSTTRAIN="${PROJECT_ROOT}/checkpoints/zero-wam-posttrain-robotwin"

# Keep caches inside this workspace.
export HF_HOME="${ZW_ROOT}/.cache/huggingface"
export HF_ENDPOINT="https://hf-mirror.com"   # huggingface.co is not reachable from this host
export HF_HUB_DISABLE_XET=1                  # hf-mirror does not serve the Xet backend
export PIP_CACHE_DIR="${ZW_ROOT}/.cache/pip"
export TRITON_CACHE_DIR="${ZW_ROOT}/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${ZW_ROOT}/.cache/torchinductor"
export WANDB_DIR="${ZW_ROOT}/.cache/wandb"
export TOKENIZERS_PARALLELISM=false

# Volcano Engine's internal PyPI mirror is reachable directly (and fast); everything
# else goes through the http(s)_proxy tunnel. 0.0.0.0 must bypass the proxy too:
# the RoboTwin client connects to ws://0.0.0.0:<port>, and websockets>=15 honours
# http_proxy, so without this the client never reaches the local policy server.
export PIP_INDEX_URL="https://mirrors.ivolces.com/pypi/simple"
for _zw_host in 127.0.0.1 localhost 0.0.0.0 .ivolces.com; do
  case ",${no_proxy:-}," in
    *,"${_zw_host}",*) ;;
    *) no_proxy="${no_proxy:+${no_proxy},}${_zw_host}" ;;
  esac
done
export no_proxy NO_PROXY="${no_proxy}"
unset _zw_host

# CUDA 12.6 toolchain, used only to compile CUDA extensions (flash-attn, cuRobo).
# /usr/local/cuda on this host is 11.8 and does not match either torch build.
export CUDA_HOME="${ZW_ROOT}/conda_envs/cuda-12.6-toolchain"
case ":${CPATH:-}:" in
  *":${CUDA_HOME}/targets/x86_64-linux/include:"*) ;;
  *) export CPATH="${CUDA_HOME}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"
     export LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}" ;;
esac

case ":${PATH}:" in
  *":${CUDA_HOME}/bin:"*) ;;
  *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac

mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" "${WANDB_DIR}"

if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate "${ZW_ROOT}/conda_envs/${_zw_env}"
else
  export CONDA_PREFIX="${ZW_ROOT}/conda_envs/${_zw_env}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
fi
unset _zw_env
