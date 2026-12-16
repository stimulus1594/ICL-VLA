#!/usr/bin/env bash
set -eo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
mode=${1:-plan}
out="${FHD_OUT:-${FH_ZW:-/high_perf_store3/users/fuhu/zero-wam}/fh_mechanism_20261216/D/runs/gain_v1}"
[[ "$out" = /* ]] || out="$PWD/$out"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.18}"
case "$mode" in
  plan|status|score)
    py="${FH_ENV:-${FH_ZW:-/high_perf_store3/users/fuhu/zero-wam}/conda_envs/openpi}/bin/python"
    [[ -x "$py" ]] || py=python3
    exec "$py" "$d/run.py" "$mode" "$out" ;;
  check8|pilot|h20) ;;
  *) echo "Usage: bash run.sh plan|check8|pilot|h20|status|score" >&2; exit 2 ;;
esac
export FH_PREV="$(cd "$d/../../failure_history_45" && pwd -P)"
source "$FH_PREV/server_env.sh"
cd "$LL_ROOT/code_cf"
exec python "$d/run.py" "$mode" "$out"
