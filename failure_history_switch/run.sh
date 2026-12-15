#!/usr/bin/env bash
# One launcher per node. No automatic installation or training.
set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-plan}"
out="${FHS_OUT:-$here/runs/switch_v1}"
export FH_PREV="${FH_PREV:-$here/../failure_history_45}"
FH_PREV="$(cd "$FH_PREV" && pwd -P)"
[[ "$out" = /* ]] || out="$PWD/$out"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="${FH_ENV:-${FH_ZW:-/high_perf_store3/users/fuhu/zero-wam}/conda_envs/openpi}/bin/python"
if [[ ! -x "$py" ]]; then py=python3; fi
case "$mode" in
  plan|status) exec "${PYTHON:-$py}" "$here/launch.py" "$mode" "$out" ;;
  score|pack) exec "${PYTHON:-$py}" "$here/finish.py" "$mode" "$out" ;;
  mirror) : "${FHS_OUT:?Use a separate new FHS_OUT for the optional sign check}" ;;
  check8|h20) ;;
  *) echo 'Usage: bash run.sh plan|check8|h20|status|score|pack|mirror' >&2; exit 2 ;;
esac
if [[ "${FH_ACTIVE_ENV:-0}" != 1 ]]; then
  source "$FH_PREV/server_env.sh"
else
  : "${LL_ROOT:?Set LL_ROOT to latent_e51/ll}"
fi
set -u
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.18}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$LL_ROOT/code_cf"
exec python "$here/launch.py" "$mode" "$out"
