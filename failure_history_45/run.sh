#!/usr/bin/env bash
# Run in the original LIBERO / e51_h evaluation environment. No training or downloads.
set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-check}"
case "$mode" in
  plan|status|score8|h20|check8) out="${FH_OUT:-$here/results8}" ;;
  *) out="${FH_OUT:-$here/results}" ;;
esac
case "$mode" in
  plan|status|score8) exec "${PYTHON:-python3}" "$here/h20.py" "$mode" "$out" ;;
  score) exec "${PYTHON:-python3}" "$here/summary.py" score "$out" ;;
  h20|check8|check|pilot|all|goal07|goal08|object04|object09|spatial04|spatial06) ;;
  *) echo "Usage: bash run.sh plan|check8|h20|status|score8|check|pilot|all|score|<task>"; exit 2 ;;
esac
if [[ "$out" != /* ]]; then out="$PWD/$out"; fi
if [[ "${FH_ACTIVE_ENV:-0}" != 1 ]]; then
  source "$here/server_env.sh"
else
  : "${LL_ROOT:?Set LL_ROOT in the activated E5.1 environment}"
fi
set -u
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.18}"
cd "$LL_ROOT/code_cf"
if [[ "$mode" == h20 || "$mode" == check8 ]]; then
  exec python "$here/h20.py" "$mode" "$out"
fi
python "$here/experiment.py" check "$out"
if [[ "$mode" == check ]]; then exit 0; fi
case "$mode" in
  pilot) tasks=(goal07) ;;
  all) tasks=(goal07 goal08 object04 object09 spatial04 spatial06) ;;
  *) tasks=("$mode") ;;
esac
for task in "${tasks[@]}"; do
  python "$here/experiment.py" "$task" "$out"
done
python "$here/summary.py" score "$out"
