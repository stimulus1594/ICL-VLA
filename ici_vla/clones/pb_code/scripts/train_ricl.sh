#!/usr/bin/env bash
# RICL-pi0-FAST post-training on LIBERO-90 tasks 0-19 (config pi0_fast_libero_ricl), 8 GPUs, runs in the background.
#
#   bash icl/scripts/train_ricl.sh [exp_name]          # default exp_name: run1
#   tail -f icl/logs/train/ricl_<exp_name>.log
#
# MEM_FRACTION (default 0.75) leaves ~23 GB per GPU for evaluation jobs that run at the same time.
set -euo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXP="${1:-run1}"
source "$ICL_ROOT/env.sh" ricl
mkdir -p "$ICL_ROOT/logs/train"
cd "$ICL_ROOT/ricl_openpi"
XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.75}" nohup python scripts/train_pi0_fast_ricl.py pi0_fast_libero_ricl \
  --exp-name="$EXP" ${EXTRA_ARGS:-} > "$ICL_ROOT/logs/train/ricl_${EXP}.log" 2>&1 &
echo "started RICL training $EXP (pid $!), log: $ICL_ROOT/logs/train/ricl_${EXP}.log"
