#!/bin/bash
# One evaluation cell (lib/cells.py): python -m multi_attempt with the cell's arguments, 0.18 of the GPU memory,
# MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES (GOAL.md section 3). Result outputs/eval/<cell>/task_XX.json.
# usage: eval_cell.sh CELL GPU LOG_DIR      log LOG_DIR/<cell with / replaced by _>.log (appended)
CELL=$1; G=$2; LD=$3
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
LL=$LL_ROOT
mapfile -t A < <(python -m cells args "$CELL") || exit 2
[ ${#A[@]} -gt 0 ] || { echo "no arguments for cell $CELL" >&2; exit 2; }
LOG=$LD/${CELL//\//_}.log
mkdir -p $LD "$(dirname "$(python -m cells result "$CELL")")"
cd $LL/code_cf
echo "$(date -u '+%F %T') $(hostname) start $CELL on GPU $G, libero_latent $(git -C $LL describe --tags --always --dirty), code $(git -C $LL/code_cf describe --tags --always --dirty)" >> $LOG
echo "args: ${A[*]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m multi_attempt "${A[@]}" >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
