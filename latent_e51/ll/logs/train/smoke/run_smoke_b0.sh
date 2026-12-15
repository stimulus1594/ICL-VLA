#!/bin/bash
# GPU smoke runs of E5.1 test cells that only need B0 (not results: outputs/smoke_e51t/, 2 init states each), on a
# training GPU at 0.18 of the memory. Arguments = python -m cells args <cell> with --num_trials 2 and another --out_dir.
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
R=$LL_ROOT
G=$1; shift
cd $R/code_cf
for cell in "$@"; do
  out=$R/outputs/smoke_e51t/${cell%/*}
  mapfile -t A < <(cd $R/lib && python -m cells args "$cell" 2>/dev/null)
  for i in "${!A[@]}"; do
    [ "${A[$i]}" = "--num_trials" ] && A[$((i+1))]=2
    [ "${A[$i]}" = "--out_dir" ] && A[$((i+1))]=$out
  done
  mkdir -p $out
  echo "$(date -u '+%F %T') $cell on GPU $G: ${A[*]}"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m multi_attempt "${A[@]}" > $R/logs/train/smoke/${cell//\//_}.log 2>&1 &
done
wait
echo "$(date -u '+%F %T') done"
