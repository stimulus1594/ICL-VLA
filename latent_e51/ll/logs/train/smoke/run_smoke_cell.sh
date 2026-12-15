#!/bin/bash
# One GPU smoke run of an E5.1 test cell (not a result: outputs/smoke_e51t/<cell>/, NTRIALS init states):
# usage: run_smoke_cell.sh GPU CELL NTRIALS [CHECKPOINT] [BANK]   (the cell's arguments from python -m cells args, with
# --num_trials, --out_dir and optionally --checkpoint / --context_bank replaced)
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
R=$LL_ROOT
G=$1; cell=$2; n=$3; ck=$4; bank=$5
out=$R/outputs/smoke_e51t/${cell%/*}
cd $R/lib
if [ -n "$bank" ]; then  # control cells: cells.cell_args needs a bank file at the cell's own path
  mapfile -t A < <(python - "$cell" "$bank" <<'PY' 2>/dev/null
import contextlib, pathlib, sys
with contextlib.redirect_stdout(sys.stderr):  # LIBERO prints when imported
    import cells as C
    cell, bank = sys.argv[1], sys.argv[2]
    C.BANK_DIR = pathlib.Path(bank).parent / "_bankdir"
    p = C.bank_path(cell); p.parent.mkdir(parents=True, exist_ok=True); p.write_text("{}")
    a = C.cell_args(cell)
    a[a.index("--context_bank") + 1] = bank
print("\n".join(a))
PY
)
else
  mapfile -t A < <(python -m cells args "$cell" 2>/dev/null)
fi
for i in "${!A[@]}"; do
  [ "${A[$i]}" = "--num_trials" ] && A[$((i+1))]=$n
  [ "${A[$i]}" = "--out_dir" ] && A[$((i+1))]=$out
  [ -n "$ck" ] && [ "${A[$i]}" = "--checkpoint" ] && A[$((i+1))]=$ck
done
mkdir -p $out
cd $R/code_cf
echo "$(date -u '+%F %T') $cell on GPU $G: ${A[*]}"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m multi_attempt "${A[@]}"
echo "$(date -u '+%F %T') exit $?"
