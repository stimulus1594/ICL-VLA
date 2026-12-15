#!/bin/bash
# M2 (GOAL_train.md section 5): replay the 41 e51_l1 / e51_l2 cells into data/e51 (python -m e51_data run: one process
# per cell, GPUs of logs/m0/egl_good_gpus.txt, at most 3 per GPU).
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/lib
echo "$(date -u '+%F %T') $(hostname) e51_data run, libero_latent $(git -C $LL_ROOT describe --tags --always --dirty), code_cf $(git -C $LL_ROOT/code_cf describe --tags --always --dirty)"
python -m e51_data run
echo "$(date -u '+%F %T') exit $?"
