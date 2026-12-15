#!/bin/bash
# relayout v5, lenient variant: spot-mate groups that may also take the held-out target's mesh of the spot and any texture.
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
echo "$(date -u '+%F %T') $(hostname) start gen_mate --held_cues, code $(git describe --always --dirty)"
python -m relayout.gen_mate --tasks 120-124,126,127,129 --groups 40 --seed 1 --held_cues --out_dir $RL_ROOT/data/relayout_mate_held_v1 \
  --link_spatial $RL_ROOT/data/relayout_app_v1 --gpus 0,1,2,3,4,5,6,7
echo "$(date -u '+%F %T') done gen_mate --held_cues (exit $?)"
