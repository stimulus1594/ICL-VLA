#!/bin/bash
# relayout v4: same-shape groups for the 8 Object training tasks (relayout.gen_same), Spatial tasks linked to gen_app's groups.
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
echo "$(date -u '+%F %T') $(hostname) start gen_same, code $(git describe --always --dirty)"
python -m relayout.gen_same --tasks 120-124,126,127,129 --groups 32 --out_dir $RL_ROOT/data/relayout_same_v1 \
  --link_spatial $RL_ROOT/data/relayout_app_v1 --gpus 0,1,2,3,4,5,6,7
echo "$(date -u '+%F %T') done gen_same (exit $?)"
