#!/bin/bash
# shuffled-scene groups (relayout.gen_shuffle): the 8 Object training tasks, 48 groups each, native look
source /high_perf_store3/users/fuhu/zero-wam/relayout/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/relayout/code
echo "$(date -u '+%F %T') $(hostname) start gen_shuffle, code $(git describe --always --dirty)"
python -m relayout.gen_shuffle --tasks 120-124,126,127,129 --groups 48 --seed 0 --out_dir $RL_ROOT/data/relayout_shuffle_v1 --gpus 0,1,2,3,4,5,6,7
echo "$(date -u '+%F %T') done gen_shuffle (exit $?)"
