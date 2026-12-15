#!/bin/bash
# M2: launch training runs in the background, one per GPU. Usage: scripts/m2_train_all.sh "<gpu> <preset> <name> [k=v ...]" ...
source /high_perf_store3/users/fuhu/zero-wam/critic/env.sh
mkdir -p $CR_ROOT/logs/m2
for spec in "$@"; do
  set -- $spec
  g=$1; preset=$2; name=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g setsid nohup python $CR_ROOT/scripts/m2_train.py --preset $preset --name $name ${@:+--set "$@"} \
    >> $CR_ROOT/logs/m2/$name.log 2>&1 < /dev/null &
  echo "gpu $g: $name ($preset $*)"
done
