#!/bin/bash
# M2 (GOAL.md): frozen RD-Encoder encodings of the library entries, the policy queries and the probe/val frames, one
# process per GPU (shard k of 8 on GPU k), then the merge. RD environment.
# Start: setsid nohup bash $PSR/scripts/m2_encode.sh >> $PSR/logs/m2/encode.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/env_rd.sh
cd $PSR/code
echo "$(date -u '+%F %T') $(hostname) encode start, code $(git -C $PSR/code describe --tags --always --dirty), ENC $ENC"
pids=()
for k in 0 1 2 3 4 5 6 7; do
  ( for w in library policy probe; do OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$k python -m psr.encode --what $w --shard $k/8 --batch 64 || exit 1; done ) \
    >> $PSR/logs/m2/encode_gpu$k.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo "$(date -u '+%F %T') shards done rc=$rc"
[ $rc -eq 0 ] || exit 1
for w in library policy probe; do python -m psr.encode --merge $w --n 8 || exit 1; done
echo "$(date -u '+%F %T') encode done"
