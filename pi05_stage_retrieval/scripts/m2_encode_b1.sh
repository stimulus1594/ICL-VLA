#!/bin/bash
# M2 re-encoding of the query sides with batch size 1 (= the closed-loop service, one observation per request), so that
# the training-time K of a policy query and the closed-loop K come from the same encoding procedure. The library
# vectors (batch 64) are shared by training and the service and are kept. Batch-64 query vectors: data/rd/b64/.
# Start: setsid nohup bash $PSR/scripts/m2_encode_b1.sh >> $PSR/logs/m2/encode_b1.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/env_rd.sh
cd $PSR/code
echo "$(date -u '+%F %T') $(hostname) encode (batch 1) start, code $(git -C $PSR/code describe --tags --always --dirty)"
pids=()
for k in 0 1 2 3 4 5 6 7; do
  ( for w in policy probe; do OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$k python -m psr.encode --what $w --shard $k/8 --batch 1 || exit 1; done ) \
    >> $PSR/logs/m2/encode_b1_gpu$k.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo "$(date -u '+%F %T') shards done rc=$rc"
[ $rc -eq 0 ] || exit 1
for w in policy probe; do python -m psr.encode --merge $w --n 8 || exit 1; done
echo "$(date -u '+%F %T') encode (batch 1) done"
