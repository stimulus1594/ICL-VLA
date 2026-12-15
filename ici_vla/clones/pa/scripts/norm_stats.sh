#!/bin/bash
# Normalization statistics of one A config (pi0_check GOAL.md 3.4): lib/pc_norm_stats.py full --configs CONFIG in
# env_train.sh on the CPU (the official legacy loader shards a batch of 4 over all visible devices). One process per
# config; it also builds that config's HF arrow cache.
# usage: norm_stats.sh <pc_a32|pc_a40>
# start: setsid nohup bash $PA/scripts/norm_stats.sh pc_a32 >> $PA/logs/m1/norm_stats_pc_a32.log 2>&1 < /dev/null &
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
CFG=$1
case $CFG in pc_a32|pc_a40) ;; *) echo "unknown config $CFG" >&2; exit 2 ;; esac
source $PA/env_train.sh
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
mkdir -p $PA/.cache/tmp/norm_$CFG
cd $PA/.cache/tmp/norm_$CFG
echo "$(date -u '+%F %T') $(hostname) norm stats $CFG, PA $(git -C $PA describe --tags --always --dirty)"
exec $SERVER_PY -m pc_norm_stats full --configs $CFG
