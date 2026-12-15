#!/usr/bin/env bash
# Early closed-loop read on pi0.5-ICL v2 while it trains: snapshot an intermediate checkpoint (the training keeps only
# multiples of 5000) and evaluate it on all 49 held-out tasks with TRIALS init states per task (default 2).
#
#   STEP=2000 nohup bash icl/scripts/v2_early_eval.sh > icl/logs/v2_early_eval_2000.log 2>&1 &
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STEP="${STEP:-2000}"
TRIALS="${TRIALS:-2}"
SRC="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix_ac/run1/$STEP"
DST="$ICL_ROOT/outputs/checkpoints/pi05_libero_ricl_mix_ac/snapshots/$STEP"

echo "[$(date '+%F %T')] waiting for $SRC"
until [ -f "$SRC/_CHECKPOINT_METADATA" ] && [ -d "$SRC/params" ]; do sleep 30; done
sleep 60  # async save finalizes the directory before writing the metadata; give the filesystem a moment
mkdir -p "$DST"
cp -r "$SRC/params" "$SRC/assets" "$SRC/_CHECKPOINT_METADATA" "$DST/"
echo "[$(date '+%F %T')] snapshot $DST ($(du -sh "$DST" | cut -f1))"
CODE=openpi NAME="pi05_ricl_mix_ac_${STEP}_task_${TRIALS}trials" MEM_FRACTION=0.12 bash "$ICL_ROOT/scripts/eval_parallel.sh" \
  --policy pi05_icl --config pi05_libero_ricl_mix_ac --checkpoint "$DST" --buffer task \
  --task_ids 20-69 --exclude 51 --num_trials "$TRIALS"
