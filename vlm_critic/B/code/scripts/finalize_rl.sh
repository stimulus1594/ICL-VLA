#!/usr/bin/env bash
# After the checkpoint sweep of an RL model (GOAL.md 5.4, 5.5): the chosen checkpoint becomes models/<name>; its val
# throughput in reasoning mode is measured on 1,200 evenly spaced queries of each val file (outputs/throughput/), A's
# subset rule gives the fraction f (outputs/plans/<name>.json), and the model is run on every val file at f
# (test_unseen is never reduced; val and test_seen use the same f), then scored.
#   finalize_rl.sh <name>
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
name=$1
S=$VB_ROOT/code/scripts
VAL="demo_gx_val_done demo_gx_val_sub branch_val_done rollout_val_done rollout_val_sub"
chosen=$(python -c "import json; print(json.load(open('$VB_ROOT/outputs/sweeps/$name/summary.json'))['chosen_step'])")
src=$VB_MODELS/_sweep/${name}_$chosen
dst=$VB_MODELS/$name
echo "$(date -u '+%F %T') $name: chosen step $chosen"
if [ ! -f "$dst/SHA256SUMS" ]; then
  if [ -f "$src/SHA256SUMS" ]; then mv "$src" "$dst"; else
    python $S/merge_lora.py --adapter "$VB_ROOT/outputs/checkpoints/$name/checkpoint-$chosen" --out "$dst"; fi
fi
echo "{\"name\": \"$name\", \"chosen_step\": $chosen, \"checkpoint\": \"$VB_ROOT/outputs/checkpoints/$name/checkpoint-$chosen\"}" > "$dst/CHOSEN.json"
python $S/infer.py --method "$name" --model_dir "$dst" --mode reason --queries $VAL --limit 1200 --out_root $VB_ROOT/outputs/throughput
python $S/plan_fraction.py --method "$name" --pred_root $VB_ROOT/outputs/throughput
f=$(python -c "import json; print(json.load(open('$VB_ROOT/outputs/plans/$name.json'))['fraction'])")
echo "$(date -u '+%F %T') $name: fraction $f"
python $S/infer.py --method "$name" --model_dir "$dst" --mode reason --queries $VAL --fraction "$f"
python $S/score.py --methods "$name"
echo "$(date -u '+%F %T') $name finalized"
