#!/usr/bin/env bash
# One RL model of M3 (GOAL.md 5.4): GRPO 400 steps, checkpoint sweep on rollout val (AUC_end of the last-frame done
# queries), and the pre-registered extension: if the chosen checkpoint is the last one (step 400) and the 12 h budget
# allows, continue from checkpoint-400 to 800 steps and sweep 450-800; the choice is over all checkpoints.
#   run_rl.sh <name> [<starting model dir>]
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
name=$1; base=${2:-$VB_MODELS/Qwen3-VL-8B-Instruct}
S=$VB_ROOT/code/scripts
DATA=$VB_ROOT/data/train_queries/grpo_s.jsonl
t0=$(date +%s)
echo "$(date -u '+%F %T') rl $name from $base"
MASTER_PORT=${MASTER_PORT:-29541} bash $S/run_grpo.sh "$name" "$DATA" --base "$base" --max_steps 400
python $S/sweep_ckpts.py --run "$name"
chosen=$(python -c "import json; print(json.load(open('$VB_ROOT/outputs/sweeps/$name/summary.json'))['chosen_step'])")
elapsed=$(( $(date +%s) - t0 ))
echo "$(date -u '+%F %T') $name: chosen step $chosen after ${elapsed}s"
# 400 more steps take about as long as the first 400 (+ their sweep); the budget is 12 h per model
if [ "$chosen" = "400" ] && [ $(( elapsed * 2 )) -le $(( 12 * 3600 )) ]; then
  echo "$(date -u '+%F %T') $name: val still rising at 400 -> continue to 800"
  MASTER_PORT=${MASTER_PORT:-29541} bash $S/run_grpo.sh "$name" "$DATA" --base "$base" --max_steps 800 \
    --resume "$VB_ROOT/outputs/checkpoints/$name/checkpoint-400"
  python $S/sweep_ckpts.py --run "$name"
fi
echo "$(date -u '+%F %T') rl $name finished, total $(( $(date +%s) - t0 ))s"
