#!/usr/bin/env bash
# Score query files with one of B's models and compute its metrics (GOAL.md 5.5).
#   eval_model.sh <method> <checkpoint dir> <answer|reason> <query file names...>
# A LoRA checkpoint (adapter_config.json) is merged into its base first (models/<method>); a full checkpoint is used as
# it is (the base's chat template and processor configs copied in when missing). Then scripts/infer.py on 8 GPUs and
# scripts/score.py (vc.score) over every set that has predictions of the method.
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
method=$1; ckpt=$2; mode=$3; shift 3
S=$VB_ROOT/code/scripts
echo "$(date -u '+%F %T') eval $method $ckpt $mode $*"
if [ -f "$ckpt/adapter_config.json" ]; then
  model_dir=$VB_MODELS/$method
  if [ ! -f "$model_dir/SHA256SUMS" ]; then
    python $S/merge_lora.py --adapter "$ckpt" --out "$model_dir"
  fi
else
  model_dir=$ckpt
  for f in chat_template.json generation_config.json preprocessor_config.json video_preprocessor_config.json; do
    [ -f "$model_dir/$f" ] || cp "$VB_MODELS/Qwen3-VL-8B-Instruct/$f" "$model_dir/$f"
  done
fi
python $S/infer.py --method "$method" --model_dir "$model_dir" --mode "$mode" --queries "$@"
# every set with predictions of this method (vc.score skips sets and roles without predictions), so a later run on
# another set does not drop the earlier sets from outputs/metrics/<method>.json
guard_flag=""
for q in "$@"; do case "$q" in *_test_*) guard_flag="--test";; esac; done
python $S/score.py --methods "$method" $guard_flag
echo "$(date -u '+%F %T') done $method"
